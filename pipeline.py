"""Inti RAG: retrieval, ekspansi konteks, gate metrik, dan loop koreksi.

Alur satu pertanyaan: retrieve top-k chunk paling mirip embedding, ekspansi
konteks ke halaman tetangga, jawab, lalu ukur Context Relevance dan
Faithfulness. Bila gate gagal, `retrieval_k` dinaikkan atau pertanyaan
ditulis ulang, sampai `max_corrections` habis.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import PurePath

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from ragas_metrics import (
    ContextRelevanceResult,
    FaithfulnessResult,
    ProgressFn,
    context_relevance,
    faithfulness,
    split_sentences,
)
from index_builder import load_vector_store
from llm_retry import LlmUnavailable, RetryPolicy, describe_failure, invoke_with_retry
from rag_config import RagSettings, build_llm, llm_retry_policy


def build_retriever(vector_store: Chroma, settings: RagSettings):
    """Membangun retriever Chroma: top-k chunk paling mirip embedding."""
    return vector_store.as_retriever(search_kwargs={"k": settings.retrieval_k})


def expand_context(
    documents: list[Document],
    vector_store: Chroma,
    window: int = 1,
) -> list[Document]:
    """Ekspansi konteks lokal: ambil ``window`` chunk sebelum dan sesudah anchor.

    Masalah yang diselesaikan
    -------------------------
    Retriever (dense) memberi skor pada tiap chunk *secara independen*
    terhadap query. Ketika jawaban berlanjut ke halaman berikutnya (atau
    dimulai di halaman sebelumnya), chunk tetangga sering TIDAK memuat kata
    kunci query (mis. halaman berisi rincian "setelah melalui pembicaraan
    ..." tanpa frasa "proses bimbingan"), sehingga tidak ter-retrieve
    padahal secara naratif merupakan bagian dari jawaban. Akibatnya jawaban
    RAG terpotong.

    Solusi: karena index tersimpan per halaman dengan ``chunk_index``
    berurutan, untuk setiap chunk relevan (anchor) kita juga mengambil
    ``window`` chunk sebelumnya dan ``window`` chunk sesudahnya dalam
    urutan baca. ``window`` adalah parameter yang bisa diubah (default
    ``1`` = satu chunk ke belakang dan satu ke depan). Ini deterministik,
    offline, dan gratis.

    Urutan baca: (source, page, chunk_index) ascending. Ekspansi tidak
    pernah melewati batas dokumen (``source`` berbeda).
    """
    if window <= 0:
        return documents

    # Ambil SEMUA chunk dalam urutan baca.
    data = vector_store.get(include=["documents", "metadatas"])
    all_chunks = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]

    def sort_key(doc: Document) -> tuple:
        meta = doc.metadata or {}
        return (
            str(meta.get("source", "unknown")),
            int(meta.get("page", 0) or 0),
            int(meta.get("chunk_index", 0) or 0),
        )

    ordered = sorted(all_chunks, key=sort_key)

    # Peta posisi: kunci (source, page, chunk_index) -> indeks di `ordered`.
    positions: dict[tuple, int] = {}
    for i, doc in enumerate(ordered):
        positions[sort_key(doc)] = i

    expanded: list[Document] = []
    seen: set[tuple] = set()

    for doc in documents:
        key = sort_key(doc)
        if key in seen:
            continue

        idx = positions.get(key)
        if idx is None:
            seen.add(key)
            expanded.append(doc)
            continue

        source = key[0]

        def same_document(position: int) -> bool:
            in_range = 0 <= position < len(ordered)
            return in_range and sort_key(ordered[position])[0] == source

        # Tentukan rentang jendela: `window` chunk ke belakang & ke depan.
        start = idx
        while idx - start < window and same_document(start - 1):
            start -= 1
        end = idx
        while end - idx < window and same_document(end + 1):
            end += 1

        for position in range(start, end + 1):
            chunk = ordered[position]
            chunk_key = sort_key(chunk)
            if chunk_key in seen:
                continue
            seen.add(chunk_key)
            expanded.append(chunk)

    return expanded


def source_label(doc: Document) -> str:
    """Nama file dokumen saja, tanpa folder induk.

    Metadata `source` berisi path absolut relatif proyek
    (``data\\source\\1 - ...\\Undang-Undang ...-4c04a7ede088.pdf``). Path penuh
    itu mendominasi panjang header dan memancing model memparafrase nama
    dokumen, jadi yang ditampilkan ke LLM cukup nama filenya.
    """
    source = str(doc.metadata.get("source", "unknown"))
    return PurePath(source).name or source


def format_documents(documents: list[Document]) -> str:
    parts = []
    for index, doc in enumerate(documents, start=1):
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[Sumber {index}: {source_label(doc)} - Halaman {page}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)


def build_answer_chain(llm: ChatGoogleGenerativeAI) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Anda adalah asisten RAG untuk peraturan pendidikan tinggi. "
                "Jawab hanya berdasarkan konteks yang diberikan. "
                "Jika konteks tidak cukup, katakan bahwa informasi tidak "
                "ditemukan.\n"
                "Jelaskan secara detail dan komprehensif berdasarkan konteks. "
                "Uraikan ketentuan yang relevan secara berurutan, dan bila "
                "jawaban memuat beberapa ketentuan berbeda, susun sebagai "
                "daftar bernomor agar mudah ditelusuri. Pastikan jawaban selesai "
                "dan tidak terpotong. Jangan menambah fakta, angka, nama "
                "lembaga, atau ketentuan yang tidak ada di konteks.\n"
                "ATURAN SITASI: setiap blok konteks diawali penanda "
                "`[Sumber n: <nama file> - Halaman <p>]`. Akhiri klaim dengan "
                "`(Sumber n)` dan JANGAN mengarang nama dokumen, nomor pasal, "
                "nomor ayat, atau nomor halaman yang tidak tertulis pada "
                "penanda konteks.\n"
                "Gunakan Bahasa Indonesia baku dan jelas.",
            ),
            ("human", "Pertanyaan:\n{input}\n\nKonteks:\n{context}"),
        ]
    )
    # `format_documents` menyisipkan penanda "[Sumber n: <file> - Halaman <p>]".
    # Penanda ini WAJIB benar-benar sampai ke prompt; bila konteks dioper
    # sebagai daftar Document ke rantai stuff bawaan, yang terkirim hanya
    # `page_content` tanpa penanda, sehingga aturan sitasi mustahil dipatuhi
    # dan model mengarang label seperti "(Sumber: Dokumen Konteks, Pasal 3)".
    def _prepare(payload: dict) -> dict:
        return {
            "input": payload["input"],
            "context": format_documents(payload["context"]),
        }

    return RunnableLambda(_prepare) | prompt | llm | StrOutputParser()


# Label sitasi apa pun yang dibuka dengan kata "Sumber": `(Sumber 3)`,
# `[Sumber 3]`, `(Sumber 3: Buku.pdf, Halaman 35)`, sampai yang mengarang
# `(Sumber: Dokumen Konteks, Pasal 3)`. Lookahead `(?=[:0-9])` mencegah salah
# tangkap frasa biasa seperti "(Sumber daya manusia)".
_CITATION_RE = re.compile(
    r"[\(\[]\s*Sumber\b\s*(?=[:0-9])([^\)\]]*)[\)\]]", re.IGNORECASE
)
_CITATION_INDEX_RE = re.compile(r"\s*(\d+)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def sanitize_citations(answer: str, document_count: int) -> tuple[str, int]:
    """Normalkan label sitasi jawaban; buang label yang menunjuk sumber fiktif.

    Model bahasa kadang menutup klaim dengan ``(Sumber: Dokumen Konteks,
    Pasal 3)`` atau ``(Sumber: Konteks Pasal 4, Halaman 4/8)`` — nama dokumen,
    pasal, dan halaman yang tidak pernah ada di metadata chunk. Yang bisa
    diverifikasi secara deterministik hanya nomor sumber, jadi:

    * label dengan nomor 1..``document_count`` diringkas menjadi ``(Sumber n)``
      supaya detail yang tidak terverifikasi (pasal/halaman karangan) hilang;
    * label tanpa nomor sah dibuang seluruhnya, karena menampilkan sitasi
      palsu lebih buruk daripada tidak menyitir.

    Mengembalikan ``(jawaban_bersih, jumlah_label_dibuang)``. Angka kedua
    dipakai sebagai bukti tingkat sitasi halusinasi pada lampiran evaluasi.
    """

    def _replace(match: re.Match[str]) -> str:
        index = _CITATION_INDEX_RE.match(match.group(1))
        if index is not None:
            number = int(index.group(1))
            if 1 <= number <= document_count:
                normalized = f"(Sumber {number})"
                if normalized != match.group(0):
                    changed.append(match.group(0))
                return normalized
        dropped.append(match.group(0))
        return ""

    dropped: list[str] = []
    changed: list[str] = []
    cleaned = _CITATION_RE.sub(_replace, answer)
    if not dropped and not changed:
        return answer, 0
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned).strip()
    return cleaned or answer, len(dropped)


def _report(progress: ProgressFn, message: str) -> None:
    if progress is not None:
        progress(message)


_SERVICE_UNAVAILABLE_ANSWER = (
    "Maaf, layanan model bahasa sedang tidak tersedia sehingga jawaban belum "
    "dapat disusun. Silakan coba lagi beberapa saat lagi."
)


def document_sentences(documents: list[Document]) -> list[str]:
    """Kalimat ISI dokumen, tanpa header "[Sumber n: ...]".

    Dipakai sebagai |S| (penyebut) Context Relevance. Header sengaja tidak
    ikut dihitung supaya |S| hanya berisi teks yang benar-benar bisa dikutip.
    """
    sentences: list[str] = []
    for doc in documents:
        sentences.extend(split_sentences(doc.page_content))
    return sentences


def evaluate_context_relevance(
    llm: ChatGoogleGenerativeAI,
    question: str,
    documents: list[Document],
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> ContextRelevanceResult:
    """Pengganti ``grade_document_relevance``: hitung CR = |S_ext| / |S|.

    LLM hanya menunjuk kalimat konteks yang krusial. |S| dihitung lokal dari
    teks dokumen, dan kalimat hasil ekstraksi yang tidak ada di konteks
    (halusinasi penilai) tidak dihitung sebagai |S_ext|.
    """
    return context_relevance(
        llm=llm,
        question=question,
        context=format_documents(documents),
        context_sentences=document_sentences(documents),
        progress=progress,
        policy=policy,
    )


def evaluate_faithfulness(
    llm: ChatGoogleGenerativeAI,
    question: str,
    documents: list[Document],
    answer: str,
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> FaithfulnessResult:
    """Pengganti ``grade_answer_grounding``: hitung F = |V| / |S|.

    Jawaban dipecah menjadi pernyataan atomik, tiap pernyataan divonis
    didukung/tidak oleh konteks, lalu F dihitung dengan aritmetika.
    """
    return faithfulness(
        llm=llm,
        answer=answer,
        context=format_documents(documents),
        progress=progress,
        question=question,
        policy=policy,
    )


def context_relevance_gate(
    result: ContextRelevanceResult, settings: RagSettings
) -> bool:
    """Lolos gate konteks bila |S_ext| cukup DAN rasionya memadai.

    Dua syarat, bukan satu:

    * ``context_relevance_min_sentences`` — lantai absolut, mencegah konteks
      pendek (mis. 1 kalimat dari 2) lolos hanya karena rasionya besar;
    * ``context_relevance_min_ratio`` — lantai relatif CR = |S_ext| / |S|.
      Tanpa syarat ini, konteks 123 kalimat yang hanya 3 kalimat krusial
      (CR = 0.024) tetap dianggap lolos.

    Nilai rasio <= 0 mematikan syarat kedua.
    """
    if result.extracted < settings.context_relevance_min_sentences:
        return False
    if settings.context_relevance_min_ratio > 0:
        return result.score >= settings.context_relevance_min_ratio
    return True


def faithfulness_gate(result: FaithfulnessResult, settings: RagSettings) -> bool:
    """Lolos gate jawaban bila F = |V| / |S| mencapai ambang."""
    return result.score >= settings.faithfulness_threshold


def _context_failure_reason(
    result: ContextRelevanceResult, settings: RagSettings
) -> str:
    """Alasan koreksi yang berasal dari angka CR (bukan kalimat vonis LLM)."""
    if result.extracted == 0:
        return (
            "Tidak ada satu pun kalimat konteks yang krusial untuk menjawab "
            f"pertanyaan (CR={result.score}; 0/{result.total_sentences} kalimat)."
        )
    requirements = [
        f"minimal {settings.context_relevance_min_sentences} kalimat"
    ]
    if settings.context_relevance_min_ratio > 0:
        requirements.append(
            f"CR minimal {settings.context_relevance_min_ratio}"
        )
    return (
        f"Konteks kurang relevan: hanya {result.extracted} dari "
        f"{result.total_sentences} kalimat yang krusial (CR={result.score}; "
        f"syarat: {' dan '.join(requirements)})."
    )


def _faithfulness_failure_reason(result: FaithfulnessResult) -> str:
    """Alasan koreksi yang menyebut klaim mana yang tidak didukung konteks."""
    unsupported = [v.statement for v in result.verdicts if not v.supported]
    shown = "; ".join(f'"{s}"' for s in unsupported[:3])
    if len(unsupported) > 3:
        shown += f" (+{len(unsupported) - 3} klaim lain)"
    return (
        f"Faithfulness={result.score} "
        f"({result.supported}/{result.total} pernyataan didukung konteks). "
        f"Klaim yang tidak didukung: {shown or 'tidak ada'}"
    )


def rewrite_question(
    llm: ChatGoogleGenerativeAI,
    question: str,
    reason: str,
    policy: RetryPolicy | None = None,
    progress: ProgressFn = None,
) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Tulis ulang pertanyaan agar lebih mudah dicari di vector store. "
                "Pertahankan maksud asli dan jangan menambahkan fakta baru.",
            ),
            ("human", "Pertanyaan awal:\n{question}\n\nAlasan koreksi:\n{reason}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return invoke_with_retry(
        chain,
        {"question": question, "reason": reason},
        policy=policy,
        label="tulis ulang pertanyaan",
        log=progress,
    ).strip()


@dataclass(frozen=True)
class AttemptEvidence:
    """Bukti perhitungan metrik pada satu percobaan retrieval.

    Semua angka di sini hasil aritmetika atas langkah-langkah diskret
    (dekomposisi, vonis per pernyataan, ekstraksi kalimat), bukan nilai yang
    diminta langsung ke LLM. Dipakai untuk audit dan lampiran skripsi.
    """

    attempt: int
    question: str
    retrieval_k: int
    documents: int
    context_sentences: int
    crucial_sentences: int
    context_relevance: float
    hallucinated_sentences: int = 0
    faithfulness: float | None = None
    supported_statements: int = 0
    total_statements: int = 0
    unsupported_statements: list[str] = field(default_factory=list)
    decision: str = "belum-dinilai"
    reason: str = ""

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        return data


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    # Jumlah putaran pipeline yang benar-benar TUNTAS (0 bila tidak ada satu
    # pun yang selesai, mis. saat `degraded`). Pada jalur normal nilainya
    # `corrections + 1`; angka 1 di sini berarti "satu putaran tuntas", bukan
    # "satu panggilan LLM" maupun "satu percobaan jaringan".
    attempts: int
    corrections: int
    total_document: int
    used_documents: list[Document] = field(default_factory=list)
    # Hasil perhitungan metrik RAGAS pada percobaan terakhir (bukan skor LLM).
    faithfulness: float | None = None
    supported_statements: int = 0
    total_statements: int = 0
    context_relevance: float | None = None
    context_relevance_extracted: int = 0
    context_sentences: int = 0
    # Riwayat tiap percobaan dan alasan berhentinya loop, untuk audit.
    history: list[AttemptEvidence] = field(default_factory=list)
    stop_reason: str = ""
    # Jumlah label sitasi yang dibuang karena menunjuk sumber yang tidak ada
    # di konteks (lihat `sanitize_citations`). Angka > 0 berarti generasi
    # pertama mengarang sitasi; dipakai sebagai bukti pada lampiran evaluasi.
    citations_removed: int = 0
    # True bila loop berhenti karena LLM sedang tidak tersedia (mis. 503),
    # bukan karena metrik sudah memenuhi ambang. Jawaban yang dikembalikan
    # adalah hasil terbaik yang sempat didapat; `degraded_reason` memuat
    # penyebabnya.
    degraded: bool = False
    degraded_reason: str = ""


def answer_with_self_correction(
    question: str,
    settings: RagSettings,
    progress: ProgressFn = None,
) -> AnswerResult:
    """Pipeline RAG dengan self-correction berbasis metrik RAGAS.

    Dua gerbang keputusan yang dulu berupa vonis ya/tidak dari LLM kini berupa
    angka yang dihitung lebih dulu, lalu dibandingkan dengan ambang:

    1. Context Relevance  CR = |S_ext| / |S| >= ``context_relevance_min_ratio``
       **dan** |S_ext| >= ``context_relevance_min_sentences``
       (dihitung dari jumlah kalimat krusial, lihat ``evaluate_context_relevance``)
    2. Faithfulness       F  = |V| / |S|     >= ``faithfulness_threshold``
       (dihitung dari vonis per pernyataan, lihat ``evaluate_faithfulness``)

    ``history`` pada hasil menyimpan angka tiap percobaan beserta alasannya,
    sehingga keputusan loop dapat ditelusuri.
    """
    vector_store = load_vector_store(settings)
    llm = build_llm(settings)
    answer_chain = build_answer_chain(llm)
    # Penilai metrik memakai LLM terpisah dengan `metric_temperature` (default
    # 0.0). Kalau penilai ikut memakai temperature generasi, CR dan F menjadi
    # acak untuk konteks yang sama: gate bisa menolak jawaban yang sebenarnya
    # lolos hanya karena undian vonis berbeda.
    judge_llm = build_llm(replace(settings, temperature=settings.metric_temperature))
    policy = llm_retry_policy(settings)

    current_question = question
    last_answer = ""
    last_documents: list[Document] = []
    history: list[AttemptEvidence] = []
    corrections = 0
    current_k = settings.retrieval_k
    last_faithfulness: float | None = None
    last_supported = 0
    last_statements = 0
    last_cr: float | None = None
    last_extracted = 0
    last_sentence_count = 0
    last_citations_removed = 0
    stop_reason = ""

    def degraded_result(stage: str, exc: Exception, attempt: int) -> AnswerResult:
        """Hasil terbaik yang sudah ada ketika LLM berhenti bisa dihubungi.

        Dipakai supaya gangguan 503 tidak berubah menjadi HTTP 500 total:
        user tetap menerima jawaban parsial (bila sudah sempat dibuat) beserta
        penanda bahwa hasilnya belum lolos verifikasi penuh.
        """
        reason = f"LLM tidak tersedia saat {stage}: {describe_failure(exc)}"
        _report(progress, f"    [!] putaran gagal {attempt + 1}: {reason}")
        return AnswerResult(
            answer=last_answer or _SERVICE_UNAVAILABLE_ANSWER,
            # `attempts` = jumlah koreksi yang TUNTAS (`corrections`), bukan
            # `attempt + 1`: putaran yang gagal tidak menghasilkan apa pun,
            # jadi menghitungnya sebagai satu percobaan membuat satu kegagalan
            # terlihat seperti satu jawaban yang sudah disusun.
            attempts=corrections,
            corrections=corrections,
            total_document=len(last_documents),
            used_documents=last_documents,
            faithfulness=last_faithfulness,
            supported_statements=last_supported,
            total_statements=last_statements,
            context_relevance=last_cr,
            context_relevance_extracted=last_extracted,
            context_sentences=last_sentence_count,
            history=history,
            stop_reason=f"gangguan layanan LLM saat {stage}",
            citations_removed=last_citations_removed,
            degraded=True,
            degraded_reason=reason,
        )

    for attempt in range(settings.max_corrections + 1):
        # retrieval_k bertambah setiap kali terjadi koreksi,
        # sehingga koreksi berikutnya memeriksa lebih banyak dokumen.
        retriever = build_retriever(
            vector_store, replace(settings, retrieval_k=current_k)
        )
        try:
            retrieved_documents = invoke_with_retry(
                retriever,
                current_question,
                policy=policy,
                label="pencarian dokumen",
                log=progress,
            )
        except LlmUnavailable as exc:
            return degraded_result("pencarian dokumen", exc, attempt)
        # Ekspansi konteks lokal: ambil `context_expansion_window` chunk
        # sebelum & sesudah tiap chunk relevan (urutan baca) agar jawaban
        # yang berlanjut lintas halaman tidak terpotong.
        retrieved_documents = expand_context(
            retrieved_documents,
            vector_store,
            settings.context_expansion_window,
        )

        # --- Gate 1: Context Relevance, CR = |S_ext| / |S| ----------------
        try:
            relevance = evaluate_context_relevance(
                judge_llm, current_question, retrieved_documents, progress, policy
            )
        except LlmUnavailable as exc:
            return degraded_result("gate konteks", exc, attempt)
        last_cr = relevance.score
        last_extracted = relevance.extracted
        last_sentence_count = relevance.total_sentences
        evidence = AttemptEvidence(
            attempt=attempt + 1,
            question=current_question,
            retrieval_k=current_k,
            documents=len(retrieved_documents),
            context_sentences=relevance.total_sentences,
            crucial_sentences=relevance.extracted,
            context_relevance=relevance.score,
            hallucinated_sentences=len(relevance.unmatched),
        )
        _report(
            progress,
            f"    gate konteks : CR={relevance.score} "
            f"(|S_ext|/|S|={relevance.extracted}/{relevance.total_sentences})",
        )

        context_reason = ""
        if not context_relevance_gate(relevance, settings):
            context_reason = _context_failure_reason(relevance, settings)
            if attempt < settings.max_corrections:
                history.append(
                    replace(evidence, decision="tolak-konteks", reason=context_reason)
                )
                _report(progress, f"    koreksi      : {context_reason}")
                try:
                    current_question = rewrite_question(
                        llm, current_question, context_reason, policy, progress
                    )
                except LlmUnavailable as exc:
                    return degraded_result("menulis ulang pertanyaan", exc, attempt)
                corrections += 1
                current_k += settings.retrieval_k_increment
                continue
            _report(
                progress,
                "    gate konteks : DITOLAK, tetapi batas koreksi sudah tercapai "
                "-> tetap dijawab dengan konteks seadanya",
            )

        # --- Jawab, lalu Gate 2: Faithfulness, F = |V| / |S| -------------
        try:
            last_answer = invoke_with_retry(
                answer_chain,
                {"input": current_question, "context": retrieved_documents},
                policy=policy,
                label="menyusun jawaban",
                log=progress,
            )
        except LlmUnavailable as exc:
            return degraded_result("menyusun jawaban", exc, attempt)
        last_documents = retrieved_documents
        # Sitasi diverifikasi SEBELUM faithfulness: yang dinilai harus teks
        # yang benar-benar dikirim ke user, bukan versi yang masih memuat
        # nama dokumen/pasal/halaman karangan.
        last_answer, last_citations_removed = sanitize_citations(
            last_answer, len(retrieved_documents)
        )
        if last_citations_removed:
            _report(
                progress,
                f"    sitasi       : {last_citations_removed} label sumber "
                "fiktif dibuang (nomor sumber di luar konteks)",
            )
        try:
            grounding = evaluate_faithfulness(
                judge_llm,
                current_question,
                retrieved_documents,
                last_answer,
                progress,
                policy,
            )
        except LlmUnavailable as exc:
            return degraded_result("gate jawaban", exc, attempt)
        last_faithfulness = grounding.score
        last_supported = grounding.supported
        last_statements = grounding.total
        unsupported = [v.statement for v in grounding.verdicts if not v.supported]
        evidence = replace(
            evidence,
            faithfulness=grounding.score,
            supported_statements=grounding.supported,
            total_statements=grounding.total,
            unsupported_statements=unsupported,
        )
        _report(
            progress,
            f"    gate jawaban : F={grounding.score} "
            f"(|V|/|S|={grounding.supported}/{grounding.total})",
        )

        if faithfulness_gate(grounding, settings):
            accepted = "terima" if not context_reason else "terima-konteks-lemah"
            history.append(
                replace(
                    evidence,
                    decision=accepted,
                    reason=context_reason or "lolos kedua gate",
                )
            )
            stop_reason = "diterima" if not context_reason else context_reason
            return AnswerResult(
                answer=last_answer,
                attempts=attempt + 1,
                corrections=corrections,
                total_document=len(last_documents),
                used_documents=last_documents,
                faithfulness=last_faithfulness,
                supported_statements=last_supported,
                total_statements=last_statements,
                context_relevance=last_cr,
                context_relevance_extracted=last_extracted,
                context_sentences=last_sentence_count,
                history=history,
                stop_reason=stop_reason,
                citations_removed=last_citations_removed,
            )

        answer_reason = _faithfulness_failure_reason(grounding)
        history.append(
            replace(evidence, decision="tolak-jawaban", reason=answer_reason)
        )
        if attempt < settings.max_corrections:
            _report(progress, f"    koreksi      : {answer_reason}")
            try:
                current_question = rewrite_question(
                    llm, current_question, answer_reason, policy, progress
                )
            except LlmUnavailable as exc:
                return degraded_result("menulis ulang pertanyaan", exc, attempt)
            corrections += 1
            current_k += settings.retrieval_k_increment
            continue
        stop_reason = (
            "faithfulness masih di bawah ambang setelah "
            f"{corrections} koreksi ({answer_reason})"
        )

    return AnswerResult(
        answer=last_answer,
        attempts=settings.max_corrections + 1,
        corrections=corrections,
        total_document=len(last_documents),
        used_documents=last_documents,
        faithfulness=last_faithfulness,
        supported_statements=last_supported,
        total_statements=last_statements,
        context_relevance=last_cr,
        context_relevance_extracted=last_extracted,
        context_sentences=last_sentence_count,
        history=history,
        stop_reason=stop_reason or "batas koreksi tercapai",
        citations_removed=last_citations_removed,
    )
