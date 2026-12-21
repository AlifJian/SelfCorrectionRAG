"""Perhitungan metrik RAGAS secara eksplisit (bukan minta skor jadi ke LLM).

Modul ini mengimplementasikan tiga metrik dari paper:

    Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023/2024).
    RAGAS: Automated Evaluation of Retrieval Augmented Generation.
    EACL 2024, 150-158. https://doi.org/10.18653/v1/2024.eacl-long.8

Ciri utama implementasi ini: LLM TIDAK pernah dimintai "skor 0-10" atau
"ya/tidak secara keseluruhan". LLM hanya dipakai untuk tugas-tugas kecil yang
diskret (dekomposisi, verifikasi, ekstraksi), lalu skor akhir dihitung dengan
aritmetika biasa sesuai rumus paper. Jadi angkanya bisa diaudit.

1. FAITHFULNESS                F  = |V| / |S|
   - Langkah 1: dekomposisi jawaban -> |S| pernyataan atomik.
   - Langkah 2: verifikasi tiap pernyataan terhadap konteks satu per satu.
   - |V| = banyak pernyataan yang lulus verifikasi.

2. CONTEXT RELEVANCE           CR = |S_ext| / |S|
   - |S|     = seluruh kalimat pada konteks (dihitung lokal, bukan oleh LLM).
   - |S_ext| = kalimat konteks yang benar-benar krusial untuk menjawab.
     Hasil ekstraksi LLM dicocokkan dulu ke kalimat konteks, sehingga kalimat
     yang dikarang (tidak ada di konteks) TIDAK ikut menambah skor.

3. ANSWER RELEVANCE            AR = (1/n) * sum_i cos_sim(q, q_i)
   - q_i = pertanyaan yang di-generate ulang dari jawaban.
   - Skor tinggi berarti jawaban benar-benar "menjawab" pertanyaan awal.

Efisiensi panggilan LLM
--------------------
Verifikasi pernyataan dikirim sebagai SATU permintaan berisi seluruh daftar
pernyataan (sesuai paper: "Provide a final verdict for each statement in order
at the end in the given format"), jadi satu perhitungan Faithfulness butuh 2
panggilan (dekomposisi + verifikasi), bukan 1 + |S|. Context Relevance cukup 1
panggilan (ekstraksi). Tidak ada panggilan yang berbunyi "beri skor 0-10".

Prompt tiap langkah disimpan apa adanya di ``RAGAS_PROMPTS`` dan dapat dicetak
sebagai Markdown lewat :func:`prompts_markdown` untuk lampiran skripsi.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from llm_retry import RetryPolicy, invoke_with_retry


# ---------------------------------------------------------------------------
# Pemecah kalimat (heuristik, tanpa model / tanpa API)
# ---------------------------------------------------------------------------

# Batas kalimat: setelah . ! ? lalu spasi, dan karakter berikutnya pembuka
# kalimat (huruf kapital, tanda kutip, kurung, atau bullet).
_SENTENCE_SPLIT_RE = re.compile('(?<=[.!?])\\s+(?=["(\u201c\u2018\\[A-Z])')

# Penanda awal butir daftar yang perlu dibuang agar pencocokan kalimat stabil.
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-•*]|\(?\d{1,3}[.)]|[a-z][.)])\s+")

# Akhir satuan teks: kalimat sudah tuntas sehingga baris berikutnya dianggap
# bagian baru, bukan lanjutan baris yang terpotong.
_UNIT_END_RE = re.compile(r"[.!?:;\]»]\s*$")

# Singkatan yang titiknya BUKAN akhir kalimat.
_ABBREVIATIONS = {
    "hal", "hlm", "no", "nomor", "dsb", "dll", "dst", "mis", "sbb", "dr", "ir",
    "prof", "dkk", "yth", "tgl", "sda", "vs", "al", "a.n", "s.d", "u.p", "yg",
    "dgn", "tdk", "jl", "eks", "halaman",
}


def _clean_sentence(text: str) -> str:
    """Buang penanda butir daftar dan rapikan spasi."""
    text = _LIST_MARKER_RE.sub("", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _ends_with_abbreviation(sentence: str) -> bool:
    token = sentence.rstrip().rstrip(".").split(" ")[-1].lower()
    return token in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Pecah teks menjadi daftar kalimat.

    Dipakai untuk menghitung |S| pada Context Relevance dan sebagai bahan
    pencocokan hasil ekstraksi LLM. Bersifat deterministik supaya angka yang
    dilaporkan dapat direproduksi tanpa memanggil API.

    Tiga tahap, karena teks hasil ekstraksi PDF tidak rapi:
    1. Baris yang terpotong (soft wrap) disambung kembali ke baris sebelumnya.
       Baris baru dianggap satuan tersendiri bila baris sebelumnya sudah
       berakhir dengan tanda baca penutup, atau bila baris ini diawali penanda
       butir daftar ("1.", "a.", "-").
    2. Penanda butir daftar dibuang agar kalimat bisa dicocokkan dengan hasil
       ekstraksi LLM.
    3. Pemecahan kalimat pada ".", "!", "?" yang diikuti huruf kapital, dengan
       pengecualian singkatan ("hal.", "dsb.", "No.").
    """
    if not text:
        return []
    parts: list[str] = []
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")

    for unit in _merge_wrapped_lines(normalized):
        # Penanda butir dibuang SEBELUM pemecahan kalimat; kalau tidak, "1."
        # pada "1. Mahasiswa…" akan ikut terpecah menjadi kalimat tersendiri.
        for raw in _SENTENCE_SPLIT_RE.split(_LIST_MARKER_RE.sub("", unit)):
            piece = _clean_sentence(raw)
            if not piece:
                continue
            # "…pada hal." + "35 Ketentuan…" seharusnya satu kalimat.
            if parts and _ends_with_abbreviation(parts[-1]):
                parts[-1] = f"{parts[-1]} {piece}"
            else:
                parts.append(piece)
    return parts


def _merge_wrapped_lines(text: str) -> list[str]:
    """Gabungkan baris yang merupakan lanjutan kalimat sebelumnya."""
    units: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        starts_new = _LIST_MARKER_RE.match(line) is not None
        if (
            units
            and not starts_new
            and not _UNIT_END_RE.search(units[-1])
        ):
            units[-1] = f"{units[-1]} {line}"
        else:
            units.append(line)
    return units



def _normalize_for_match(text: str) -> str:
    """Normalisasi untuk pencocokan: huruf kecil, tanpa tanda baca."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_insufficient(text: str) -> bool:
    """True bila teks adalah penanda "tidak ada kalimat relevan" milik paper."""
    normalized = _normalize_for_match(text)
    return "informasi tidak cukup" in normalized or "insufficient information" in normalized


# ---------------------------------------------------------------------------
# Prompt (mengikuti paper apa adanya, hanya diterjemahkan ke Bahasa Indonesia)
# ---------------------------------------------------------------------------
#
# Semua prompt dikirim sebagai pesan "human" tunggal, sama seperti paper: tidak
# ada pesan "system" tambahan, dan tidak ada permintaan skor. Tugas LLM dibatasi
# pada langkah diskret: memecah jawaban, memberi vonis Ya/Tidak per pernyataan,
# menyalin kalimat krusial, dan membuat pertanyaan dari jawaban. Angka akhirnya
# dihitung oleh fungsi di modul ini dengan aritmetika biasa.
#
# Rujukan prompt:
#   Es, James, Espinosa-Anke, Schockaert (2024). RAGAS: Automated Evaluation
#   of Retrieval Augmented Generation. EACL 2024, 150-158.

PROMPT_DECOMPOSE = """Diberikan sebuah pertanyaan dan jawaban, buat satu atau lebih pernyataan dari setiap kalimat pada jawaban yang diberikan.

pertanyaan: {question}
jawaban: {answer}"""

PROMPT_VERIFY = """Pertimbangkan konteks yang diberikan dan pernyataan-pernyataan berikut, lalu tentukan apakah pernyataan tersebut didukung oleh informasi yang ada pada konteks. Berikan penjelasan singkat untuk setiap pernyataan sebelum sampai pada vonis (Ya/Tidak). Berikan vonis akhir untuk setiap pernyataan secara berurutan di bagian akhir dalam format yang diminta. Jangan menyimpang dari format yang diminta.

pernyataan:
{statements}
konteks: {context}"""

PROMPT_CONTEXT_RELEVANCE = """Ekstrak kalimat-kalimat relevan dari konteks yang diberikan yang berpotensi membantu menjawab pertanyaan berikut. Jika tidak ada kalimat relevan yang ditemukan, atau jika Anda menilai pertanyaan tidak dapat dijawab dari konteks yang diberikan, kembalikan frasa "Informasi Tidak Cukup". Saat mengekstrak kalimat kandidat, Anda tidak diperbolehkan mengubah kalimat apa pun dari konteks yang diberikan.

pertanyaan: {question}
konteks: {context}"""

PROMPT_ANSWER_RELEVANCE = """Buat pertanyaan untuk jawaban yang diberikan. Buat {n} pertanyaan yang berbeda, semuanya harus benar-benar terjawab oleh jawaban tersebut.

jawaban: {answer}
pertanyaan yang dihasilkan:"""

RAGAS_PROMPTS: dict[str, str] = {
    "faithfulness - dekomposisi (langkah 1)": PROMPT_DECOMPOSE,
    "faithfulness - verifikasi (langkah 2)": PROMPT_VERIFY,
    "context relevance - ekstraksi kalimat": PROMPT_CONTEXT_RELEVANCE,
    "answer relevance - generate pertanyaan": PROMPT_ANSWER_RELEVANCE,
}


def prompts_markdown() -> str:
    """Kembalikan semua prompt sebagai blok Markdown (untuk lampiran skripsi)."""
    lines = [
        "# Prompt RAGAS yang dipakai",
        "",
        "Diadaptasi dari Es, James, Espinosa-Anke & Schockaert (2024), *RAGAS:",
        "Automated Evaluation of Retrieval Augmented Generation*, EACL 2024,",
        "150-158, https://doi.org/10.18653/v1/2024.eacl-long.8",
        "",
    ]
    for name, text in RAGAS_PROMPTS.items():
        lines += [f"## {name}", "", "```text", text, "```", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Skema keluaran terstruktur (tugas kecil yang diskret untuk LLM)
# ---------------------------------------------------------------------------


class StatementList(BaseModel):
    """Hasil dekomposisi jawaban (langkah 1 Faithfulness)."""

    statements: list[str] = Field(
        default_factory=list,
        description="Daftar pernyataan atomik. Satu fakta per butir.",
    )


class ClaimVerdict(BaseModel):
    """Vonis untuk SATU pernyataan (langkah 2 Faithfulness)."""

    supported: bool = Field(
        description="True hanya jika konteks secara eksplisit mendukung pernyataan."
    )
    reason: str = Field(default="", description="Penjelasan singkat sebelum vonis.")


class StatementVerdicts(BaseModel):
    """Seluruh vonis, URUT sesuai urutan pernyataan yang dikirim (sesuai paper)."""

    verdicts: list[ClaimVerdict] = Field(
        default_factory=list,
        description="Satu vonis per pernyataan, urut sesuai daftar pernyataan.",
    )


class CrucialSentences(BaseModel):
    """Hasil ekstraksi kalimat krusial (Context Relevance)."""

    sentences: list[str] = Field(
        default_factory=list,
        description="Kalimat konteks yang krusial, disalin persis. Kosong bila tidak ada.",
    )


class GeneratedQuestions(BaseModel):
    """Hasil generate ulang pertanyaan (Answer Relevance)."""

    questions: list[str] = Field(
        default_factory=list,
        description="Pertanyaan yang jawabannya adalah teks yang diberikan.",
    )


class DirectScore(BaseModel):
    """Skor langsung ala GPT Score (baseline pembanding, bukan metrik utama)."""

    score: float = Field(ge=0, le=10, description="Skor 0-10 untuk aspek yang diminta.")


# ---------------------------------------------------------------------------
# Hasil perhitungan
# ---------------------------------------------------------------------------


@dataclass
class StatementVerdict:
    statement: str
    supported: bool
    reason: str = ""


@dataclass
class FaithfulnessResult:
    """F = |V| / |S|."""

    score: float
    supported: int
    total: int
    verdicts: list[StatementVerdict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ContextRelevanceResult:
    """CR = |S_ext| / |S|."""

    score: float
    total_sentences: int
    extracted: int
    matched_sentences: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    total_sentences_text: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AnswerRelevanceResult:
    """AR = (1/n) * sum cos_sim(q, q_i)."""

    score: float
    questions: list[str] = field(default_factory=list)
    similarities: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


ProgressFn = Callable[[str], None] | None


def _report(progress: ProgressFn, message: str) -> None:
    if progress is not None:
        progress(message)


# ---------------------------------------------------------------------------
# 1. Faithfulness
# ---------------------------------------------------------------------------


def decompose_answer(
    llm: BaseChatModel,
    answer: str,
    progress: ProgressFn = None,
    question: str = "",
    policy: RetryPolicy | None = None,
) -> list[str]:
    """Langkah 1: pecah jawaban menjadi pernyataan atomik (1 panggilan LLM).

    Prompt persis seperti paper: "Given a question and answer, create one or more
    statements from each sentence in the given answer."
    """
    prompt = ChatPromptTemplate.from_messages([("human", PROMPT_DECOMPOSE)])
    chain = prompt | llm.with_structured_output(StatementList)
    result: StatementList = invoke_with_retry(
        chain,
        {"question": question, "answer": answer},
        policy=policy,
        label="dekomposisi jawaban",
        log=progress,
    )
    statements = [s.strip() for s in (result.statements or []) if s and s.strip()]
    _report(progress, f"    dekomposisi -> {len(statements)} pernyataan")
    return statements


def verify_statements(
    llm: BaseChatModel,
    statements: list[str],
    context: str,
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> list[ClaimVerdict]:
    """Langkah 2: verifikasi SELURUH pernyataan dalam satu panggilan.

    Sesuai paper, vonis diminta "for each statement in order at the end".
    Bila jumlah vonis yang dikembalikan model kurang dari jumlah pernyataan,
    sisa pernyataan dianggap TIDAK didukung (konservatif) supaya |V| tidak bisa
    naik karena jawaban model yang tidak lengkap.
    """
    if not statements:
        return []

    bullets = "\n".join(f"- {statement}" for statement in statements)
    prompt = ChatPromptTemplate.from_messages([("human", PROMPT_VERIFY)])
    chain = prompt | llm.with_structured_output(StatementVerdicts)
    result: StatementVerdicts = invoke_with_retry(
        chain,
        {"statements": bullets, "context": context},
        policy=policy,
        label="verifikasi pernyataan",
        log=progress,
    )

    verdicts = list(result.verdicts or [])
    if len(verdicts) < len(statements):
        _report(
            progress,
            f"    [!] hanya {len(verdicts)}/{len(statements)} vonis dikembalikan; "
            "sisanya dianggap TIDAK didukung",
        )
        verdicts += [
            ClaimVerdict(supported=False, reason="Vonis tidak dikembalikan model.")
            for _ in range(len(statements) - len(verdicts))
        ]
    return verdicts[: len(statements)]


def faithfulness(
    llm: BaseChatModel,
    answer: str,
    context: str,
    progress: ProgressFn = None,
    question: str = "",
    policy: RetryPolicy | None = None,
) -> FaithfulnessResult:
    """Hitung F = |V| / |S| secara eksplisit (2 panggilan LLM).

    |S| = jumlah pernyataan hasil dekomposisi jawaban.
    |V| = jumlah pernyataan yang divonis didukung konteks.
    Tidak ada panggilan LLM yang meminta nilai F.
    """
    statements = decompose_answer(llm, answer, progress, question, policy)
    if not statements:
        return FaithfulnessResult(score=0.0, supported=0, total=0, verdicts=[])

    raw_verdicts = verify_statements(llm, statements, context, progress, policy)
    verdicts = [
        StatementVerdict(
            statement=statement,
            supported=bool(verdict.supported),
            reason=verdict.reason or "",
        )
        for statement, verdict in zip(statements, raw_verdicts)
    ]

    supported = sum(1 for v in verdicts if v.supported)
    _report(progress, f"    verifikasi  -> {supported}/{len(statements)} didukung")
    # F = |V| / |S|
    score = supported / len(statements)
    return FaithfulnessResult(
        score=round(score, 4),
        supported=supported,
        total=len(statements),
        verdicts=verdicts,
    )


# ---------------------------------------------------------------------------
# 2. Context Relevance
# ---------------------------------------------------------------------------


def extract_crucial_sentences(
    llm: BaseChatModel,
    question: str,
    context: str,
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> list[str]:
    """Minta LLM menyalin kalimat krusial (harus persis, tanpa diubah).

    Prompt memakai penanda "Informasi Tidak Cukup" seperti paper; penanda itu
    tidak diperlakukan sebagai kalimat krusial.
    """
    prompt = ChatPromptTemplate.from_messages(
        [("human", PROMPT_CONTEXT_RELEVANCE)]
    )
    chain = prompt | llm.with_structured_output(CrucialSentences)
    result: CrucialSentences = invoke_with_retry(
        chain,
        {"question": question, "context": context},
        policy=policy,
        label="ekstraksi kalimat krusial",
        log=progress,
    )
    sentences = [
        s.strip()
        for s in (result.sentences or [])
        if s and s.strip() and not _is_insufficient(s)
    ]
    _report(progress, f"    ekstraksi  -> {len(sentences)} kalimat diklaim krusial")
    return sentences


def context_relevance(
    llm: BaseChatModel,
    question: str,
    context: str,
    context_sentences: list[str] | None = None,
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> ContextRelevanceResult:
    """Hitung CR = |S_ext| / |S| secara eksplisit.

    ``context_sentences`` adalah daftar kalimat pembentuk konteks. Bila tidak
    diberikan, dihitung dari ``context`` memakai :func:`split_sentences`.
    Pemisahan parameter ini penting: kalau konteks disajikan dengan header
    (mis. "[Sumber 1: ... - Halaman 35]"), header tidak dihitung sebagai kalimat.

    Hasil ekstraksi LLM dicocokkan lebih dulu ke kalimat konteks. Kalimat yang
    dikarang LLM (tidak ditemukan di konteks) masuk ke ``unmatched`` dan TIDAK
    menambah |S_ext| — mencegah skor naik karena halusinasi penilai.
    """
    sentences = (
        list(context_sentences)
        if context_sentences is not None
        else split_sentences(context)
    )
    total = len(sentences)
    if total == 0:
        return ContextRelevanceResult(
            score=0.0,
            total_sentences=0,
            extracted=0,
            total_sentences_text=[],
        )

    index = [_normalize_for_match(s) for s in sentences]
    claimed = extract_crucial_sentences(llm, question, context, progress, policy)

    matched_indices: set[int] = set()
    matched_sentences: list[str] = []
    unmatched: list[str] = []
    for item in claimed:
        normalized = _normalize_for_match(item)
        if not normalized:
            continue
        hits = {
            position
            for position, sentence in enumerate(index)
            if sentence
            and (
                normalized == sentence
                or normalized in sentence
                or sentence in normalized
            )
        }
        if hits:
            matched_indices |= hits
            matched_sentences.append(item)
        else:
            unmatched.append(item)

    extracted = len(matched_indices)
    _report(
        progress,
        f"    cocokkan   -> {extracted} kalimat cocok, {len(unmatched)} tidak ada di konteks",
    )
    # CR = |S_ext| / |S|
    score = extracted / total
    return ContextRelevanceResult(
        score=round(score, 4),
        total_sentences=total,
        extracted=extracted,
        matched_sentences=matched_sentences,
        unmatched=unmatched,
        total_sentences_text=sentences,
    )


# ---------------------------------------------------------------------------
# 3. Answer Relevance
# ---------------------------------------------------------------------------


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def generate_questions(
    llm: BaseChatModel,
    answer: str,
    n: int = 3,
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> list[str]:
    """Buat ulang pertanyaan dari jawaban (prompt ala paper, n pertanyaan).

    Paper mengulang prompt "Generate question for the given answer" sebanyak n
    kali; di sini n pertanyaan diminta dalam satu panggilan agar hemat kuota,
    dengan maksud yang sama.
    """
    prompt = ChatPromptTemplate.from_messages(
        [("human", PROMPT_ANSWER_RELEVANCE)]
    )
    chain = prompt | llm.with_structured_output(GeneratedQuestions)
    result: GeneratedQuestions = invoke_with_retry(
        chain,
        {"answer": answer, "n": n},
        policy=policy,
        label="membuat pertanyaan balik",
        log=progress,
    )
    questions = [q.strip() for q in (result.questions or []) if q and q.strip()]
    _report(progress, f"    generate   -> {len(questions)} pertanyaan dari jawaban")
    return questions


def answer_relevance(
    llm: BaseChatModel,
    question: str,
    answer: str,
    embeddings: Embeddings,
    n: int = 3,
    progress: ProgressFn = None,
    policy: RetryPolicy | None = None,
) -> AnswerRelevanceResult:
    """Hitung AR = (1/n) * sum cos_sim(q, q_i)."""
    generated = generate_questions(llm, answer, n, progress, policy)
    if not generated:
        return AnswerRelevanceResult(score=0.0)

    query_vector = embeddings.embed_query(question)
    generated_vectors = embeddings.embed_documents(generated)
    similarities = [
        round(_cosine(query_vector, vector), 4) for vector in generated_vectors
    ]
    score = sum(similarities) / len(similarities)
    return AnswerRelevanceResult(
        score=round(score, 4),
        questions=generated,
        similarities=similarities,
    )


# ---------------------------------------------------------------------------
# Baseline pembanding: skor langsung ala GPT Score (Es et al., Tabel 1)
# ---------------------------------------------------------------------------

DIRECT_ASPECTS = {
    "faithfulness": (
        "sejauh mana jawaban hanya memuat klaim yang didukung oleh konteks "
        "(tanpa halusinasi)"
    ),
    "context_relevance": (
        "sejauh mana konteks yang diambil hanya memuat informasi yang benar-benar "
        "dibutuhkan untuk menjawab pertanyaan (tanpa informasi berlebih)"
    ),
}


def direct_score(
    llm: BaseChatModel,
    aspect: str,
    question: str,
    context: str,
    answer: str,
    policy: RetryPolicy | None = None,
) -> float:
    """Skor 0-1 dengan cara 'minta nilai langsung' (baseline, bukan metrik utama).

    Sengaja disediakan untuk membandingkan pendekatan dekomposisi ala RAGAS
    dengan pendekatan skor langsung, seperti pada Tabel 1 paper.
    """
    description = DIRECT_ASPECTS.get(aspect, aspect)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Nilai kualitas sistem RAG untuk aspek: " + description + ". "
                "Beri skor 0 sampai 10 (0 = sangat buruk, 10 = sangat baik). "
                "Nilai secara keseluruhan, tanpa penjelasan.",
            ),
            (
                "human",
                "Pertanyaan:\n{question}\n\nKonteks:\n{context}\n\nJawaban:\n{answer}",
            ),
        ]
    )
    chain = prompt | llm.with_structured_output(DirectScore)
    result: DirectScore = invoke_with_retry(
        chain,
        {"question": question, "context": context, "answer": answer},
        policy=policy,
        label=f"skor langsung ({aspect})",
    )
    return round(float(result.score) / 10.0, 4)


# ---------------------------------------------------------------------------
# Keterangan rumus (dipakai oleh skrip evaluasi untuk laporan)
# ---------------------------------------------------------------------------

METRIC_DEFINITIONS = {
    "faithfulness": (
        "F = |V| / |S| - jawaban dipecah menjadi |S| pernyataan atomik, "
        "lalu tiap pernyataan diverifikasi ke konteks; |V| yang didukung."
    ),
    "context_relevance": (
        "CR = |S_ext| / |S| - |S| = jumlah kalimat konteks (dihitung lokal), "
        "|S_ext| = kalimat krusial yang berhasil dipadankan ke konteks."
    ),
    "answer_relevance": (
        "AR = (1/n) * sum cos_sim(q, q_i) - q_i adalah pertanyaan yang "
        "di-generate ulang dari jawaban."
    ),
}


__all__ = [
    "split_sentences",
    "decompose_answer",
    "verify_statements",
    "faithfulness",
    "extract_crucial_sentences",
    "context_relevance",
    "generate_questions",
    "answer_relevance",
    "direct_score",
    "prompts_markdown",
    "RAGAS_PROMPTS",
    "PROMPT_DECOMPOSE",
    "PROMPT_VERIFY",
    "PROMPT_CONTEXT_RELEVANCE",
    "PROMPT_ANSWER_RELEVANCE",
    "FaithfulnessResult",
    "ContextRelevanceResult",
    "AnswerRelevanceResult",
    "StatementVerdict",
    "METRIC_DEFINITIONS",
    "DIRECT_ASPECTS",
]
