from __future__ import annotations

import time
import argparse
import os
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Literal

from dotenv import load_dotenv
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field


DEFAULT_SOURCE_DIR = Path("data/source")
DEFAULT_VECTOR_DIR = Path("storage/chroma")
DEFAULT_COLLECTION_NAME = "project_rag"


class Grade(BaseModel):
    decision: Literal["yes", "no"] = Field(
        description="Use 'yes' only when the checked item passes the instruction."
    )
    reason: str = Field(description="Short reason for the decision.")


@dataclass(frozen=True)
class RagSettings:
    source_dir: Path = DEFAULT_SOURCE_DIR
    vector_dir: Path = DEFAULT_VECTOR_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_k: int = 5
    retrieval_k_increment: int = 5
    max_corrections: int = 2
    search_type: Literal["similarity", "mmr"] = "mmr"
    search_fetch_k: int = 20
    search_lambda_mult: float = 0.7
    context_expansion: int = 3
    context_expansion_boundary: Literal["none", "bab", "sub_bab"] = "sub_bab"
    model_name: str = "gemini-3.1-flash-lite"
    temperature: float = 0.0


def build_llm(settings: RagSettings) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.model_name, temperature=settings.temperature
    )


def build_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")


def require_api_key() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY belum diatur. Salin .env.example menjadi .env lalu isi API key."
        )


def validate_vector_output_dir(source_dir: Path, vector_dir: Path) -> None:
    resolved_source = source_dir.resolve()
    resolved_vector = vector_dir.resolve()
    resolved_cwd = Path.cwd().resolve()

    protected_paths = {resolved_source, resolved_cwd, resolved_cwd.parent}
    vector_overlaps_source = (
        resolved_vector.is_relative_to(resolved_source)
        or resolved_source.is_relative_to(resolved_vector)
    )

    if (
        resolved_vector in protected_paths
        or resolved_vector.anchor == str(resolved_vector)
        or vector_overlaps_source
    ):
        raise ValueError(
            f"Folder vector output tidak aman untuk diganti otomatis: {resolved_vector}"
        )


def ocr_pdf(file_path: Path, dpi: int = 300) -> list[Document]:
    """OCR untuk PDF tanpa lapisan teks (hasil scan), per halaman.

    Menggunakan PyMuPDF untuk merender tiap halaman menjadi gambar,
    lalu RapidOCR (ONNX) untuk mengekstrak teks. Impor pustaka dilakukan
    lazy agar tidak membebani proses yang tidak membutuhkan OCR.
    """
    import fitz  # PyMuPDF
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    documents: list[Document] = []
    with fitz.open(str(file_path)) as pdf:
        for i, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(dpi=dpi)
            image_bytes = pix.tobytes("png")
            result, _ = ocr(image_bytes)  # result: list of [box, teks, skor]
            text = "\n".join(line[1] for line in result) if result else ""
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": str(file_path), "page": i},
                )
            )
    return documents


def load_file_by_page(file_path: Path) -> list[Document]:
    """Memuat satu file menjadi unit-unit per halaman.

    - PDF: setiap halaman menjadi satu dokumen (metadata 'page' 1-based).
      Jika seluruh halaman kosong (PDF hasil scan), otomatis di-OCR.
    - TXT/MD: seluruh isi file menjadi satu dokumen dengan page = 1.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        documents = PyPDFLoader(str(file_path)).load()
        for doc in documents:
            # PyPDFLoader memakai nomor halaman 0-based -> ubah jadi 1-based
            doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1
        if all(not doc.page_content.strip() for doc in documents):
            print(
                f"PDF tanpa teks terdeteksi ({file_path.name}), "
                "menjalankan OCR..."
            )
            documents = ocr_pdf(file_path)
        return documents

    if suffix in (".txt", ".md"):
        content = file_path.read_text(encoding="utf-8")
        return [
            Document(
                page_content=content,
                metadata={"source": str(file_path), "page": 1},
            )
        ]

    raise ValueError(
        f"Tipe file tidak didukung: {suffix}. Gunakan .txt, .md, atau .pdf."
    )


def load_documents_by_page(source_dir: Path) -> list[Document]:
    """Memuat semua dokumen dari folder sumber dengan metode indeks per halaman.

    Hasilnya adalah daftar unit dokumen per halaman (PDF) atau per file
    (TXT/MD), lengkap dengan metadata 'page'.
    """
    if not source_dir.exists():
        raise FileNotFoundError(f"Folder sumber tidak ditemukan: {source_dir}")

    loaders = [
        DirectoryLoader(
            str(source_dir),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=True,
        ),
        DirectoryLoader(
            str(source_dir),
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=True,
        ),
        DirectoryLoader(
            str(source_dir),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True,
        ),
    ]

    documents: list[Document] = []
    for loader in loaders:
        for doc in loader.load():
            if "page" not in doc.metadata:
                # File teks tidak punya halaman alami -> satu file = satu halaman
                doc.metadata["page"] = 1
            else:
                # PDF: nomor halaman 0-based dari PyPDFLoader -> 1-based
                doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1
            documents.append(doc)

    if not documents:
        raise ValueError(
            f"Tidak ada dokumen .txt, .md, atau .pdf di folder sumber: {source_dir}"
        )

    return documents


def split_documents_per_page(
    documents: Iterable[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Memecah dokumen per halaman: chunk TIDAK pernah melewati batas halaman.

    Setiap chunk menyimpan metadata 'page' (nomor halaman asal) dan
    'chunk_index' (urutan chunk di dalam halaman), sehingga jawaban bisa
    mencantumkan sumber halaman yang akurat.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for doc in documents:
        page = doc.metadata.get("page", 1)
        page_chunks = splitter.split_documents([doc])
        for index, chunk in enumerate(page_chunks, start=1):
            chunk.metadata["page"] = page
            chunk.metadata["chunk_index"] = index
            chunks.append(chunk)
    return chunks


def add_chunks_with_rate_limit(
    vector_store: Chroma, chunks: list[Document], batch_size: int = 10
) -> None:
    """Menambahkan chunk ke vector store bertahap agar tidak kena limit API."""
    total_batches = (len(chunks) // batch_size) + 1

    print(
        f"Memulai proses embedding ke Google API. "
        f"Total {len(chunks)} chunk dalam {total_batches} batch."
    )

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vector_store.add_documents(batch)
        print(
            f" -> Batch {i // batch_size + 1}/{total_batches} berhasil di-index. "
            "Jeda 5 detik..."
        )
        time.sleep(5)  # Istirahat 5 detik agar tidak dimarahi server Google


def recreate_vector_store(settings: RagSettings) -> tuple[Chroma, int]:
    """Membangun ulang vector store Chroma (indeks per halaman)."""
    validate_vector_output_dir(settings.source_dir, settings.vector_dir)

    if settings.vector_dir.exists():
        shutil.rmtree(settings.vector_dir)

    documents = load_documents_by_page(settings.source_dir)
    chunks = split_documents_per_page(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = annotate_sections(chunks)

    vector_store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=build_embeddings(),
        persist_directory=str(settings.vector_dir),
    )

    add_chunks_with_rate_limit(vector_store, chunks)

    return vector_store, len(chunks)


def index_uploaded_file(
    settings: RagSettings, file_path: Path
) -> tuple[Chroma, int, int]:
    """Mengindeks satu file hasil unggahan ke vector store yang sudah ada.

    Mengembalikan (store, jumlah_chunk, jumlah_halaman).
    """
    documents = load_file_by_page(file_path)
    chunks = split_documents_per_page(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = annotate_sections(chunks)

    vector_store = load_vector_store(settings)
    add_chunks_with_rate_limit(vector_store, chunks)

    return vector_store, len(chunks), len(documents)


def load_vector_store(settings: RagSettings) -> Chroma:
    """Memuat vector store Chroma (embedding dense Gemini)."""
    if not settings.vector_dir.exists():
        raise FileNotFoundError(
            f"Vector store belum ada: {settings.vector_dir}. Jalankan command 'index' dulu."
        )

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=build_embeddings(),
        persist_directory=str(settings.vector_dir),
    )


def build_retriever(vector_store: Chroma, settings: RagSettings):
    """Membangun retriever Chroma sesuai tipe pencarian.

    - "similarity": ambil top-k chunk paling mirip embedding.
    - "mmr": Maximal Marginal Relevance — mengambil chunk yang relevan
      sekaligus beragam, sehingga chunk redundan/noise (mis. bagian lain
      yang kebetulan memuat kata 'bimbingan') tidak memboroskan slot top-k.
    """
    if settings.search_type == "mmr":
        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": settings.retrieval_k,
                "fetch_k": settings.search_fetch_k,
                "lambda_mult": settings.search_lambda_mult,
            },
        )
    return vector_store.as_retriever(search_kwargs={"k": settings.retrieval_k})


# Pola heading untuk metadata bab/sub_bab (deteksi offline, deterministik).
# - BAB: baris "BAB X" KAPITAL di barisnya sendiri (mis. "BAB I  ").
#   Kata "Bab" campuran huruf dalam prosa ("Bab ini memuat ...",
#   "Bab 4 menjelaskan ...") tidak dianggap heading.
BAB_RE = re.compile(r"^BAB\s+([IVXLC\d]+)\s*$", re.MULTILINE)
# - Sub-bab: baris "X.Y[.Z[.W]] Judul" (1-4 level) dengan judul diawali
#   huruf kapital. Baris daftar isi yang memuat titik pemandu "…" (U+2026)
#   diabaikan agar entri TOC (mis. "5.1. Wisuda … 62") tidak terdeteksi.
SUB_BAB_RE = re.compile(r"^(\d+(?:\.\d+){1,3})\.?\s+[A-Z]", re.MULTILINE)


def annotate_sections(chunks: list[Document]) -> list[Document]:
    """Menandai tiap chunk dengan metadata 'bab' dan 'sub_bab'.

    Deteksi berbasis teks, deterministik, offline (tanpa LLM/API):

    - ``bab``: baris "BAB X" kapital -> nilai "I", "II", ..., "VI".
    - ``sub_bab``: baris "X.Y[.Z[.W]] Judul" -> nilai "3.6.2", "1.2.3.4" dst.

    Heading TERAKHIR yang ditemukan di sebuah chunk disebarkan (propagasi
    maju) ke chunk-chunk berikutnya dalam dokumen yang sama sampai heading
    baru muncul, karena isi satu bab/sub-bab biasanya membentang lintas
    halaman. Ini yang membuat ekspansi konteks bisa "berhenti di seksi
    yang sama" tanpa memerlukan LLM.
    """
    current = {"source": None, "bab": None, "sub_bab": None}
    for doc in chunks:
        meta = doc.metadata or {}
        source = str(meta.get("source", "unknown"))
        if source != current["source"]:
            # Dokumen baru -> reset state heading.
            current = {"source": source, "bab": None, "sub_bab": None}

        text = doc.page_content or ""
        for match in BAB_RE.finditer(text):
            current["bab"] = match.group(1).upper()
        for match in SUB_BAB_RE.finditer(text):
            nl = text.find("\n", match.start())
            line = text[match.start(): nl if nl != -1 else len(text)]
            if "\u2026" in line:  # baris daftar isi (titik pemandu "…")
                continue
            current["sub_bab"] = match.group(1)

        meta["bab"] = current["bab"]
        meta["sub_bab"] = current["sub_bab"]
    return chunks


def expand_context(
    documents: list[Document],
    vector_store: Chroma,
    n: int = 3,
    boundary: str = "sub_bab",
) -> list[Document]:
    """Ekspansi konteks lokal: tambahkan n chunk *berikutnya* dalam urutan baca.

    Masalah yang diselesaikan
    -------------------------
    Retriever (dense) memberi skor pada tiap chunk *secara
    independen* terhadap query. Ketika jawaban berlanjut ke halaman
    berikutnya, chunk lanjutan sering TIDAK memuat kata kunci query
    (mis. halaman berisi rincian "setelah melalui pembicaraan ..." tanpa
    frasa "proses bimbingan"), sehingga tidak ter-retrieve padahal secara
    naratif merupakan kelanjutan jawaban. Akibatnya jawaban RAG terpotong.

    Solusi: karena index tersimpan per halaman dengan ``chunk_index``
    berurutan, untuk setiap chunk yang relevan kita juga ambil n chunk
    berikutnya dalam urutan baca (halaman yang sama lalu halaman berikutnya
    dari dokumen yang sama). Ini deterministik, offline, dan gratis.

    Batas seksi (``boundary``)
    ---------------------------
    Metadata ``bab``/``sub_bab`` (dari ``annotate_sections``) dipakai untuk
    menghentikan ekspansi saat chunk berikutnya sudah berada di bab atau
    sub-bab yang berbeda dari chunk relevan (anchor), sehingga chunk noise
    dari seksi lain tidak ikut diekspansi:

    - ``"none"``: bebas, lanjut ke chunk berikutnya (perilaku lama).
    - ``"bab"``: berhenti di pergantian bab.
    - ``"sub_bab"`` (default): berhenti di pergantian sub-bab.

    Jika anchor tidak punya metadata seksi (mis. index lama), perilaku
    kembali ke ``"none"`` (tidak ada batas tambahan).

    Urutan baca: (source, page, chunk_index) ascending.
    """
    if n <= 0:
        return documents

    def _same_section(anchor_meta: dict, nxt_meta: dict, mode: str) -> bool:
        """True jika chunk berikutnya masih boleh diekspansi dari anchor."""
        if mode == "none":
            return True
        a_bab = anchor_meta.get("bab")
        a_sub = anchor_meta.get("sub_bab")
        n_bab = nxt_meta.get("bab")
        n_sub = nxt_meta.get("sub_bab")
        if a_bab is None and a_sub is None:
            return True  # anchor tanpa metadata seksi -> perilaku lama
        if mode == "bab":
            return a_bab is None or n_bab == a_bab
        # mode == "sub_bab": sub-bab harus sama; bab harus sama bila ada.
        if a_sub is not None:
            if n_sub != a_sub:
                return False
            return a_bab is None or n_bab == a_bab
        return a_bab is None or n_bab == a_bab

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
        seen.add(key)
        expanded.append(doc)

        idx = positions.get(key)
        if idx is None:
            continue

        # Tambahkan n chunk berikutnya dari dokumen yang SAMA dan seksi yang SAMA.
        source = key[0]
        anchor_meta = doc.metadata or {}
        for j in range(idx + 1, min(idx + 1 + n, len(ordered))):
            nxt = ordered[j]
            nxt_key = sort_key(nxt)
            if nxt_key[0] != source:  # jangan lintas dokumen
                break
            if not _same_section(anchor_meta, nxt.metadata or {}, boundary):
                break  # sudah keluar dari bab/sub-bab yang sama
            if nxt_key in seen:
                continue
            seen.add(nxt_key)
            expanded.append(nxt)

    return expanded


def format_documents(documents: list[Document]) -> str:
    parts = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[Sumber {index}: {source} - Halaman {page}]\n{doc.page_content}"
        )
    return "\n\n".join(parts)


def build_answer_chain(llm: ChatGoogleGenerativeAI) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Anda adalah asisten RAG. Jawab hanya berdasarkan konteks. "
                "Jika konteks tidak cukup, katakan bahwa informasi tidak ditemukan. "
                "Jelaskan secara detail dan komprehensif berdasarkan konteks yang diberikan. Pastikan jawaban Anda selesai dan tidak terpotong. "
                "Sebutkan sumber dan halaman yang Anda gunakan, misalnya "
                "(Sumber 1: Buku Pedoman.pdf, Halaman 35) di akhir klaim."
                "Gunakan Bahasa Indonesia yang jelas.",
            ),
            ("human", "Pertanyaan:\n{input}\n\nKonteks:\n{context}"),
        ]
    )
    return create_stuff_documents_chain(llm, prompt)


def grade_document_relevance(
    llm: ChatGoogleGenerativeAI, question: str, documents: list[Document]
) -> Grade:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Nilai apakah konteks memiliki informasi yang relevan untuk menjawab pertanyaan. "
                "Jawab dengan struktur yang diminta.",
            ),
            (
                "human",
                "Pertanyaan:\n{question}\n\nKonteks:\n{context}",
            ),
        ]
    )
    grader = prompt | llm.with_structured_output(Grade)
    return grader.invoke({"question": question, "context": format_documents(documents)})


def grade_answer_grounding(
    llm: ChatGoogleGenerativeAI,
    question: str,
    documents: list[Document],
    answer: str,
) -> Grade:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Nilai apakah jawaban didukung oleh konteks dan menjawab pertanyaan. "
                "Jawab 'no' jika ada klaim penting yang tidak ada di konteks.",
            ),
            (
                "human",
                "Pertanyaan:\n{question}\n\nKonteks:\n{context}\n\nJawaban:\n{answer}",
            ),
        ]
    )
    grader = prompt | llm.with_structured_output(Grade)
    return grader.invoke(
        {
            "question": question,
            "context": format_documents(documents),
            "answer": answer,
        }
    )


def rewrite_question(llm: ChatGoogleGenerativeAI, question: str, reason: str) -> str:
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
    return chain.invoke({"question": question, "reason": reason}).strip()


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    attempts: int
    corrections: int
    total_document: int
    used_documents: list[Document] = field(default_factory=list)


def answer_with_self_correction(question: str, settings: RagSettings) -> AnswerResult:
    vector_store = load_vector_store(settings)
    llm = build_llm(settings)
    answer_chain = build_answer_chain(llm)

    current_question = question
    last_answer = ""
    last_documents: list[Document] = []
    corrections = 0
    current_k = settings.retrieval_k

    for attempt in range(settings.max_corrections + 1):
        # retrieval_k bertambah setiap kali terjadi koreksi,
        # sehingga koreksi berikutnya memeriksa lebih banyak dokumen.
        retriever = build_retriever(
            vector_store,
            replace(
                settings,
                retrieval_k=current_k,
                search_fetch_k=max(settings.search_fetch_k, current_k + 10),
            ),
        )
        retrieved_documents = retriever.invoke(current_question)
        # Ekspansi konteks lokal: tambahkan chunk lanjutan (urutan baca) agar
        # jawaban yang berlanjut lintas halaman tidak terpotong, dengan batas
        # bab/sub-bab agar chunk noise dari seksi lain tidak ikut masuk.
        retrieved_documents = expand_context(
            retrieved_documents,
            vector_store,
            settings.context_expansion,
            settings.context_expansion_boundary,
        )
        relevance = grade_document_relevance(llm, current_question, retrieved_documents)

        if relevance.decision == "no" and attempt < settings.max_corrections:
            current_question = rewrite_question(llm, current_question, relevance.reason)
            corrections += 1
            current_k += settings.retrieval_k_increment
            continue

        last_answer = answer_chain.invoke(
            {"input": current_question, "context": retrieved_documents}
        )
        last_documents = retrieved_documents
        grounding = grade_answer_grounding(
            llm=llm,
            question=current_question,
            documents=retrieved_documents,
            answer=last_answer,
        )

        if grounding.decision == "yes":
            return AnswerResult(
                answer=last_answer,
                attempts=attempt + 1,
                corrections=corrections,
                total_document=len(last_documents),
                used_documents=last_documents,
            )

        if attempt < settings.max_corrections:
            current_question = rewrite_question(llm, current_question, grounding.reason)
            corrections += 1
            current_k += settings.retrieval_k_increment

    return AnswerResult(
        answer=last_answer,
        attempts=settings.max_corrections + 1,
        corrections=corrections,
        total_document=len(last_documents),
        used_documents=last_documents,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG self-correction dengan LangChain dan Chroma."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Folder dokumen sumber untuk dibuat vector.",
    )
    parser.add_argument(
        "--vector-dir",
        type=Path,
        default=DEFAULT_VECTOR_DIR,
        help="Folder output vector store. Isi folder ini selalu diganti saat index.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite"),
        help="Model chat Google Gemini.",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=5,
        help="Jumlah chunk yang di-retrieve (default: 5).",
    )
    parser.add_argument(
        "--retrieval-k-increment",
        type=int,
        default=5,
        help=(
            "Penambahan retrieval_k setiap kali terjadi koreksi "
            "(default: 5)."
        ),
    )
    parser.add_argument(
        "--search-type",
        choices=["similarity", "mmr"],
        default="mmr",
        help=(
            "Tipe pencarian: 'similarity' (top-k mirip saja) atau 'mmr' "
            "(beragam, mengurangi chunk redundan/noise). Default: mmr."
        ),
    )
    parser.add_argument(
        "--context-expansion",
        type=int,
        default=3,
        help=(
            "Jumlah chunk lanjutan (urutan baca) yang ditambahkan setelah "
            "tiap chunk relevan, agar jawaban yang berlanjut lintas halaman "
            "tidak terpotong. 0 = nonaktif. Default: 3."
        ),
    )
    parser.add_argument(
        "--context-expansion-boundary",
        choices=["none", "bab", "sub_bab"],
        default="sub_bab",
        help=(
            "Batas seksi untuk ekspansi konteks: 'none' (bebas, perilaku "
            "lama), 'bab' (berhenti di pergantian bab), 'sub_bab' (berhenti "
            "di pergantian sub-bab, memakai metadata bab/sub_bab hasil index). "
            "Default: sub_bab."
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("index", help="Buat ulang vector store dari folder sumber.")

    ask_parser = subparsers.add_parser("ask", help="Tanya dokumen dari vector store.")
    ask_parser.add_argument("question", help="Pertanyaan untuk RAG.")

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    # Index & ask membutuhkan GOOGLE_API_KEY (embedding Gemini).
    require_api_key()

    settings = RagSettings(
        source_dir=args.source_dir,
        vector_dir=args.vector_dir,
        model_name=args.model,
        retrieval_k=args.retrieval_k,
        retrieval_k_increment=args.retrieval_k_increment,
        search_type=args.search_type,
        context_expansion=args.context_expansion,
        context_expansion_boundary=args.context_expansion_boundary,
    )

    if args.command == "index":
        _, count = recreate_vector_store(settings)
        print(
            f"Vector store dibuat ulang di '{settings.vector_dir}' "
            f"dengan {count} chunk (indeks per halaman)."
        )
        return

    if args.command == "ask":
        result = answer_with_self_correction(args.question, settings)
        print(result.answer)


if __name__ == "__main__":
    main()
