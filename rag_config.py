"""Konstanta global, `RagSettings`, dan factory model Gemini.

Lapisan paling dasar pipeline. Hanya bergantung pada `indexing`, sehingga
modul lain (ocr_extraction, document_loader, index_builder, pipeline, cli)
bisa mengimpornya tanpa risiko impor melingkar.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from indexing import DEFAULT_OCR_CACHE_DIR, DEFAULT_STATE_FILE, model_slug
from llm_retry import RetryPolicy


DEFAULT_SOURCE_DIR = Path("data/source")
# Folder INDUK vector store. Store yang benar-benar dipakai ada di subfolder
# per model embedding, mis. ``storage/chroma/gemini-embedding-2``. Alasannya:
# vektor dari model berbeda (dimensi dan ruang vektornya berbeda) tidak bisa
# dibandingkan, jadi menaruhnya dalam satu collection menghasilkan pencarian
# yang tampak berjalan tetapi salah.
DEFAULT_VECTOR_DIR = Path("storage/chroma")
DEFAULT_COLLECTION_NAME = "project_rag"
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-2"
SUPPORTED_SUFFIXES = (".pdf", ".txt", ".md")
# Perkiraan waktu OCR per halaman di CPU (terukur ~31 detik, dpi 200-300).
# Hanya dipakai untuk menampilkan estimasi durasi ke pengguna.
OCR_SECONDS_PER_PAGE = 31.0
# Luas halaman A4 dalam poin, dipakai sebagai referensi menghitung estimasi
# durasi OCR potongan gambar (yang luasnya cuma sebagian halaman).
PAGE_AREA_REF = 595.0 * 842.0
# Halaman yang gambarnya hampir menutupi seluruh halaman DAN lapisan teksnya
# sudah panjang hampir pasti PDF "searchable": hasil scan yang sudah pernah
# di-OCR. Meng-OCR halaman seperti itu hanya menggandakan isinya.
IMAGE_PAGE_SKIP_RATIO = 0.9
TEXT_LAYER_TRUST_CHARS = 200


@dataclass(frozen=True)
class RagSettings:
    source_dir: Path = DEFAULT_SOURCE_DIR
    vector_dir: Path = DEFAULT_VECTOR_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    # Model embedding dipakai sebagai bagian dari identitas indeks: ia yang
    # menentukan folder vector store dan file checkpoint yang dipakai.
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_k: int = 5
    retrieval_k_increment: int = 5
    max_corrections: int = 3 
    # Jumlah chunk tetangga (sebelum & sesudah) yang ikut diekspansi tiap
    # chunk relevan. Bisa diubah lewat CLI --context-expansion-window.
    context_expansion_window: int = 1
    model_name: str = "gemini-3.1-flash-lite"
    # Sampling untuk GENERASI JAWABAN.
    temperature: float = 0.7
    # Nucleus sampling (`top_p`) dan `top_k`. `None` berarti parameter TIDAK
    # dikirim ke API, sehingga default server Gemini yang berlaku (top_p 0.95).
    # Selalu setel top_p SEBELUM menaikkan temperature: temperature memotong
    # bentuk distribusi, top_p memotong ekornya, dan efek keduanya bertumpuk.
    top_p: float | None = None
    top_k: int | None = None
    # Sampling untuk TUGAS PENILAIAN (ekstraksi kalimat krusial, vonis
    # faithfulness). Sengaja dipisah dan dibiarkan 0.0 walau `temperature`
    # dinaikkan: hakim yang ikut acak membuat gate self-correction memutuskan
    # hal berbeda untuk konteks yang sama, sehingga jumlah koreksi (dan
    # panggilan LLM) membengkak tanpa jawaban yang lebih baik.
    metric_temperature: float = 0.0
    # Ambang gate self-correction. Nilainya BUKAN skor dari LLM, melainkan
    # dibandingkan dengan metrik RAGAS yang dihitung eksplisit di ragas_metrics:
    # - Context Relevance: CR = |S_ext| / |S| minimal sekian DAN jumlah kalimat
    #   krusial minimal sekian (dua syarat, lihat `context_relevance_gate`).
    #   `context_relevance_min_sentences` adalah lantai absolut agar konteks
    #   yang hanya punya 1-2 kalimat tidak lolos dengan rasio besar; ia TIDAK
    #   bisa dipakai sendirian karena 3/123 kalimat (=CR 0.024) akan lolos.
    #   `context_relevance_min_ratio` 0 mematikan syarat rasio.
    # - Faithfulness: minimal sekian fraksi pernyataan jawaban yang didukung
    #   oleh konteks (|V| / |S|).
    context_relevance_min_sentences: int = 1
    context_relevance_min_ratio: float = 0.0
    faithfulness_threshold: float = 0.8
    # Parameter indeks skala besar. OCR adalah tahap paling mahal, jadi
    # hasilnya di-cache; sisanya diatur agar proses panjang aman dihentikan
    # dan dilanjutkan kapan saja.
    ocr_dpi: int = 200
    # Rasio luas halaman minimal sebuah gambar agar isinya ikut dibaca OCR.
    # Ini menangani halaman yang PUNYA lapisan teks tetapi tabel/grafiknya
    # berupa gambar. Nilai 0 mematikan fitur ini (hanya OCR halaman kosong).
    ocr_image_min_area: float = 0.15
    index_batch_size: int = 40
    request_delay_seconds: float = 5.0
    # `max_retries` HANYA dipakai saat mengirim batch embedding ke vector store
    # (lihat `indexing.embed_chunks_with_checkpoint`). Retry panggilan chat
    # diatur terpisah oleh `llm_*` di bawah supaya kedua jalur bisa disetel
    # sendiri-sendiri.
    max_retries: int = 4
    # Retry internal SDK Google (`HttpRetryOptions.attempts`). Catatan penting:
    # nilai 1 berarti TANPA retry dan nilai 0 dibaca SDK sebagai "pakai default",
    # jadi selalu pakai >= 2. Dengan 6, jeda SDK = 1+2+4+8+16 = 31 detik.
    llm_max_retries: int = 6
    # Batas waktu satu request chat. Tanpa ini (None) request yang macet bisa
    # menahan `_rag_lock` di API tanpa batas waktu.
    llm_timeout_seconds: float = 120.0
    # Lapisan retry level aplikasi (lihat `llm_retry.invoke_with_retry`):
    # total percobaan dan jeda 20 -> 40 detik, sehingga total anggaran tunggu
    # satu panggilan LLM ~= 31 detik (SDK) + 60 detik (aplikasi) = 91 detik,
    # cukup untuk menutup spike kapasitas 1-5 menit pada sebagian besar kasus.
    llm_retry_attempts: int = 3
    llm_retry_base_delay: float = 20.0
    llm_retry_max_delay: float = 60.0
    ocr_cache_dir: Path = DEFAULT_OCR_CACHE_DIR
    state_file: Path = DEFAULT_STATE_FILE


@dataclass
class IndexReport:
    """Ringkasan hasil satu kali menjalankan proses indeks."""

    files_total: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    pages: int = 0
    chunks: int = 0
    stopped_reason: str | None = None


def build_llm(settings: RagSettings) -> ChatGoogleGenerativeAI:
    """Bangun chat model Gemini dengan dua lapis retry.

    Lapis 1 (di dalam SDK): ``max_retries`` -> ``HttpRetryOptions.attempts``.
    SDK yang mengulang 503/429/5xx dengan backoff 1,2,4,8,16 detik.

    Lapis 2 (aplikasi): :func:`llm_retry.invoke_with_retry` dengan jeda lebih
    panjang, dipakai semua titik panggilan LLM di ``pipeline`` dan
    ``ragas_metrics``.
    """
    return ChatGoogleGenerativeAI(
        model=settings.model_name,
        temperature=settings.temperature,
        top_p=settings.top_p,
        top_k=settings.top_k,
        max_retries=settings.llm_max_retries,
        timeout=settings.llm_timeout_seconds,
    )


def llm_retry_policy(settings: RagSettings) -> RetryPolicy:
    """Kebijakan retry level aplikasi untuk panggilan LLM."""
    return RetryPolicy(
        attempts=settings.llm_retry_attempts,
        base_delay=settings.llm_retry_base_delay,
        max_delay=settings.llm_retry_max_delay,
    )


def build_embeddings(settings: RagSettings) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)


def resolve_vector_dir(settings: RagSettings) -> Path:
    """Folder vector store EFEKTIF untuk model embedding yang dipakai.

    ``settings.vector_dir`` adalah folder INDUK. Setiap model embedding
    mendapat subfolder sendiri, sehingga beberapa model bisa diindeks
    berdampingan tanpa saling menimpa.
    """
    return settings.vector_dir / model_slug(settings.embedding_model)


def resolve_state_file(settings: RagSettings) -> Path:
    """File checkpoint untuk model embedding yang dipakai.

    Checkpoint dipisah per model supaya file yang sudah selesai diindeks oleh
    model A tidak pernah dianggap selesai oleh model B (yang akan membuat
    indeks model B kosong padahal prosesnya dilaporkan berhasil).
    """
    base = settings.state_file
    return base.with_name(
        f"{base.stem}__{model_slug(settings.embedding_model)}{base.suffix}"
    )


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
