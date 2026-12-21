"""Pembangunan dan pemuatan index Chroma (fingerprint, checkpoint, batching).

Semua penulisan ke vector store lewat modul ini. `Chroma`, `build_embeddings`,
dan `build_fingerprint` sengaja diimpor sebagai nama modul agar bisa diganti
saat pengujian (uji_checkpoint_indeks.py mem-patch atribut modul ini).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable, Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document

from document_loader import iter_source_files, split_documents_per_page
from indexing import (
    EmbeddingStopped,
    IndexState,
    OcrCache,
    build_fingerprint,
    chunk_id,
    compute_file_hash,
    delete_source_chunks,
    embed_chunks_with_checkpoint,
    format_duration,
    relative_key,
)
from ocr_extraction import load_file_by_page
from rag_config import (
    IndexReport,
    RagSettings,
    build_embeddings,
    resolve_state_file,
    resolve_vector_dir,
    validate_vector_output_dir,
)


def count_chunks(vector_store: Chroma) -> int:
    """Jumlah chunk yang benar-benar tersimpan di collection."""
    try:
        return int(vector_store._collection.count())  # noqa: SLF001 - inti Chroma
    except Exception:  # noqa: BLE001 - fallback hitung lewat API publik
        return len(vector_store.get(include=[])["ids"])


def build_chunk_ids(fingerprint: str, chunks: Iterable[Document]) -> list[str]:
    """ID deterministik tiap chunk -> penulisan ulang bersifat idempoten."""
    return [
        chunk_id(
            fingerprint,
            int(chunk.metadata.get("page", 1)),
            int(chunk.metadata.get("chunk_index", 1)),
        )
        for chunk in chunks
    ]


def index_one_file(
    settings: RagSettings,
    vector_store: Chroma,
    state: IndexState,
    ocr_cache: OcrCache,
    file_path: Path,
    *,
    label: str,
    log: Callable[[str], None] = print,
) -> tuple[Literal["skipped", "indexed", "empty"], int, int]:
    """Siapkan lalu indeks satu file. Mengembalikan (aksi, chunk, halaman).

    Aksi:

    - ``"skipped"``: fingerprint masih sama dan sudah selesai -> tidak diulang.
    - ``"indexed"``: baru selesai diindeks pada pemanggilan ini.
    - ``"empty"``: tidak ada teks yang bisa diindeks.
    """
    content_hash = compute_file_hash(file_path)
    key = relative_key(file_path, settings.source_dir)
    fingerprint = build_fingerprint(
        content_hash,
        settings.chunk_size,
        settings.chunk_overlap,
        settings.ocr_dpi,
        key,
        embedding_model=settings.embedding_model,
    )

    if state.is_done(key, fingerprint):
        record = state.get(key)
        log(f"{label}: sudah selesai sebelumnya, dilewati.")
        return "skipped", record.chunks if record else 0, record.pages if record else 0

    previous = state.get(key)
    if previous is not None and previous.fingerprint != fingerprint and previous.source:
        # Isi file atau parameter chunking berubah -> buang chunk lama dulu,
        # supaya versi lama tidak tertinggal jadi duplikat di hasil retrieval.
        delete_source_chunks(vector_store, previous.source, log=log)
        state.forget(key)

    documents = load_file_by_page(
        file_path,
        ocr_dpi=settings.ocr_dpi,
        ocr_image_min_area=settings.ocr_image_min_area,
        ocr_cache=ocr_cache,
        content_hash=content_hash,
        log=log,
    )
    chunks = split_documents_per_page(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        log(f"{label}: tidak ada teks yang bisa diindeks, dilewati.")
        return "empty", 0, 0

    ids = build_chunk_ids(fingerprint, chunks)
    offset = state.resume_offset(key, fingerprint)
    if offset >= len(chunks):
        offset = 0  # jumlah chunk menyusut dibanding run sebelumnya

    state.start(
        key,
        content_hash=content_hash,
        fingerprint=fingerprint,
        source=str(file_path),
        pages=len(documents),
        chunks=len(chunks),
        embedded=offset,
    )
    log(f"{label}: {len(chunks)} chunk dari {len(documents)} halaman.")

    embed_chunks_with_checkpoint(
        vector_store,
        chunks,
        ids,
        batch_size=settings.index_batch_size,
        request_delay=settings.request_delay_seconds,
        max_retries=settings.max_retries,
        start_at=offset,
        on_checkpoint=lambda done, key=key: state.advance(key, done),
        log=log,
    )

    return "indexed", len(chunks), len(documents)


def index_source_dir(
    settings: RagSettings,
    *,
    rebuild: bool = False,
    log: Callable[[str], None] = print,
) -> IndexReport:
    """Indeks seluruh folder sumber, dengan checkpoint yang bisa dilanjutkan.

    Menjalankan ulang perintah yang sama akan:

    - melewati file yang sudah selesai (fingerprint-nya masih sama),
    - melanjutkan file yang baru sebagian dari chunk terakhir yang tersimpan,
    - mengindeks hanya file yang baru atau yang isinya berubah.

    Karena satu batch = satu request HTTP, ``request_delay_seconds`` adalah
    jeda antar request (bukan antar chunk). Kalau kuota API habis, proses
    berhenti dengan rapi dan sisanya dilanjutkan di run berikutnya.

    Catatan: file yang **dihapus atau diganti nama** tidak ikut terbersihkan
    otomatis. Pakai ``rebuild=True`` kalau ada file yang dipindahkan/dihapus,
    supaya chunk lama tidak tertinggal di vector store.
    """
    validate_vector_output_dir(settings.source_dir, resolve_vector_dir(settings))

    state_path = resolve_state_file(settings)
    state = IndexState(state_path)
    vector_dir = resolve_vector_dir(settings)
    if rebuild:
        if vector_dir.exists():
            log(f"Membangun ulang dari nol: menghapus '{vector_dir}'...")
            shutil.rmtree(vector_dir)
        if state.files:
            log(f"Mengosongkan checkpoint ({len(state.files)} catatan file).")
            state.files.clear()
        state.save()

    files = iter_source_files(settings.source_dir)
    log(
        f"Model embedding: {settings.embedding_model} "
        f"-> vector store '{vector_dir}'"
    )
    log(
        f"Ditemukan {len(files)} file sumber di '{settings.source_dir}' "
        f"(ocr dpi={settings.ocr_dpi}, maks {settings.index_batch_size} chunk/request, "
        f"jeda {format_duration(settings.request_delay_seconds)} antar request)."
    )

    ocr_cache = OcrCache(settings.ocr_cache_dir)
    vector_store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=build_embeddings(settings),
        persist_directory=str(vector_dir),
    )

    existing = count_chunks(vector_store)
    if not rebuild and existing and not state.files:
        log(
            f"[!] Vector store sudah berisi {existing} chunk, tetapi belum ada "
            "catatan checkpoint untuk file-file itu."
        )
        log(
            "    Chunk lama tidak bisa dilacak, sehingga berpotensi jadi duplikat. "
            "Jalankan sekali dengan '--rebuild' untuk membangun ulang dari nol."
        )
    elif not rebuild and existing:
        log(f"Vector store saat ini berisi {existing} chunk.")

    report = IndexReport(files_total=len(files))
    try:
        for position, file_path in enumerate(files, start=1):
            label = f"[{position}/{len(files)}] {file_path.name}"
            try:
                action, chunk_count, page_count = index_one_file(
                    settings,
                    vector_store,
                    state,
                    ocr_cache,
                    file_path,
                    label=label,
                    log=log,
                )
            except (KeyboardInterrupt, EmbeddingStopped):
                raise
            except Exception as exc:  # noqa: BLE001 - satu file rusak tidak
                # boleh menggagalkan seluruh run yang sudah berjalan berjam-jam.
                message = str(exc).replace("\n", " ")[:180]
                log(f"{label}: GAGAL ({type(exc).__name__}): {message}")
                log("      file ini dilewati, akan dicoba lagi pada run berikutnya.")
                state.mark_error(relative_key(file_path, settings.source_dir), message)
                report.files_failed += 1
                continue

            if action == "indexed":
                report.files_indexed += 1
            elif action == "skipped":
                report.files_skipped += 1
            report.chunks += chunk_count
            report.pages += page_count
    except KeyboardInterrupt:
        report.stopped_reason = "dihentikan manual (Ctrl+C)"
        log("")
        log(
            "[berhenti] Dihentikan manual. Progres sudah tersimpan; jalankan "
            "perintah yang sama untuk melanjutkan."
        )
    except EmbeddingStopped as exc:
        report.stopped_reason = str(exc)
        log("")
        log(f"[berhenti] {exc}")
    finally:
        if ocr_cache.hits or ocr_cache.misses:
            log(
                f"Cache OCR: {ocr_cache.hits} file diambil dari cache, "
                f"{ocr_cache.misses} file di-OCR."
            )
        log(
            f"Checkpoint '{state_path}': "
            f"{state.completed_files()}/{len(state.files)} file selesai."
        )
    return report


def recreate_vector_store(settings: RagSettings) -> tuple[Chroma, int]:
    """Membangun ULANG vector store Chroma dari nol (indeks per halaman).

    Indeks lama dan checkpoint dihapus lebih dulu. Untuk menambah/melanjutkan
    tanpa menghapus, pakai :func:`index_source_dir`.
    """
    report = index_source_dir(settings, rebuild=True, log=print)
    if report.stopped_reason:
        raise EmbeddingStopped(report.stopped_reason)
    vector_store = load_vector_store(settings)
    return vector_store, count_chunks(vector_store)


def index_uploaded_file(
    settings: RagSettings, file_path: Path
) -> tuple[Chroma, int, int]:
    """Mengindeks satu file hasil unggahan ke vector store yang sudah ada.

    Mengembalikan (store, jumlah_chunk, jumlah_halaman).

    - Kalau isi file sama dengan yang sudah terindeks, proses dilewati
      (tidak membuang kuota API).
    - Kalau isi file berubah, chunk lama dibuang lebih dulu agar tidak
      tersisa duplikat.
    - Penulisan memakai ID deterministik, jadi aman diulang.
    """
    vector_store = load_vector_store(settings)

    state = IndexState(resolve_state_file(settings))
    content_hash = compute_file_hash(file_path)
    key = relative_key(file_path, settings.source_dir)
    fingerprint = build_fingerprint(
        content_hash,
        settings.chunk_size,
        settings.chunk_overlap,
        settings.ocr_dpi,
        key,
        embedding_model=settings.embedding_model,
    )

    if state.is_done(key, fingerprint):
        record = state.get(key)
        print(f"'{file_path.name}' sudah terindeks dan isinya tidak berubah; dilewati.")
        return (
            vector_store,
            record.chunks if record else 0,
            record.pages if record else 0,
        )

    documents = load_file_by_page(
        file_path,
        ocr_dpi=settings.ocr_dpi,
        ocr_image_min_area=settings.ocr_image_min_area,
        ocr_cache=OcrCache(settings.ocr_cache_dir),
        content_hash=content_hash,
    )
    chunks = split_documents_per_page(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    previous = state.get(key)
    if previous is not None and previous.fingerprint != fingerprint and previous.source:
        delete_source_chunks(vector_store, previous.source)

    ids = build_chunk_ids(fingerprint, chunks)
    offset = state.resume_offset(key, fingerprint)
    if offset >= len(chunks):
        offset = 0

    state.start(
        key,
        content_hash=content_hash,
        fingerprint=fingerprint,
        source=str(file_path),
        pages=len(documents),
        chunks=len(chunks),
        embedded=offset,
    )

    embed_chunks_with_checkpoint(
        vector_store,
        chunks,
        ids,
        batch_size=settings.index_batch_size,
        request_delay=settings.request_delay_seconds,
        max_retries=settings.max_retries,
        start_at=offset,
        on_checkpoint=lambda done, key=key: state.advance(key, done),
    )

    return vector_store, len(chunks), len(documents)


def load_vector_store(settings: RagSettings) -> Chroma:
    """Memuat vector store Chroma untuk model embedding yang dipakai."""
    vector_dir = resolve_vector_dir(settings)
    if not vector_dir.exists():
        raise FileNotFoundError(
            f"Vector store belum ada: {vector_dir} "
            f"(model embedding: {settings.embedding_model}). "
            "Jalankan command 'index' dulu."
        )

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=build_embeddings(settings),
        persist_directory=str(vector_dir),
    )
