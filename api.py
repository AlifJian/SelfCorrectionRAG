"""API FastAPI untuk RAG self-correction dengan metode indexing per halaman.

Menjalankan server (development):
    uvicorn api:app --reload

Dokumentasi interaktif otomatis:
    http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal

from rag_self_correction import (
    RagSettings,
    answer_with_self_correction,
    index_uploaded_file,
    load_documents_by_page,
    load_vector_store,
    recreate_vector_store,
    require_api_key,
)

load_dotenv()
require_api_key()

# Folder proyek backend (Percobaan-RAG). Dipakai agar path relatif seperti
# "data/source" selalu merujuk ke folder ini meskipun uvicorn dijalankan dari
# direktori lain (mis. lewat --app-dir dari folder Chatbot).
PROJECT_DIR = Path(__file__).resolve().parent

settings = RagSettings(
    source_dir=PROJECT_DIR / "data" / "source",
    vector_dir=PROJECT_DIR / "storage" / "chroma",
    model_name=os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite"),
)

# Chroma (SharedSystemClient) tidak aman dipakai dari beberapa thread secara
# paralel. FastAPI menjalankan endpoint di threadpool, sehingga /api/ask dan
# /api/stats yang jalan bersamaan bisa memicu error. Lock ini memastikan akses
# ke vector store terjadi berurutan (satu per satu).
_rag_lock = threading.Lock()

app = FastAPI(
    title="RAG Self-Correction API",
    description=(
        "API untuk bertanya ke dokumen dengan metode indexing per halaman "
        "dan mekanisme self-correction."
    ),
    version="1.0.0",
)

# Izinkan frontend (Vite dev server / build statis) memanggil API ini.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sajikan dokumen sumber (PDF/TXT/MD) sebagai file statis agar frontend bisa
# membuka referensi, mis. /files/Buku%20Pedoman.pdf#page=35 (browser PDF
# viewer akan langsung membuka halaman tersebut).
app.mount(
    "/files",
    StaticFiles(directory=settings.source_dir),
    name="files",
)


class AskRequest(BaseModel):
    question: str = Field(
        ..., min_length=1, max_length=2000, description="Pertanyaan user."
    )
    retrieval_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Jumlah dokumen yang diambil (default dari RagSettings).",
    )
    retrieval_k_increment: int | None = Field(
        default=None,
        ge=0,
        le=20,
        description=(
            "Penambahan retrieval_k setiap kali terjadi koreksi "
            "(default: 5)."
        ),
    )
    max_corrections: int | None = Field(
        default=None,
        ge=0,
        le=5,
        description="Batas jumlah koreksi (default dari RagSettings).",
    )
    search_type: Literal["similarity", "mmr"] | None = Field(
        default=None,
        description=(
            "Tipe pencarian: 'similarity' (top-k mirip) atau 'mmr' "
            "(beragam, mengurangi chunk redundan/noise). Default: mmr."
        ),
    )
    context_expansion: int | None = Field(
        default=None,
        ge=0,
        le=10,
        description=(
            "Jumlah chunk lanjutan (urutan baca) yang ditambahkan setelah "
            "tiap chunk relevan agar jawaban yang berlanjut lintas halaman "
            "tidak terpotong. 0 = nonaktif. Default: 3."
        ),
    )
    context_expansion_boundary: Literal["none", "bab", "sub_bab"] | None = Field(
        default=None,
        description=(
            "Batas seksi untuk ekspansi konteks: 'none' (bebas), 'bab' "
            "(berhenti di pergantian bab), 'sub_bab' (berhenti di pergantian "
            "sub-bab). Default: sub_bab."
        ),
    )


class SourceRef(BaseModel):
    source: str = Field(description="Nama file dokumen sumber.")
    page: int | None = Field(description="Nomor halaman PDF (1-based).")
    chunk_index: int | None = Field(description="Urutan chunk di dalam halaman.")
    snippet: str = Field(description="Potongan teks chunk (300 karakter pertama).")
    bab: str | None = Field(description="Bab asal chunk (mis. 'III'), bila tersedia.")
    sub_bab: str | None = Field(description="Sub-bab asal chunk (mis. '3.6.2'), bila tersedia.")


class AskResponse(BaseModel):
    question: str
    answer: str
    attempts: int
    corrections: int
    total_documents: int
    documents: list[SourceRef] = Field(
        description="Dokumen (chunk) yang digunakan untuk menjawab beserta nomor halamannya."
    )


class IndexResponse(BaseModel):
    status: str
    chunks: int
    pages: int


class UploadResponse(BaseModel):
    filename: str
    chunks: int
    pages: int


class StatsResponse(BaseModel):
    vector_store_exists: bool
    chunks: int
    documents: int


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"message": "RAG Self-Correction API. Buka /docs untuk dokumentasi."}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Menjawab pertanyaan user menggunakan RAG self-correction."""
    effective = RagSettings(
        source_dir=settings.source_dir,
        vector_dir=settings.vector_dir,
        collection_name=settings.collection_name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        retrieval_k=payload.retrieval_k or settings.retrieval_k,
        retrieval_k_increment=(
            payload.retrieval_k_increment
            if payload.retrieval_k_increment is not None
            else settings.retrieval_k_increment
        ),
        max_corrections=payload.max_corrections or settings.max_corrections,
        search_type=payload.search_type or settings.search_type,
        context_expansion=(
            payload.context_expansion
            if payload.context_expansion is not None
            else settings.context_expansion
        ),
        context_expansion_boundary=(
            payload.context_expansion_boundary
            if payload.context_expansion_boundary is not None
            else settings.context_expansion_boundary
        ),
        model_name=settings.model_name,
        temperature=settings.temperature,
    )
    try:
        with _rag_lock:
            result = answer_with_self_correction(payload.question, effective)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Gagal menjawab pertanyaan: {exc}"
        ) from exc

    return AskResponse(
        question=payload.question,
        answer=result.answer,
        attempts=result.attempts,
        corrections=result.corrections,
        total_documents=result.total_document,
        documents=[
            SourceRef(
                source=Path(doc.metadata.get("source", "unknown")).name,
                page=doc.metadata.get("page"),
                chunk_index=doc.metadata.get("chunk_index"),
                snippet=doc.page_content[:300],
                bab=doc.metadata.get("bab"),
                sub_bab=doc.metadata.get("sub_bab"),
            )
            for doc in result.used_documents
        ],
    )


@app.post("/api/index", response_model=IndexResponse)
def rebuild_index() -> IndexResponse:
    """Membangun ulang vector store dari folder data/source (indeks per halaman)."""
    try:
        _, chunk_count = recreate_vector_store(settings)
        pages = len(load_documents_by_page(settings.source_dir))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Gagal membangun index: {exc}"
        ) from exc

    return IndexResponse(status="ok", chunks=chunk_count, pages=pages)


@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Mengunggah dokumen (.txt, .md, .pdf) lalu mengindeksnya per halaman."""
    filename = Path(file.filename or "dokumen.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in (".txt", ".md", ".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Tipe file tidak didukung: '{suffix}'. Gunakan .txt, .md, atau .pdf.",
        )

    settings.source_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.source_dir / filename
    destination.write_bytes(await file.read())

    try:
        _, chunk_count, page_count = index_uploaded_file(settings, destination)
    except Exception as exc:  # noqa: BLE001
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500, detail=f"Gagal mengindeks file: {exc}"
        ) from exc

    return UploadResponse(filename=filename, chunks=chunk_count, pages=page_count)


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    page_count: int | None = Field(
        description="Jumlah halaman PDF (None untuk file teks)."
    )


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    """Daftar dokumen sumber yang tersedia di data/source."""
    if not settings.source_dir.exists():
        return []

    documents: list[DocumentInfo] = []
    for path in sorted(settings.source_dir.iterdir()):
        if path.suffix.lower() not in (".pdf", ".txt", ".md"):
            continue
        page_count = None
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader

                page_count = len(PdfReader(str(path)).pages)
            except Exception:  # noqa: BLE001
                page_count = None
        documents.append(
            DocumentInfo(
                filename=path.name,
                size_bytes=path.stat().st_size,
                page_count=page_count,
            )
        )
    return documents


@app.get("/api/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    """Informasi status penyimpanan (jumlah chunk dan dokumen)."""
    if not settings.vector_dir.exists():
        return StatsResponse(vector_store_exists=False, chunks=0, documents=0)

    with _rag_lock:
        vector_store = load_vector_store(settings)
        collection = vector_store._collection
        chunk_count = collection.count()

        data = collection.get(include=["metadatas"])
        document_names = {
            Path(metadata.get("source", "unknown")).name
            for metadata in data["metadatas"]
            if metadata
        }

    return StatsResponse(
        vector_store_exists=True,
        chunks=chunk_count,
        documents=len(document_names),
    )
