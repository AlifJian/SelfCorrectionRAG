"""Pemuatan dokumen per halaman dan pemecahannya menjadi chunk.

Menjembatani berkas mentah (`ocr_extraction`) dengan kebutuhan indexer:
satu `Document` per halaman, lalu dipecah menjadi chunk dengan metadata
`page` dan `chunk_index` yang konsisten.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_config import SUPPORTED_SUFFIXES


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


def iter_source_files(source_dir: Path) -> list[Path]:
    """Daftar file sumber yang didukung, diurutkan agar urutannya deterministik."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Folder sumber tidak ditemukan: {source_dir}")

    files = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        raise ValueError(
            f"Tidak ada dokumen .txt, .md, atau .pdf di folder sumber: {source_dir}"
        )
    return files
