"""Titik masuk dan fasad publik pipeline RAG self-correction.

Implementasi sebenarnya dipecah per tanggung jawab:

============================  ==================================================
Modul                         Isi
============================  ==================================================
``rag_config.py``             konstanta global, ``RagSettings``, ``IndexReport``,
                              factory LLM/embedding, resolusi path & API key
``ocr_extraction.py``         OCR adaptif + ekstraksi teks PDF per halaman
``document_loader.py``        muat dokumen per halaman + pemecahan chunk
``index_builder.py``          bangun/muat index Chroma, fingerprint, checkpoint
``pipeline.py``               retrieval, gate metrik, loop self-correction
``cli.py``                    definisi flag argparse + dispatcher subcommand
============================  ==================================================

Modul ini me-re-export seluruh nama publik lama supaya
``from rag_self_correction import X`` di ``api.py`` dan skrip evaluasi tetap
valid, sekaligus menjaga ``python rag_self_correction.py ...`` tetap jalan.
"""
from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document

from cli import (
    add_common_flags,
    add_index_flags,
    add_retrieval_flags,
    add_verbose_flag,
    main,
    parse_args,
)
from document_loader import (
    iter_source_files,
    load_documents_by_page,
    split_documents_per_page,
)
from index_builder import (
    build_chunk_ids,
    count_chunks,
    index_one_file,
    index_source_dir,
    index_uploaded_file,
    load_vector_store,
    recreate_vector_store,
)
from indexing import build_fingerprint
from ocr_extraction import (
    ImageRegion,
    OcrTask,
    detect_image_regions,
    estimate_ocr_seconds,
    load_file_by_page,
    merge_page_text,
    ocr_page_images,
    ocr_pdf,
)
from rag_baseline import answer_baseline
from pipeline import (
    AnswerResult,
    AttemptEvidence,
    answer_with_self_correction,
    build_answer_chain,
    build_retriever,
    context_relevance_gate,
    document_sentences,
    evaluate_context_relevance,
    evaluate_faithfulness,
    expand_context,
    faithfulness_gate,
    format_documents,
    rewrite_question,
    sanitize_citations,
    source_label,
)
from rag_config import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SOURCE_DIR,
    DEFAULT_VECTOR_DIR,
    IMAGE_PAGE_SKIP_RATIO,
    OCR_SECONDS_PER_PAGE,
    PAGE_AREA_REF,
    SUPPORTED_SUFFIXES,
    TEXT_LAYER_TRUST_CHARS,
    IndexReport,
    RagSettings,
    build_embeddings,
    build_llm,
    llm_retry_policy,
    require_api_key,
    resolve_state_file,
    resolve_vector_dir,
    validate_vector_output_dir,
)

__all__ = [
    # rag_config
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_SOURCE_DIR",
    "DEFAULT_VECTOR_DIR",
    "IMAGE_PAGE_SKIP_RATIO",
    "OCR_SECONDS_PER_PAGE",
    "PAGE_AREA_REF",
    "RagSettings",
    "IndexReport",
    "SUPPORTED_SUFFIXES",
    "TEXT_LAYER_TRUST_CHARS",
    "build_embeddings",
    "build_llm",
    "llm_retry_policy",
    "require_api_key",
    "resolve_state_file",
    "resolve_vector_dir",
    "validate_vector_output_dir",
    # ocr_extraction
    "ImageRegion",
    "OcrTask",
    "detect_image_regions",
    "estimate_ocr_seconds",
    "load_file_by_page",
    "merge_page_text",
    "ocr_page_images",
    "ocr_pdf",
    # document_loader
    "iter_source_files",
    "load_documents_by_page",
    "split_documents_per_page",
    # index_builder
    "build_chunk_ids",
    "count_chunks",
    "index_one_file",
    "index_source_dir",
    "index_uploaded_file",
    "load_vector_store",
    "recreate_vector_store",
    # pipeline
    "AnswerResult",
    "AttemptEvidence",
    "answer_baseline",
    "answer_with_self_correction",
    "build_answer_chain",
    "build_retriever",
    "context_relevance_gate",
    "document_sentences",
    "evaluate_context_relevance",
    "evaluate_faithfulness",
    "expand_context",
    "faithfulness_gate",
    "format_documents",
    "rewrite_question",
    "sanitize_citations",
    "source_label",
    # cli
    "add_common_flags",
    "add_index_flags",
    "add_retrieval_flags",
    "add_verbose_flag",
    "main",
    "parse_args",
    # kompatibilitas: dipakai uji_checkpoint_indeks.py sebagai rsc.<nama>
    "Chroma",
    "Document",
    "build_fingerprint",
]


if __name__ == "__main__":
    main()
