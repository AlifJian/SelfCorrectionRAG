"""RAG baseline: retrieval top-k lalu jawab langsung.

Jalankan: python rag_baseline.py "Apa yang dimaksud dengan Statuta UNSRI?" --retrieval-k 5
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from index_builder import load_vector_store
from llm_retry import invoke_with_retry
from pipeline import AnswerResult, build_answer_chain, build_retriever
from rag_config import RagSettings, build_llm, llm_retry_policy, require_api_key

ProgressFn = Callable[[str], None] | None


def answer_baseline(
    question: str,
    settings: RagSettings,
    progress: ProgressFn = None,
) -> AnswerResult:
    """RAG biasa: top-k retrieval langsung ke generasi, tanpa gate/koreksi.

    Menggunakan prompt dan model generasi yang sama dengan self-correction.
    Semua chunk hasil retrieval diteruskan apa adanya, tanpa ekspansi,
    penulisan ulang pertanyaan, penilaian konteks, atau penyuntingan jawaban.
    Retry hanya menangani gangguan layanan, bukan kualitas jawaban.
    """
    vector_store = load_vector_store(settings)
    policy = llm_retry_policy(settings)
    documents = invoke_with_retry(
        build_retriever(vector_store, settings),
        question,
        policy=policy,
        label="retrieval baseline",
        log=progress,
    )
    if progress is not None:
        progress(f"    baseline : {len(documents)} chunk -> jawab langsung")
    answer = invoke_with_retry(
        build_answer_chain(build_llm(settings)),
        {"input": question, "context": documents},
        policy=policy,
        label="jawaban baseline",
        log=progress,
    )
    return AnswerResult(
        answer=answer,
        attempts=1,
        corrections=0,
        total_document=len(documents),
        used_documents=documents,
        stop_reason="baseline: retrieval lalu jawab langsung",
    )


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    defaults = RagSettings()
    parser = argparse.ArgumentParser(description="RAG baseline: retrieval lalu jawab langsung.")
    parser.add_argument("question", help="Pertanyaan untuk RAG.")
    parser.add_argument("--retrieval-k", type=int, default=defaults.retrieval_k)
    parser.add_argument("--model", default=defaults.model_name)
    parser.add_argument("--embedding-model", default=defaults.embedding_model)
    parser.add_argument("--vector-dir", type=Path, default=defaults.vector_dir)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.retrieval_k < 1:
        parser.error("--retrieval-k harus minimal 1")
    require_api_key()
    settings = replace(
        defaults,
        retrieval_k=args.retrieval_k,
        model_name=args.model,
        embedding_model=args.embedding_model,
        vector_dir=args.vector_dir,
        temperature=args.temperature,
    )
    result = answer_baseline(args.question, settings, progress=print if args.verbose else None)
    print(result.answer)
    print(f"\n[baseline] chunk={result.total_document} | percobaan=1 koreksi=0")


if __name__ == "__main__":
    main()
