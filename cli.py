"""Antarmuka baris perintah: definisi flag, parsing, dan dispatcher.

Setiap flag didaftarkan pada parser utama DAN pada subcommand-nya (dengan
`suppress_defaults=True`) supaya boleh ditulis sebelum maupun sesudah kata
`index` / `ask`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from index_builder import index_source_dir
from indexing import DEFAULT_STATE_FILE
from pipeline import answer_with_self_correction
from rag_baseline import answer_baseline
from rag_config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SOURCE_DIR,
    DEFAULT_VECTOR_DIR,
    RagSettings,
    require_api_key,
    resolve_vector_dir,
)


def add_retrieval_flags(
    parser: argparse.ArgumentParser, suppress_defaults: bool = False
) -> None:
    """Menambahkan flag retrieval/ekspansi ke sebuah (sub)parser.

    Dipakai dua kali: pada parser utama maupun pada subparser ``ask`` (dengan
    ``suppress_defaults=True``) agar flag boleh ditulis sebelum MAUPUN sesudah
    subcommand, mis. ``ask "..." --retrieval-k 10`` dan
    ``--retrieval-k 10 ask "..."`` sama-sama valid.
    """

    def default(value):
        """Nilai default, atau SUPPRESS agar argumen dari parser utama tidak tertimpa."""
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=default(5),
        help="Jumlah chunk yang di-retrieve (default: 5).",
    )
    parser.add_argument(
        "--retrieval-k-increment",
        type=int,
        default=default(5),
        help=(
            "Penambahan retrieval_k setiap kali terjadi koreksi "
            "(default: 5)."
        ),
    )
    parser.add_argument(
        "--max-corrections",
        type=int,
        default=default(2),
        help="Batas jumlah koreksi (self-correction) (default: 2).",
    )
    parser.add_argument(
        "--context-expansion-window",
        type=int,
        default=default(1),
        help=(
            "Jumlah chunk tetangga (urutan baca) yang diambil sebelum DAN "
            "sesudah tiap chunk relevan, agar jawaban yang berlanjut lintas "
            "halaman tidak terpotong. 0 = nonaktif. Default: 1."
        ),
    )
    parser.add_argument(
        "--context-relevance-min-sentences",
        type=int,
        default=default(1),
        help=(
            "Gate Context Relevance: minimal jumlah kalimat konteks yang "
            "dinilai krusial (|S_ext|) agar konteks diterima (default: 1)."
        ),
    )
    parser.add_argument(
        "--context-relevance-min-ratio",
        type=float,
        default=default(0.0),
        help=(
            "Gate Context Relevance: minimal rasio CR = |S_ext| / |S| agar "
            "konteks diterima. 0 = syarat rasio nonaktif (default: 0.0). "
            "Dipakai bersama --context-relevance-min-sentences."
        ),
    )
    parser.add_argument(
        "--faithfulness-threshold",
        type=float,
        default=default(0.8),
        help=(
            "Gate Faithfulness: ambang minimal F = |V|/|S| agar jawaban "
            "diterima (default: 0.8)."
        ),
    )


def _flag_default(value: object, suppress_defaults: bool) -> object:
    """Nilai default, atau SUPPRESS agar argumen parser utama tidak tertimpa."""
    return argparse.SUPPRESS if suppress_defaults else value


def add_index_flags(
    parser: argparse.ArgumentParser, suppress_defaults: bool = False
) -> None:
    """Flag khusus proses indeks (OCR, batching, checkpoint).

    Didaftarkan pada parser utama DAN pada subcommand ``index`` (dengan
    ``suppress_defaults=True``), sehingga flag boleh ditulis sebelum maupun
    sesudah kata ``index``.
    """
    parser.add_argument(
        "--ocr-dpi",
        type=int,
        default=_flag_default(200, suppress_defaults),
        help=(
            "Resolusi render halaman sebelum di-OCR (default: 200). dpi lebih "
            "tinggi tidak terbukti lebih akurat, tapi memakan waktu sama."
        ),
    )
    parser.add_argument(
        "--ocr-image-min-area",
        type=float,
        default=_flag_default(0.15, suppress_defaults),
        help=(
            "Rasio luas halaman minimal sebuah gambar agar isinya ikut dibaca "
            "OCR (default: 0.15 = 15%%). Berguna untuk halaman yang teksnya ada "
            "tetapi tabel/grafiknya berupa gambar. Isi 0 untuk mematikan."
        ),
    )
    parser.add_argument(
        "--index-batch-size",
        type=int,
        default=_flag_default(40, suppress_defaults),
        help=(
            "Jumlah chunk per request embedding (default: 40, maksimum efektif "
            "~40 karena batas token Google)."
        ),
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=_flag_default(600.0, suppress_defaults),
        help=(
            "Jeda antar request embedding dalam detik (default: 600 = 10 menit). "
            "Delay berlaku per REQUEST, bukan per chunk (satu request memuat "
            "~40 chunk). Pakai --request-delay 5 untuk uji cepat."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=_flag_default(4, suppress_defaults),
        help=(
            "Berapa kali satu request diulang sebelum proses dihentikan dengan "
            "rapi (default: 4, backoff 5s, 10s, 20s, 40s)."
        ),
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        default=_flag_default(False, suppress_defaults),
        help=(
            "Hapus vector store dan checkpoint lebih dulu, lalu bangun dari nol. "
            "Tanpa flag ini, proses indeks bersifat menambah: file yang sudah "
            "selesai dilewati dan proses-proses sebelumnya dilanjutkan."
        ),
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=_flag_default(None, suppress_defaults),
        help=(
            "Lokasi file checkpoint. Default: 'index_state.json' di folder induk "
            "--vector-dir, ditambah akhiran nama model embedding. Jadi file ini "
            "otomatis ikut kalau folder vector atau model embedding diganti."
        ),
    )


def add_verbose_flag(parser: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    """Daftarkan flag ``--verbose`` pada parser utama dan/atau subcommand ``ask``."""
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help=(
            "Tampilkan langkah perhitungan gate self-correction "
            "(dekomposisi, vonis per pernyataan, ekstraksi kalimat krusial)."
        ),
    )


def add_common_flags(
    parser: argparse.ArgumentParser, suppress_defaults: bool = False
) -> None:
    """Flag lokasi sumber/vector dan model chat.

    Sama seperti flag indeks, flag ini juga didaftarkan pada subcommand supaya
    boleh ditulis sesudah kata ``index`` atau ``ask``.
    """
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=_flag_default(DEFAULT_SOURCE_DIR, suppress_defaults),
        help="Folder dokumen sumber untuk dibuat vector.",
    )
    parser.add_argument(
        "--vector-dir",
        type=Path,
        default=_flag_default(DEFAULT_VECTOR_DIR, suppress_defaults),
        help=(
            "Folder INDUK vector store (default: storage/chroma). Di dalamnya "
            "dibuat satu subfolder per model embedding, jadi mengganti model "
            "tidak menimpa indeks model lain. Isinya hanya dihapus kalau "
            "memakai --rebuild, dan hanya subfolder model yang sedang dipakai."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default=_flag_default(DEFAULT_EMBEDDING_MODEL, suppress_defaults),
        help=(
            "Model embedding Google Gemini (default: models/gemini-embedding-2). "
            "Setiap model punya folder vector store DAN file checkpoint sendiri, "
            "sehingga indeks beberapa model bisa hidup berdampingan."
        ),
    )
    parser.add_argument(
        "--model",
        default=_flag_default(
            os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite"), suppress_defaults
        ),
        help="Model chat Google Gemini.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=_flag_default(RagSettings().temperature, suppress_defaults),
        help=(
            "Temperature GENERASI jawaban (default: 0.7). 0.0 = paling "
            "deterministik, 0.7-1.0 = variasi bahasa lebih kaya. Tidak "
            "memengaruhi penilai metrik (lihat metric_temperature)."
        ),
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=_flag_default(None, suppress_defaults),
        help=(
            "Nucleus sampling top-p (0-1). Kosong = tidak dikirim, sehingga "
            "default server Gemini (0.95) yang berlaku."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=_flag_default(None, suppress_defaults),
        help="Top-k sampling. Kosong = pakai default server Gemini.",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG self-correction dengan LangChain dan Chroma."
    )
    add_common_flags(parser)
    add_index_flags(parser)
    add_verbose_flag(parser)
    add_retrieval_flags(parser)

    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser(
        "index", help="Buat atau lanjutkan indeks dari folder sumber."
    )
    add_common_flags(index_parser, suppress_defaults=True)
    add_index_flags(index_parser, suppress_defaults=True)

    ask_parser = subparsers.add_parser("ask", help="Tanya dokumen dari vector store.")
    ask_parser.add_argument("question", help="Pertanyaan untuk RAG.")
    ask_parser.add_argument(
        "--rag-mode", choices=["self-correction", "baseline"],
        default="self-correction",
        help="baseline: retrieval lalu jawab langsung, tanpa gate atau koreksi.",
    )
    add_common_flags(ask_parser, suppress_defaults=True)
    add_verbose_flag(ask_parser, suppress_defaults=True)
    add_retrieval_flags(ask_parser, suppress_defaults=True)

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    # Index & ask membutuhkan GOOGLE_API_KEY (embedding Gemini).
    require_api_key()

    settings = RagSettings(
        source_dir=args.source_dir,
        vector_dir=args.vector_dir,
        embedding_model=args.embedding_model,
        model_name=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        retrieval_k=args.retrieval_k,
        retrieval_k_increment=args.retrieval_k_increment,
        max_corrections=args.max_corrections,
        context_expansion_window=args.context_expansion_window,
        context_relevance_min_sentences=args.context_relevance_min_sentences,
        context_relevance_min_ratio=args.context_relevance_min_ratio,
        faithfulness_threshold=args.faithfulness_threshold,
        ocr_dpi=args.ocr_dpi,
        ocr_image_min_area=args.ocr_image_min_area,
        index_batch_size=args.index_batch_size,
        request_delay_seconds=args.request_delay,
        max_retries=args.max_retries,
        state_file=args.state_file
        or (args.vector_dir.parent / DEFAULT_STATE_FILE.name),
    )

    if args.command == "index":
        report = index_source_dir(settings, rebuild=args.rebuild)
        print()
        if report.stopped_reason:
            print(
                "Indeks BELUM selesai. Jalankan perintah yang sama lagi untuk "
                "melanjutkan - file yang sudah beres tidak akan diulang."
            )
            raise SystemExit(2)
        print(
            f"Indeks {'dibangun ulang' if args.rebuild else 'diperbarui'} di "
            f"'{resolve_vector_dir(settings)}' "
            f"(model embedding: {settings.embedding_model}): "
            f"{report.chunks} chunk dari "
            f"{report.pages} halaman. "
            f"File diindeks sekarang: {report.files_indexed}; "
            f"dilewati (sudah selesai): {report.files_skipped}; "
            f"gagal: {report.files_failed}; total file: {report.files_total}."
        )
        return

    if args.command == "ask":
        answer_fn = answer_baseline if args.rag_mode == "baseline" else answer_with_self_correction
        result = answer_fn(
            args.question, settings, progress=print if args.verbose else None
        )
        print(result.answer)
        print()
        if args.rag_mode == "baseline":
            print(
                f"[baseline] chunk={result.total_document} | "
                "putaran-tuntas=1 koreksi=0 | retrieval lalu jawab langsung"
            )
            return
        print(
            "[self-correction] "
            f"Context Relevance CR=|S_ext|/|S| = {result.context_relevance} "
            f"({result.context_relevance_extracted}/{result.context_sentences} kalimat krusial) | "
            f"Faithfulness F=|V|/|S| = {result.faithfulness} "
            f"({result.supported_statements}/{result.total_statements} pernyataan didukung) | "
            f"putaran-tuntas={result.attempts} koreksi={result.corrections} | "
            f"sitasi-dibuang={result.citations_removed} | "
            f"berhenti: {result.stop_reason}"
        )
        if result.degraded:
            print(
                "[peringatan] mode degradasi: "
                f"{result.degraded_reason or 'layanan LLM tidak tersedia'}"
            )


if __name__ == "__main__":
    main()
