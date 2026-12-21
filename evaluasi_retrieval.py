"""Evaluasi kualitas retrieval RAG: Recall@k, Precision@k, dan MRR.

Metode ini mengukur LAPIS RETRIEVAL saja (bukan kualitas jawaban LLM).
Untuk tiap soal di data_evaluasi/soal_retrieval.json, sistem mengambil
top-k chunk lalu dibandingkan dengan label chunk yang "benar" (relevant).

Metrik:
- Recall@k  : berapa proporsi chunk benar yang berhasil diambil (0-1).
- Precision@k: berapa proporsi dari hasil retrieval yang memang benar (0-1).
- MRR       : Mean Reciprocal Rank — 1/posisi chunk benar pertama (0-1).

Cara pakai:
  D:/APP/MiniConda/python.exe evaluasi_retrieval.py --k-list 5,10,15
  D:/APP/MiniConda/python.exe evaluasi_retrieval.py --output-md tabel.md

Storage:
  Memakai vector store Chroma (embedding dense Gemini) dengan pencarian
  kemiripan (similarity / top-k chunk paling mirip).

Tips:
- Untuk mengisi label chunk, jalankan: bantu_label.py
- Urutan k pada --k-list bisa meniru koreksi beruntun self-correction
  (default RagSettings: k=5 lalu +5 tiap koreksi -> 5,10,15).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.chdir(Path(__file__).parent)

from dotenv import load_dotenv

load_dotenv()

from llm_retry import invoke_with_retry
from rag_self_correction import (
    RagSettings,
    build_retriever,
    llm_retry_policy,
    load_vector_store,
)

DEFAULT_SOAL = Path("data_evaluasi/soal_retrieval.json")


# ---------------------------------------------------------------------------
# Identifikasi chunk
# ---------------------------------------------------------------------------


def norm_source(source) -> str:
    """Nama berkas portabel untuk indeks Windows yang dievaluasi di Linux."""
    return Path(str(source or "").replace("\\", "/")).name


def meta_key(meta: dict) -> tuple[str, int, int]:
    """Kunci unik chunk dari metadata: (nama file, halaman, indeks chunk)."""
    meta = meta or {}
    try:
        page = int(meta.get("page"))
    except (TypeError, ValueError):
        page = -1
    try:
        idx = int(meta.get("chunk_index"))
    except (TypeError, ValueError):
        idx = -1
    return (norm_source(meta.get("source")), page, idx)


def doc_key(doc) -> tuple[str, int, int]:
    return meta_key(getattr(doc, "metadata", None))


def spec_matches(key: tuple[str, int, int], spec: dict) -> bool:
    """Cocokkan kunci chunk dengan satu label.

    Label boleh parsial:
      {"source": "...", "page": 35}            -> semua chunk hal. 35 file tsb
      {"page": 36, "chunk_index": 2}           -> chunk tertentu (file apa pun)
      {"page": 34}                             -> semua chunk hal. 34 (file apa pun)
    """
    src, page, idx = key
    if "page" in spec:
        try:
            if page != int(spec["page"]):
                return False
        except (TypeError, ValueError):
            return False
    if "chunk_index" in spec:
        try:
            if idx != int(spec["chunk_index"]):
                return False
        except (TypeError, ValueError):
            return False
    if spec.get("source"):
        if src != norm_source(spec["source"]):
            return False
    return True


def relevant_keys(all_keys: list[tuple[str, int, int]], specs: list[dict]) -> set:
    """Semua chunk yang dianggap benar untuk satu soal."""
    return {k for k in all_keys if any(spec_matches(k, s) for s in specs)}


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------


def evaluate_retrieval(retrieved, relevant: set) -> dict:
    """Hitung Precision, Recall, dan Reciprocal Rank untuk satu retrieval."""
    k = len(retrieved)
    matched = 0
    first_rank = None
    for rank, doc in enumerate(retrieved, start=1):
        if doc_key(doc) in relevant:
            matched += 1
            if first_rank is None:
                first_rank = rank

    precision = matched / k if k else 0.0
    recall = matched / len(relevant) if relevant else 0.0
    rr = 1.0 / first_rank if first_rank else 0.0
    return {
        "matched": matched,
        "total_relevant": len(relevant),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "rr": round(rr, 3),
        "first_rank": first_rank,
    }


def collect_all_keys(vector_store) -> list[tuple[str, int, int]]:
    """Ambil metadata semua chunk di koleksi (untuk denominator recall)."""
    raw = vector_store.get()
    metadatas = raw.get("metadatas") or []
    return [meta_key(m) for m in metadatas]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def print_table(rows: list[dict], k_list: list[int]) -> None:
    header = (
        f"{'No':<4}{'K':<5}{'Recall@k':<10}{'Prec@k':<10}{'MRR':<7}"
        f"{'matched':<10}{'relevant':<9}Soal"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['no']:<4}{r['k']:<5}{r['recall']:<10}{r['precision']:<10}"
            f"{r['rr']:<7}{r['matched']:<10}{r['total_relevant']:<9}"
            f"{r['question'][:60]}"
        )

    print()
    print("Rata-rata per k:")
    for k in k_list:
        group = [r for r in rows if r["k"] == k]
        if not group:
            continue
        avg = lambda key: round(sum(r[key] for r in group) / len(group), 3)
        print(
            f"  k={k:<3} Recall@k={avg('recall'):<7} Prec@k={avg('precision'):<7}"
            f" MRR={avg('rr')}"
        )


def build_markdown(rows: list[dict], k_list: list[int]) -> str:
    lines = [
        "| No | K | Recall@k | Precision@k | MRR | matched/relevant | Soal |",
        "|----|---|----------|-------------|-----|------------------|------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['no']} | {r['k']} | {r['recall']} | {r['precision']} "
            f"| {r['rr']} | {r['matched']}/{r['total_relevant']} "
            f"| {r['question'][:50].replace('|', '/')} |"
        )
    lines.append("")
    lines.append("**Rata-rata per k:**")
    lines.append("")
    lines.append("| K | Recall@k | Precision@k | MRR |")
    lines.append("|---|----------|-------------|-----|")
    for k in k_list:
        group = [r for r in rows if r["k"] == k]
        if not group:
            continue
        avg = lambda key: round(sum(r[key] for r in group) / len(group), 3)
        lines.append(f"| {k} | {avg('recall')} | {avg('precision')} | {avg('rr')} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluasi kualitas retrieval RAG (Recall@k, Precision@k, MRR)."
    )
    parser.add_argument(
        "--soal", type=Path, default=DEFAULT_SOAL,
        help="File JSON berisi daftar soal + label chunk benar.",
    )
    parser.add_argument(
        "--k-list", default="5,10,15",
        help="Nilai k yang diuji, pisahkan koma (default: 5,10,15).",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Tampilkan daftar chunk yang terambil per soal.",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None,
        help="Simpan hasil lengkap ke file JSON.",
    )
    parser.add_argument(
        "--output-md", type=Path, default=None,
        help="Simpan tabel hasil ke file Markdown (untuk skripsi/laporan).",
    )
    args = parser.parse_args()

    if not args.soal.exists():
        sys.exit(
            f"File soal tidak ditemukan: {args.soal}\n"
            "Isi data_evaluasi/soal_retrieval.json (contoh sudah tersedia)."
        )

    soal_list = json.loads(args.soal.read_text(encoding="utf-8"))
    if not soal_list:
        sys.exit("File soal kosong. Tambahkan minimal satu soal.")

    base = RagSettings()

    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    if not k_list:
        sys.exit("--k-list tidak valid.")

    print("Memuat penyimpanan...")
    vector_store = load_vector_store(base)
    all_keys = collect_all_keys(vector_store)
    print(f"Total chunk di koleksi: {len(all_keys)}")
    # Label yang tidak ada di indeks bukan kegagalan retrieval. Hentikan
    # sebelum memanggil embedding agar masalah dataset tidak menjadi skor 0.
    invalid = [
        no for no, soal in enumerate(soal_list, start=1)
        if str(soal.get("question", "")).strip()
        and not relevant_keys(all_keys, soal.get("relevant", []))
    ]
    if invalid:
        sys.exit(
            f"Label relevan tidak ditemukan di indeks untuk soal: {invalid}. "
            "Periksa field relevant, source, page, chunk_index, dan indeks yang dipakai. "
            "Evaluasi dihentikan; label tidak valid tidak dihitung sebagai skor 0."
        )
    print(
        f"Penyimpanan: chroma | Pencarian: similarity (top-k) "
        f"| k yang diuji: {k_list}\n"
    )

    rows: list[dict] = []
    for no, soal in enumerate(soal_list, start=1):
        question = str(soal.get("question", "")).strip()
        if not question:
            print(f"[!] Soal #{no} tidak punya 'question', dilewati.")
            continue
        specs = soal.get("relevant", [])
        relevant = relevant_keys(all_keys, specs)
        print(f"Soal #{no}: {question}")
        print(f"  Chunk benar (label): {len(relevant)} chunk")

        for k in k_list:
            eff = replace(base, retrieval_k=k)
            retriever = build_retriever(vector_store, eff)
            docs = invoke_with_retry(
                retriever,
                question,
                policy=llm_retry_policy(eff),
                label=f"pencarian dokumen (k={k})",
                log=print if args.verbose else None,
            )
            m = evaluate_retrieval(docs, relevant)

            if args.verbose:
                print(f"  k={k}: ambil {len(docs)} chunk")
                for rank, doc in enumerate(docs, start=1):
                    key = doc_key(doc)
                    flag = " [BENAR]" if key in relevant else ""
                    print(
                        f"    #{rank} hal.{key[1]} chunk{key[2]} "
                        f"({key[0]}){flag}"
                    )

            rows.append(
                {
                    "no": no,
                    "k": k,
                    "question": question,
                    **m,
                }
            )
        print()

    print_table(rows, k_list)

    if args.output_json:
        args.output_json.write_text(
            json.dumps(
                {
                    "storage_type": "chroma",
                    "k_list": k_list,
                    "results": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nHasil JSON disimpan ke {args.output_json}")

    if args.output_md:
        args.output_md.write_text(build_markdown(rows, k_list), encoding="utf-8")
        print(f"Tabel Markdown disimpan ke {args.output_md}")


if __name__ == "__main__":
    main()
