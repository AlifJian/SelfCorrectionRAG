"""Evaluasi RAG memakai metrik RAGAS (dekomposisi + aritmetika, bukan skor jadi).

Berbeda dari `evaluasi_jawaban.py` (metrik teks berbasis kunci jawaban) skrip
ini bersifat REFERENCE-FREE: hanya butuh pertanyaan, konteks, dan jawaban.
Skornya juga bukan hasil "minta nilai ke LLM", melainkan dihitung dari langkah
antara yang eksplisit — lihat `ragas_metrics.py`.

Metrik:
- Faithfulness       F  = |V| / |S|
- Context Relevance  CR = |S_ext| / |S|
- Answer Relevance   AR = (1/n) * sum cos_sim(q, q_i)

Dua mode:
1. statis (default): pakai "answer" di file JSON. Konteks diambil dari field
   "context" bila ada (string, atau list of string, atau list of
   {"source","page","text"}). Tanpa "context", Context Relevance dilewati.
2. rag: jalankan pipeline rag_self_correction untuk menghasilkan jawaban DAN
   konteks yang benar-benar dipakai (setelah ekspansi konteks), lalu nilai.

Cara pakai:
  D:/APP/MiniConda/python.exe evaluasi_ragas.py --mode rag --limit 2 --verbose
  D:/APP/MiniConda/python.exe evaluasi_ragas.py --mode rag \\
      --context-expansion-window 2 --output-md data_evaluasi/hasil_ragas.md

  # Bandingkan dengan cara "minta skor langsung" ala GPT Score (Tabel 1 paper):
  D:/APP/MiniConda/python.exe evaluasi_ragas.py --mode rag --direct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.chdir(Path(__file__).parent)

from dotenv import load_dotenv

load_dotenv()

from ragas_metrics import (
    METRIC_DEFINITIONS,
    answer_relevance,
    context_relevance,
    direct_score,
    faithfulness,
    prompts_markdown,
    split_sentences,
)
from rag_self_correction import (
    RagSettings,
    build_llm,
    format_documents,
    llm_retry_policy,
)

DEFAULT_SOAL = Path("data_evaluasi/soal_jawaban.json")

METRIC_LABELS = {
    "faithfulness": "Faith",
    "context_relevance": "CtxRel",
    "answer_relevance": "AnsRel",
    "direct_faithfulness": "DrF",
    "direct_context_relevance": "DrCR",
}
METRIC_ORDER = list(METRIC_LABELS)


# ---------------------------------------------------------------------------
# Konteks dari file soal (mode statis)
# ---------------------------------------------------------------------------


def context_from_item(item: dict) -> tuple[str | None, list[str] | None]:
    """Ambil (teks_konteks_dengan_header, daftar_kalimat_isi) dari satu soal.

    Header "[Sumber n: ...]" disertakan pada teks yang dilihat LLM, tetapi
    TIDAK dihitung sebagai kalimat pada |S| (Context Relevance).
    """
    raw = item.get("context")
    if raw is None:
        return None, None

    if isinstance(raw, str):
        text = raw.strip()
        return (text, split_sentences(text)) if text else (None, None)

    if not isinstance(raw, list):
        return None, None

    blocks: list[str] = []
    sentences: list[str] = []
    for index, entry in enumerate(raw, start=1):
        if isinstance(entry, dict):
            content = str(entry.get("text") or entry.get("content") or "").strip()
            if not content:
                continue
            source = str(entry.get("source") or "dokumen")
            page = entry.get("page")
            header = f"[Sumber {index}: {source}"
            if page is not None:
                header += f" - Halaman {page}"
            header += "]"
            blocks.append(f"{header}\n{content}")
        else:
            content = str(entry).strip()
            if not content:
                continue
            blocks.append(content)
        sentences.extend(split_sentences(content))

    if not blocks:
        return None, None
    return "\n\n".join(blocks), sentences


def context_from_documents(documents) -> tuple[str, list[str]]:
    """Konteks dari dokumen hasil retrieval (mode rag)."""
    texts = [doc.page_content for doc in documents]
    sentences: list[str] = []
    for text in texts:
        sentences.extend(split_sentences(text))
    return format_documents(documents), sentences


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def present_metrics(rows: list[dict]) -> list[str]:
    return [m for m in METRIC_ORDER if any(r.get(m) is not None for r in rows)]


def _fmt(value) -> str:
    return "-" if value is None else str(value)


def print_table(rows: list[dict], metrics: list[str]) -> None:
    header = f"{'No':<4}" + "".join(f"{METRIC_LABELS[m]:<9}" for m in metrics) + "Soal"
    print(header)
    print("-" * (len(header) + 20))
    for row in rows:
        values = "".join(f"{_fmt(row.get(m)):<9}" for m in metrics)
        print(f"{row['no']:<4}{values}{row['question'][:48]}")

    print()
    print("Rata-rata:")
    for metric in metrics:
        values = [r[metric] for r in rows if r.get(metric) is not None]
        if not values:
            continue
        avg = round(sum(values) / len(values), 4)
        print(f"  {METRIC_LABELS[metric]:<7} = {avg}  (n={len(values)})")
    print()
    for metric in metrics:
        print(f"  {METRIC_LABELS[metric]}: {METRIC_DEFINITIONS[metric.split('_', 1)[1]] if metric.startswith('direct_') else METRIC_DEFINITIONS[metric]}")


def build_markdown(rows: list[dict], metrics: list[str], meta: dict) -> str:
    lines = [
        "# Evaluasi RAGAS (reference-free)",
        "",
        f"- Mode: `{meta['mode']}` | Model: `{meta['model']}`",
        f"- Pengaturan retrieval: `{meta['retrieval']}`",
        f"- Jumlah soal dinilai: {len(rows)}",
        "",
        "## Rumus yang dipakai",
        "",
    ]
    for key, description in METRIC_DEFINITIONS.items():
        lines.append(f"- **{METRIC_LABELS[key]}** — {description}")
    lines += [
        "",
        "## Hasil",
        "",
        "| No | " + " | ".join(METRIC_LABELS[m] for m in metrics) + " | Soal |",
        "|----|" + "---|" * len(metrics) + "------|",
    ]
    for row in rows:
        values = " | ".join(_fmt(row.get(m)) for m in metrics)
        lines.append(
            f"| {row['no']} | {values} | "
            f"{row['question'][:45].replace('|', '/')} |"
        )

    lines += ["", "**Rata-rata:**", "", "| Metrik | Nilai | n |", "|--------|---|----|"]
    for metric in metrics:
        values = [r[metric] for r in rows if r.get(metric) is not None]
        if not values:
            continue
        avg = round(sum(values) / len(values), 4)
        lines.append(f"| {METRIC_LABELS[metric]} | {avg} | {len(values)} |")

    lines += ["", "## Rincian dekomposisi", ""]
    for row in rows:
        lines.append(f"### Soal #{row['no']}: {row['question']}")
        lines.append("")
        if row.get("faithfulness_supported") is not None:
            lines.append(
                f"- Faithfulness = {row['faithfulness']} "
                f"(pernyataan didukung {row['faithfulness_supported']})"
            )
            for verdict in row.get("faithfulness_detail", []):
                flag = "OK" if verdict["supported"] else "TIDAK"
                lines.append(f"  - [{flag}] {verdict['statement']}")
        if row.get("context_relevance_extracted") is not None:
            lines.append(
                f"- Context Relevance = {row['context_relevance']} "
                f"(kalimat krusial {row['context_relevance_extracted']})"
            )
            for sentence in row.get("context_relevance_matched", []):
                lines.append(f"  - [KRUSIAL] {sentence}")
            for sentence in row.get("context_relevance_unmatched", []):
                lines.append(f"  - [TIDAK ADA DI KONTEKS] {sentence}")
        if row.get("answer_relevance") is not None:
            lines.append(f"- Answer Relevance = {row['answer_relevance']}")
            for question, sim in zip(
                row.get("answer_relevance_questions", []),
                row.get("answer_relevance_similarities", []),
            ):
                lines.append(f"  - sim={sim}: {question}")
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_rag(question: str, base: RagSettings, progress=None):
    from rag_self_correction import answer_with_self_correction

    return answer_with_self_correction(question, base, progress)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluasi RAG dengan metrik RAGAS (faithfulness, context relevance, "
            "answer relevance) yang dihitung secara eksplisit."
        )
    )
    parser.add_argument(
        "--soal", type=Path, default=DEFAULT_SOAL,
        help="File JSON berisi question, answer, dan (opsional) context.",
    )
    parser.add_argument(
        "--mode", choices=["statis", "rag"], default="statis",
        help="statis: pakai 'answer'/'context' di JSON. rag: jalankan pipeline RAG.",
    )
    parser.add_argument(
        "--retrieval-k", type=int, default=None,
        help="Jumlah dokumen untuk mode rag (default: nilai RagSettings).",
    )
    parser.add_argument(
        "--context-expansion-window", type=int, default=None,
        help="Jendela ekspansi konteks untuk mode rag (default: nilai RagSettings).",
    )
    parser.add_argument(
        "--max-corrections", type=int, default=None,
        help="Batas koreksi untuk mode rag (default: nilai RagSettings).",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Override model LLM penilai (default: nilai RagSettings).",
    )
    parser.add_argument(
        "--n-questions", type=int, default=3,
        help="Banyak pertanyaan yang di-generate untuk Answer Relevance (default: 3).",
    )
    parser.add_argument(
        "--no-answer-relevance", action="store_true",
        help="Lewati Answer Relevance (menghemat panggilan embedding).",
    )
    parser.add_argument(
        "--direct", action="store_true",
        help="Hitung juga baseline 'minta skor langsung' ala GPT Score.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Batasi jumlah soal yang dinilai.",
    )
    parser.add_argument(
        "--delay", type=float, default=0.0,
        help="Jeda (detik) antar soal untuk menghindari rate limit.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Tampilkan langkah perhitungan (dekomposisi, verifikasi, ekstraksi).",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None,
        help="Simpan hasil lengkap (termasuk dekomposisi) ke JSON.",
    )
    parser.add_argument(
        "--output-md", type=Path, default=None,
        help="Simpan tabel + rincian ke Markdown (untuk lampiran skripsi).",
    )
    parser.add_argument(
        "--output-prompts", type=Path, default=None,
        help=(
            "Simpan prompt RAGAS yang dipakai (sesuai paper) ke file Markdown, "
            "lalu keluar. Berguna untuk lampiran metodologi skripsi."
        ),
    )
    args = parser.parse_args()

    if args.output_prompts:
        args.output_prompts.write_text(prompts_markdown(), encoding="utf-8")
        print(f"Prompt RAGAS disimpan ke {args.output_prompts}")
        return

    if not args.soal.exists():
        sys.exit(f"File soal tidak ditemukan: {args.soal}")

    soal_list = json.loads(args.soal.read_text(encoding="utf-8"))
    if not soal_list:
        sys.exit("File soal kosong. Tambahkan minimal satu soal.")
    if args.limit:
        soal_list = soal_list[: args.limit]

    base = RagSettings()
    if args.retrieval_k:
        base = replace(base, retrieval_k=args.retrieval_k)
    if args.max_corrections is not None:
        base = replace(base, max_corrections=args.max_corrections)
    if args.context_expansion_window is not None:
        base = replace(base, context_expansion_window=args.context_expansion_window)
    if args.model:
        base = replace(base, model_name=args.model)
    if args.mode == "rag":
        from rag_self_correction import require_api_key

        require_api_key()

    llm = build_llm(base)
    policy = llm_retry_policy(base)
    embeddings = None
    if not args.no_answer_relevance:
        from rag_self_correction import build_embeddings

        # Ikut model embedding yang dipakai base settings, supaya skor
        # answer-relevance tidak dihitung dengan model yang berbeda dari
        # model yang membangun indeks.
        embeddings = build_embeddings(base)

    def progress(message: str) -> None:
        if args.verbose:
            print(message)

    print(
        f"Mode: {args.mode} | Model: {base.model_name} "
        f"| retrieval_k={base.retrieval_k} "
        f"| window={base.context_expansion_window}\n"
    )

    rows: list[dict] = []
    for no, item in enumerate(soal_list, start=1):
        question = str(item.get("question", "")).strip()
        if not question:
            print(f"[!] Soal #{no} tidak punya 'question', dilewati.")
            continue

        attempts = corrections = None
        context_text: str | None = None
        context_sentences: list[str] | None = None
        loop_result = None

        if args.mode == "rag" or not str(item.get("answer", "")).strip():
            try:
                loop_result = run_rag(question, base, progress)
            except Exception as exc:  # pragma: no cover
                print(f"[!] Soal #{no}: gagal menjalankan RAG: {exc}. Dilewati.")
                continue
            answer = loop_result.answer
            attempts, corrections = loop_result.attempts, loop_result.corrections
            context_text, context_sentences = context_from_documents(
                loop_result.used_documents
            )
            context_chunks = len(loop_result.used_documents)
        else:
            answer = str(item.get("answer", "")).strip()
            context_text, context_sentences = context_from_item(item)
            context_chunks = (
                len(item.get("context") or [])
                if isinstance(item.get("context"), list)
                else (1 if context_text else 0)
            )

        row: dict = {
            "no": no,
            "mode": args.mode,
            "question": question,
            "answer": answer,
            "attempts": attempts,
            "corrections": corrections,
            "context_chunks": context_chunks,
        }

        print(f"Soal #{no}: {question}")
        if args.verbose:
            print(f"  Jawaban: {answer[:160]}{'...' if len(answer) > 160 else ''}")

        # --- Faithfulness & Context Relevance ----------------------------
        # Mode rag: angkanya diambil dari loop self-correction (sudah dihitung
        # di sana sebagai gate), jadi tidak dipanggil ulang.
        if loop_result is not None and loop_result.faithfulness is not None:
            row["faithfulness"] = loop_result.faithfulness
            row["faithfulness_supported"] = (
                f"{loop_result.supported_statements}/{loop_result.total_statements}"
            )
            row["context_relevance"] = loop_result.context_relevance
            row["context_relevance_extracted"] = (
                f"{loop_result.context_relevance_extracted}/"
                f"{loop_result.context_sentences}"
            )
            print(
                f"  Faithfulness      = {loop_result.faithfulness}  "
                f"({row['faithfulness_supported']} pernyataan didukung; "
                "dari gate loop)"
            )
            print(
                f"  Context Relevance = {loop_result.context_relevance}  "
                f"({row['context_relevance_extracted']} kalimat krusial; "
                "dari gate loop)"
            )
            if loop_result.stop_reason:
                print(f"  Self-correction   : {loop_result.stop_reason}")
        elif not context_text:
            print("  [!] Konteks tidak tersedia; Faithfulness & Context Relevance dilewati.")
        else:
            try:
                faith = faithfulness(
                    llm, answer, context_text, progress, question, policy
                )
                row["faithfulness"] = faith.score
                row["faithfulness_supported"] = f"{faith.supported}/{faith.total}"
                row["faithfulness_detail"] = [v.__dict__ for v in faith.verdicts]
                print(
                    f"  Faithfulness      = {faith.score}  "
                    f"({faith.supported}/{faith.total} pernyataan didukung konteks)"
                )
            except Exception as exc:  # pragma: no cover
                print(f"  [!] Faithfulness gagal: {exc}")

            # --- Context Relevance: CR = |S_ext| / |S| -------------------
            try:
                ctx = context_relevance(
                    llm, question, context_text, context_sentences, progress, policy
                )
                row["context_relevance"] = ctx.score
                row["context_relevance_extracted"] = (
                    f"{ctx.extracted}/{ctx.total_sentences}"
                )
                row["context_relevance_matched"] = ctx.matched_sentences
                row["context_relevance_unmatched"] = ctx.unmatched
                print(
                    f"  Context Relevance = {ctx.score}  "
                    f"({ctx.extracted}/{ctx.total_sentences} kalimat krusial)"
                )
                if ctx.unmatched:
                    print(
                        f"    [!] {len(ctx.unmatched)} kalimat hasil ekstraksi tidak "
                        "ditemukan di konteks (tidak dihitung)."
                    )
            except Exception as exc:  # pragma: no cover
                print(f"  [!] Context Relevance gagal: {exc}")

        # --- Answer Relevance: AR = (1/n) * sum cos_sim ------------------
        if embeddings is not None:
            try:
                rel = answer_relevance(
                    llm, question, answer, embeddings, args.n_questions, progress, policy
                )
                row["answer_relevance"] = rel.score
                row["answer_relevance_questions"] = rel.questions
                row["answer_relevance_similarities"] = rel.similarities
                print(f"  Answer Relevance  = {rel.score}  (n={len(rel.questions)})")
            except Exception as exc:  # pragma: no cover
                print(f"  [!] Answer Relevance gagal: {exc}")

        # --- Baseline pembanding (opsional) ------------------------------
        if args.direct and context_text:
            for aspect in ("faithfulness", "context_relevance"):
                try:
                    value = direct_score(
                        llm, aspect, question, context_text, answer, policy
                    )
                    row[f"direct_{aspect}"] = value
                    print(f"  Langsung ({aspect}) = {value}")
                except Exception as exc:  # pragma: no cover
                    print(f"  [!] Skor langsung {aspect} gagal: {exc}")

        rows.append(row)
        print()

        if args.delay > 0 and no < len(soal_list):
            time.sleep(args.delay)

    if not rows:
        sys.exit("Tidak ada soal yang berhasil dievaluasi.")

    metrics = present_metrics(rows)
    print_table(rows, metrics)

    if args.output_json:
        args.output_json.write_text(
            json.dumps(
                {
                    "metrics": metrics,
                    "metric_labels": {m: METRIC_LABELS[m] for m in metrics},
                    "definitions": METRIC_DEFINITIONS,
                    "settings": {
                        "mode": args.mode,
                        "model": base.model_name,
                        "retrieval_k": base.retrieval_k,
                        "context_expansion_window": base.context_expansion_window,
                        "max_corrections": base.max_corrections,
                        "n_questions": args.n_questions,
                    },
                    "results": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nHasil JSON disimpan ke {args.output_json}")

    if args.output_md:
        meta = {
            "mode": args.mode,
            "model": base.model_name,
            "retrieval": (
                f"retrieval_k={base.retrieval_k}, "
                f"window={base.context_expansion_window}, "
                f"max_corrections={base.max_corrections}"
            ),
        }
        args.output_md.write_text(
            build_markdown(rows, metrics, meta), encoding="utf-8"
        )
        print(f"Tabel Markdown disimpan ke {args.output_md}")


if __name__ == "__main__":
    main()
