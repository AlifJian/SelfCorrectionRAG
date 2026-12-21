"""Evaluasi jawaban: BERTScore F1, F1 token, ROUGE-L, dan faithfulness.

Faithfulness aktif secara default dan memakai LLM untuk menilai jawaban akhir
terhadap konteks generasi, sama untuk baseline dan self-correction. Skor gate
pipeline tidak dipakai ulang. Gunakan --no-faithfulness untuk penilaian teks saja.
Mode statis membutuhkan answer dan context untuk faithfulness; konteks yang
hilang menghasilkan N/A, bukan konteks hasil retrieval baru atau reference.
Mode rag dan baseline selalu menghasilkan jawaban baru.

Gunakan --only untuk mengulang sebagian soal saja (mis. --only 75,76,80-83)
ketika hanya baris tertentu yang gagal atau perlu diperbaiki.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

os.chdir(Path(__file__).parent)

from dotenv import load_dotenv

load_dotenv()

from rag_self_correction import RagSettings
from rag_config import build_llm, llm_retry_policy
from pipeline import format_documents
from ragas_metrics import faithfulness
from evaluasi_ragas import context_from_item

DEFAULT_SOAL = Path("data_evaluasi/soal_jawaban.json")


# ---------------------------------------------------------------------------
# Normalisasi & tokenisasi
# ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Huruf kecil, buang tanda baca, rapikan spasi."""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalize(text).split()


# ---------------------------------------------------------------------------
# Metrik teks (murni Python, tanpa LLM / tanpa pustaka eksternal)
# ---------------------------------------------------------------------------


def token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs_len(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]


def rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    lcs = _lcs_len(pred_tokens, ref_tokens)
    if lcs == 0 or not pred_tokens or not ref_tokens:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def score_answer(pred: str, ref: str) -> dict:
    """Metrik leksikal (deterministik, tanpa model)."""
    pt = tokenize(pred)
    rt = tokenize(ref)
    return {
        "f1": round(token_f1(pt, rt), 3),
        "rougeL": round(rouge_l_f1(pt, rt), 3),
    }


# ---------------------------------------------------------------------------
# BERTScore F1 (butuh: pip install bert-score)
# ---------------------------------------------------------------------------

try:
    import bert_score  # type: ignore

    HAS_BERTSCORE = True
except Exception:  # pragma: no cover
    HAS_BERTSCORE = False

DEFAULT_BERTSCORE_MODEL = "bert-base-multilingual-cased"


def bertscore_f1(
    preds: list[str],
    refs: list[str],
    model: str = DEFAULT_BERTSCORE_MODEL,
    batch_size: int = 8,
) -> list[float]:
    """Hitung BERTScore F1 sekaligus (batch) agar model hanya dimuat sekali.

    Di-batch karena memanggil bert_score.score() per pasangan berarti model
    transformer dimuat ulang setiap soal (lambat sekali di CPU).
    """
    if not preds:
        return []
    _, _, f1 = bert_score.score(
        preds,
        refs,
        lang="id",
        model_type=model,
        batch_size=batch_size,
        verbose=False,
    )
    return [round(float(x), 3) for x in f1]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

METRIC_ORDER = ["bertscore_f1", "f1", "rougeL", "faithfulness"]
METRIC_LABELS = {"bertscore_f1": "BS-F1", "f1": "F1", "rougeL": "R-L", "faithfulness": "Faith"}


def metric_config(use_bertscore: bool, use_faithfulness: bool = True) -> tuple[list[str], dict[str, str]]:
    """Daftar metrik aktif termasuk faithfulness bila tidak dinonaktifkan."""
    names = [m for m in METRIC_ORDER
             if (m != "bertscore_f1" or use_bertscore)
             and (m != "faithfulness" or use_faithfulness)]
    return names, {m: METRIC_LABELS[m] for m in names}


def metric_summary(rows: list[dict], metric: str) -> dict:
    values = [r[metric] for r in rows if r.get(metric) is not None]
    return {"mean": round(sum(values) / len(values), 3) if values else None,
            "count": len(values), "total": len(rows)}


def fmt(value) -> str:
    return "N/A" if value is None else str(value)


def print_table(rows: list[dict], metric_names: list[str], labels: dict[str, str]) -> None:
    header = f"{'No':<4}{'Mode':<7}" + "".join(f"{labels[m]:<7}" for m in metric_names) + "Soal"
    print(header)
    print("-" * len(header))
    for r in rows:
        vals = "".join(f"{fmt(r.get(m)):<7}" for m in metric_names)
        print(
            f"{r['no']:<4}{r['mode']:<7}{vals}{r['question'][:55]}"
        )

    print()
    print("Rata-rata:")
    for m in metric_names:
        summary = metric_summary(rows, m)
        print(f"  {labels[m]:<5} = {fmt(summary['mean'])} (n={summary['count']}/{summary['total']})")


def build_markdown(rows: list[dict], metric_names: list[str], labels: dict[str, str]) -> str:
    lines = [
        "| No | Mode | " + " | ".join(labels[m] for m in metric_names) + " | Soal |",
        "|----|------|" + "---|" * len(metric_names) + "------|",
    ]
    for r in rows:
        vals = " | ".join(fmt(r.get(m)) for m in metric_names)
        lines.append(
            f"| {r['no']} | {r['mode']} | {vals} "
            f"| {r['question'][:45].replace('|', '/')} |"
        )
    lines.append("")
    lines.append("**Rata-rata:**")
    lines.append("")
    lines.append("| Metrik | Nilai | Jumlah dinilai |")
    lines.append("|--------|-------|----------------|")
    for m in metric_names:
        summary = metric_summary(rows, m)
        lines.append(f"| {labels[m]} | {fmt(summary['mean'])} | {summary['count']}/{summary['total']} |")
    if "faithfulness" in metric_names:
        lines += ["", "Faithfulness dinilai ulang terhadap konteks generasi, bukan skor gate pipeline.",
                  "N/A tidak dihitung dalam rata-rata; periksa jumlah data yang berhasil dinilai."]
        for r in rows:
            if r.get("faithfulness") is None:
                lines.append(f"- Soal {r['no']}: {r.get('faithfulness_status', 'tidak tersedia')}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_rag(question: str, base: RagSettings, mode: str = "rag"):
    from rag_baseline import answer_baseline
    from rag_self_correction import answer_with_self_correction

    answer_fn = answer_baseline if mode == "baseline" else answer_with_self_correction
    result = answer_fn(question, base)
    return result


# ---------------------------------------------------------------------------
# Seleksi nomor soal (untuk mengulang hanya soal yang gagal)
# ---------------------------------------------------------------------------


def parse_selection(spec: str) -> set[int]:
    """Ubah ``"75,76,80-83"`` menjadi ``{75, 76, 80, 81, 82, 83}``.

    Nomor mengikuti posisi 1-based di file soal, sama dengan kolom ``no``
    pada hasil evaluasi sebelumnya.
    """
    chosen: set[int] = set()
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        start, sep, end = part.partition("-")
        if sep:
            lo, hi = int(start), int(end)
            if hi < lo:
                lo, hi = hi, lo
            chosen.update(range(lo, hi + 1))
        else:
            chosen.add(int(part))
    return chosen


def selection_arg(spec: str) -> set[int]:
    """Validasi nilai ``--only`` sedini mungkin (argparse akan menolak)."""
    try:
        chosen = parse_selection(spec)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"format nomor tidak dikenal: {spec!r} (contoh: 75,76,80-83)"
        ) from None
    if not chosen:
        raise argparse.ArgumentTypeError("daftar nomor kosong")
    if min(chosen) < 1:
        raise argparse.ArgumentTypeError("nomor soal dimulai dari 1")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluasi jawaban dan dukungan konteks dengan penilai LLM "
            "(BERTScore F1, F1 token, ROUGE-L, faithfulness)."
        )
    )
    parser.add_argument(
        "--soal", type=Path, default=DEFAULT_SOAL,
        help="File JSON berisi question + reference (+ answer opsional).",
    )
    parser.add_argument(
        "--only", type=selection_arg, default=None, metavar="N[,N|-N]",
        help=(
            "Uji hanya nomor soal tertentu, mis. --only 75,76,80-83. "
            "Nomor mengikuti posisi di file soal (kolom 'no' hasil sebelumnya). "
            "Dipakai untuk mengulang hanya soal yang gagal/degraded tanpa "
            "menjalankan ulang seluruh berkas."
        ),
    )
    parser.add_argument(
        "--mode", choices=["statis", "rag", "baseline"], default="statis",
        help=(
            "statis: pakai answer dan context yang ada di JSON. "
            "rag: jalankan pipeline RAG lalu skor (pembuatan jawaban "
            "pakai Gemini). "
            "baseline: selalu buat jawaban baru dengan retrieval lalu generasi langsung."
        ),
    )
    parser.add_argument(
        "--retrieval-k", type=int, default=None,
        help="Jumlah dokumen untuk mode rag (default: nilai RagSettings).",
    )
    parser.add_argument(
        "--max-corrections", type=int, default=None,
        help="Batas koreksi untuk mode rag (default: nilai RagSettings).",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None,
        help="Simpan hasil lengkap ke file JSON.",
    )
    parser.add_argument(
        "--output-md", type=Path, default=None,
        help="Simpan tabel hasil ke file Markdown (untuk skripsi/laporan).",
    )
    parser.add_argument(
        "--no-bertscore", action="store_true",
        help="Lewati BERTScore F1; metrik lain tetap dihitung.",
    )
    parser.add_argument(
        "--bertscore-model", type=str, default=DEFAULT_BERTSCORE_MODEL,
        help="Model BERTScore (default: bert-base-multilingual-cased).",
    )
    parser.add_argument(
        "--bertscore-batch", type=int, default=8,
        help="Ukuran batch BERTScore; kecilkan bila RAM/CPU terbatas (default: 8).",
    )
    parser.add_argument("--no-faithfulness", action="store_true",
                        help="Nonaktifkan penilaian dukungan konteks oleh LLM.")
    parser.add_argument("--judge-model", default=None,
                        help="Model Gemini penilai faithfulness (default: model RagSettings).")
    args = parser.parse_args()

    if not args.soal.exists():
        sys.exit(
            f"File soal tidak ditemukan: {args.soal}\n"
            "Isi data_evaluasi/soal_jawaban.json (contoh sudah tersedia)."
        )

    soal_list = json.loads(args.soal.read_text(encoding="utf-8"))
    if not soal_list:
        sys.exit("File soal kosong. Tambahkan minimal satu soal.")

    total_in_file = len(soal_list)
    if args.only:
        out_of_range = sorted(no for no in args.only if no > total_in_file)
        if out_of_range:
            print(
                f"[!] Nomor di luar jangkauan (file berisi {total_in_file} soal): "
                f"{out_of_range}"
            )
        numbered = [
            (no, item) for no, item in enumerate(soal_list, start=1) if no in args.only
        ]
        if not numbered:
            sys.exit("Tidak ada nomor soal yang cocok dengan --only.")
        selected = [no for no, _ in numbered]
        print(f"[i] --only aktif: {len(selected)} soal -> {selected}")
    else:
        numbered = list(enumerate(soal_list, start=1))

    base = RagSettings()
    if args.retrieval_k:
        base = replace(base, retrieval_k=args.retrieval_k)
    if args.max_corrections is not None:
        base = replace(base, max_corrections=args.max_corrections)

    # --- Metrik ------------------------------------------------------------
    use_bertscore = not args.no_bertscore
    if use_bertscore and not HAS_BERTSCORE:
        print(
            "[!] bert-score belum terpasang; BERTScore F1 dilewati.\n"
            "    Install: D:/APP/MiniConda/python.exe -m pip install bert-score"
        )
        use_bertscore = False
    if use_bertscore:
        print(f"[i] BERTScore F1 aktif (model: {args.bertscore_model}).")

    metric_names, metric_labels = metric_config(use_bertscore, not args.no_faithfulness)

    judge_settings = replace(base, model_name=args.judge_model or base.model_name, temperature=0.0)
    judge = None
    failures: list[dict] = []
    rows: list[dict] = []
    for no, item in numbered:
        question = str(item.get("question", "")).strip()
        ref = str(item.get("reference", "")).strip()
        if not question or not ref:
            failures.append({"no": no, "question": question, "error": "question/reference kosong"})
            print(f"[!] Soal #{no}: butuh 'question' dan 'reference'. Dilewati.")
            continue

        answer = str(item.get("answer", "")).strip()
        mode = args.mode
        attempts = corrections = None
        degraded = False
        degraded_reason = ""
        context, _ = context_from_item(item)
        context_documents = []
        if args.mode in ("rag", "baseline"):
            try:
                result = run_rag(question, base, args.mode)
                answer = result.answer
                attempts, corrections = result.attempts, result.corrections
                context = format_documents(result.used_documents) if result.used_documents else None
                context_documents = [
                    {"text": doc.page_content, "metadata": doc.metadata}
                    for doc in result.used_documents
                ]
                degraded, degraded_reason = result.degraded, result.degraded_reason
            except Exception as exc:
                failures.append({"no": no, "question": question, "error": str(exc)})
                print(f"[!] Soal #{no}: gagal menjawab: {exc}. Dilewati.")
                continue
        elif not answer:
            failures.append({"no": no, "question": question, "error": "answer kosong"})
            print(f"[!] Soal #{no}: mode statis membutuhkan answer. Dilewati.")
            continue

        row = {
            "no": no, "mode": mode, "question": question, "reference": ref,
            "answer": answer, "attempts": attempts, "corrections": corrections,
            "context": context, "context_documents": context_documents,
            "degraded": degraded, "degraded_reason": degraded_reason,
            **score_answer(answer, ref),
        }
        if not args.no_faithfulness:
            row.update(faithfulness=None, faithfulness_status="pending")
            if degraded:
                row["faithfulness_status"] = "generation_degraded"
            elif not context:
                row["faithfulness_status"] = "missing_context"
            elif not answer.strip():
                row["faithfulness_status"] = "empty_answer"
            else:
                try:
                    if judge is None:
                        judge = build_llm(judge_settings)
                    assessment = faithfulness(
                        judge, answer, context, question=question,
                        policy=llm_retry_policy(judge_settings),
                    )
                    row["faithfulness_detail"] = assessment.to_dict()
                    row["faithfulness_status"] = "ok" if assessment.total else "no_statements"
                    row["faithfulness"] = assessment.score if assessment.total else None
                except Exception as exc:
                    row["faithfulness_status"] = "error"
                    row["faithfulness_error"] = str(exc)
            if row["faithfulness"] is None:
                print(f"[!] Soal #{no}: Faith=N/A ({row['faithfulness_status']}).")
        rows.append(row)
        print(f"[{len(rows)}/{len(numbered)}] soal #{no} ({mode}) terjawab")

    if not rows:
        sys.exit("Tidak ada soal yang berhasil dievaluasi.")

    # BERTScore dihitung sekali untuk semua soal (model transformer mahal
    # dimuat ulang, jadi jangan per soal).
    if use_bertscore:
        print("\n[i] Menghitung BERTScore F1 ...")
        try:
            skor_bs = bertscore_f1(
                [r["answer"] for r in rows],
                [r["reference"] for r in rows],
                args.bertscore_model,
                args.bertscore_batch,
            )
        except Exception as exc:
            print(f"[!] BERTScore gagal: {exc}. Metrik lainnya tetap dilaporkan.")
            metric_names, metric_labels = metric_config(False, not args.no_faithfulness)
        else:
            for r, skor in zip(rows, skor_bs):
                r["bertscore_f1"] = skor

    print()
    for r in rows:
        detail = " ".join(f"{metric_labels[m]}={fmt(r.get(m))}" for m in metric_names)
        print(f"Soal #{r['no']} [{r['mode']}]: {r['question'][:60]}\n  {detail}")

    print()
    print_table(rows, metric_names, metric_labels)

    if args.output_json:
        args.output_json.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "metrics": metric_names,
                    "evaluation": {
                        "faithfulness_enabled": not args.no_faithfulness,
                        "judge_model": judge_settings.model_name,
                        "judge_temperature": judge_settings.temperature,
                        "faithfulness_context": "generation_context",
                        "faithfulness_method": "fresh_evaluation_not_pipeline_gate",
                        "retrieval_k": base.retrieval_k,
                        "max_corrections": base.max_corrections,
                    },
                    "summary": {m: metric_summary(rows, m) for m in metric_names},
                    "requested_questions": len(numbered),
                    "selection": {
                        "only": sorted(args.only) if args.only else None,
                        "total_in_file": total_in_file,
                    },
                    "failures": failures,
                    "results": rows,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nHasil JSON disimpan ke {args.output_json}")

    if args.output_md:
        args.output_md.write_text(
            build_markdown(rows, metric_names, metric_labels), encoding="utf-8"
        )
        print(f"Tabel Markdown disimpan ke {args.output_md}")


if __name__ == "__main__":
    main()
