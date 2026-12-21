"""Evaluasi offline konteks yang dikembalikan dan sumber yang disitasi.

Input --hasil adalah JSON keluaran evaluasi_jawaban.py (dengan context_documents).
Tidak menjalankan ulang retrieval atau LLM. Label digabungkan lewat question,
bukan nomor baris. Label harus lengkap: source, page, chunk_index untuk chunk.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CITATION = re.compile(r'[\(\[]\s*Sumber\b([^\)\]]*)[\)\]]', re.I)
METRICS = ('context_precision', 'context_recall', 'citation_precision', 'citation_recall', 'citation_validity')


def source_name(value):
    return str(value or '').replace('\\', '/').rsplit('/', 1)[-1]


def source_key(meta, unit):
    source = source_name(meta.get('source'))
    if not source:
        raise ValueError('Metadata source kosong')
    if unit == 'document':
        return (source,)
    try:
        page, chunk = int(meta['page']), int(meta['chunk_index'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Unit chunk membutuhkan source, page, dan chunk_index lengkap') from exc
    if page < 0 or chunk < 0:
        raise ValueError('page/chunk_index tidak boleh negatif')
    return source, page, chunk


def question_key(text):
    return ' '.join(str(text or '').split())


def label_map(items, unit):
    labels = {}
    for item in items:
        question = question_key(item.get('question'))
        specs = item.get('relevant')
        if not question or not isinstance(specs, list) or not specs:
            raise ValueError('Setiap label membutuhkan question dan relevant yang tidak kosong')
        keys = {source_key(spec, unit) for spec in specs}
        if question in labels and labels[question] != keys:
            raise ValueError(f'Label konflik untuk pertanyaan: {question}')
        labels[question] = keys
    return labels


def extract_citations(answer):
    """Mendukung (Sumber 1), [Sumber 1], (Sumber 1, 2), (Sumber 1 dan 2).

    Format lain yang diawali Sumber dicatat malformed, tidak diam-diam dibuang.
    Nomor berulang dihitung satu kali. Daftar sumber otomatis tidak ditambahkan.
    """
    ids, malformed = set(), set()
    for match in CITATION.finditer(answer):
        body = match.group(1).strip()
        normalized = re.sub(r'\bdan\b|&|;', ',', body, flags=re.I)
        if re.fullmatch(r'\d+(?:\s*,\s*\d+)*', normalized):
            ids.update(int(x.strip()) for x in normalized.split(','))
        else:
            malformed.add(match.group(0))
    return ids, sorted(malformed)


def score_sources(row, relevant, unit='chunk'):
    output = {m: None for m in METRICS}
    output.update(question=row.get('question', ''), mode=row.get('mode'), status='pending')
    if row.get('degraded'):
        output['status'] = 'generation_degraded'
        return output
    documents = row.get('context_documents')
    if not isinstance(documents, list):
        output['status'] = 'missing_context_mapping'
        return output
    if not documents and row.get('mode') == 'statis':
        output['status'] = 'missing_context_mapping'
        return output
    try:
        ordered_keys = [source_key(doc.get('metadata', doc), unit) for doc in documents]
    except (ValueError, AttributeError) as exc:
        output.update(status='invalid_context_metadata', error=str(exc))
        return output
    returned = set(ordered_keys)
    ids, malformed = extract_citations(str(row.get('answer') or ''))
    valid_ids = {i for i in ids if 1 <= i <= len(ordered_keys)}
    invalid_ids = sorted(ids - valid_ids)
    cited = {ordered_keys[i - 1] for i in valid_ids}
    invalid_count = len(invalid_ids) + len(malformed)
    total_labels = len(ids) + len(malformed)
    matched = cited & relevant
    # Invalid references penalize citation precision instead of being discarded.
    citation_denominator = len(cited) + invalid_count
    output.update(
        status='ok' if total_labels else 'no_citations',
        context_precision=round(len(returned & relevant) / len(returned), 4) if returned else 0.0,
        context_recall=round(len(returned & relevant) / len(relevant), 4),
        citation_precision=round(len(matched) / citation_denominator, 4) if citation_denominator else 0.0,
        citation_recall=round(len(matched) / len(relevant), 4),
        citation_validity=round(len(valid_ids) / total_labels, 4) if total_labels else None,
        returned_sources=sorted(returned), cited_sources=sorted(cited),
        relevant_sources=sorted(relevant), matched_cited_sources=sorted(matched),
        valid_citation_ids=sorted(valid_ids), invalid_citation_ids=invalid_ids,
        malformed_citations=malformed, citation_count=total_labels,
    )
    return output


def evaluate(results, labels, unit):
    output = []
    for row in results:
        relevant = labels.get(question_key(row.get('question')))
        if relevant is None:
            record = {m: None for m in METRICS}
            record.update(question=row.get('question'), mode=row.get('mode'), status='missing_label')
        else:
            record = score_sources(row, relevant, unit)
        record['no'] = row.get('no', len(output) + 1)
        output.append(record)
    return output


def summaries(rows):
    summary = {}
    for metric in METRICS:
        values = [r[metric] for r in rows if r[metric] is not None]
        summary[metric] = {'mean': round(sum(values)/len(values), 4) if values else None,
                           'count': len(values), 'total': len(rows)}
    return summary


def markdown(report):
    lines = [f"Unit evaluasi: {report['unit']}", '',
             '| No | Context P | Context R | Citation P | Citation R | Validity | Status |',
             '|---|---|---|---|---|---|---|']
    fmt = lambda x: 'N/A' if x is None else str(x)
    for row in report['results']:
        values = ' | '.join(fmt(row[m]) for m in METRICS)
        lines.append(f"| {row['no']} | {values} | {row['status']} |")
    lines += ['', '| Metrik | Rata-rata | Jumlah dinilai |', '|---|---|---|']
    for metric, value in report['summary'].items():
        lines.append(f"| {metric} | {fmt(value['mean'])} | {value['count']}/{value['total']} |")
    lines += ['', 'Precision sitasi menghitung sumber unik; referensi tidak valid ikut menjadi penyebut.',
              'Tanpa sitasi: precision/recall sitasi = 0, validity = N/A.',
              'Konteks akhir bukan ranking retrieval. Tidak dihitung MRR.',
              'Metrik ini menilai kecocokan label, bukan dukungan fakta terhadap setiap sitasi.',
              'Self-correction dinilai setelah penyuntingan sitasi oleh pipeline; ini evaluasi keluaran akhir.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hasil', type=Path, required=True, help='Hasil JSON evaluasi jawaban.')
    parser.add_argument('--label', type=Path, default=Path('data_evaluasi/soal_retrieval_auto.json'))
    parser.add_argument('--unit', choices=['chunk', 'document'], default='chunk')
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    args = parser.parse_args()
    payload = json.loads(args.hasil.read_text(encoding='utf-8-sig'))
    results = payload.get('results') if isinstance(payload, dict) else payload
    if not isinstance(results, list) or not results:
        parser.error('File hasil harus berisi daftar results yang tidak kosong.')
    try:
        labels = label_map(json.loads(args.label.read_text(encoding='utf-8-sig')), args.unit)
    except ValueError as exc:
        parser.error(str(exc))
    rows = evaluate(results, labels, args.unit)
    report = {'unit': args.unit, 'input': str(args.hasil), 'labels': str(args.label),
              'input_failures': payload.get('failures', []) if isinstance(payload, dict) else [],
              'summary': summaries(rows), 'results': rows}
    text = markdown(report)
    print(text)
    if args.output_json:
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.output_md:
        args.output_md.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
