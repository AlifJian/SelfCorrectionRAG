"""Ekstraksi teks PDF: OCR adaptif (per halaman / per region gambar).

Modul ini tidak tahu apa-apa soal vector store maupun LLM. Masukannya berkas
PDF, keluarannya `Document` per halaman dengan metadata `source` dan `page`
(1-based). Cache OCR dan estimasi durasi memakai primitif dari `indexing`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from indexing import OcrCache, format_duration
from rag_config import (
    IMAGE_PAGE_SKIP_RATIO,
    OCR_SECONDS_PER_PAGE,
    PAGE_AREA_REF,
    TEXT_LAYER_TRUST_CHARS,
)


@dataclass(frozen=True)
class OcrTask:
    """Satu pekerjaan OCR: seluruh halaman, atau satu potongan gambar di halaman itu."""

    page: int
    part: str = ""  # "" = seluruh halaman, "i0"/"i1" = potongan gambar ke-0/1
    clip: tuple[float, float, float, float] | None = None

    @property
    def token(self) -> str:
        """Kunci unik pekerjaan ini di dalam hasil OCR."""
        return f"{self.page}:{self.part}" if self.part else f"{self.page}"


@dataclass(frozen=True)
class ImageRegion:
    """Gambar yang cukup besar di sebuah halaman, beserta rasio luasnya."""

    clip: tuple[float, float, float, float]
    coverage: float


def estimate_ocr_seconds(area_points: float) -> float:
    """Perkiraan durasi OCR dari luas area (dalam poin persegi).

    OCR pada CPU biayanya mengikuti banyaknya baris teks, bukan jumlah piksel,
    jadi luas area hanya dipakai sebagai pendekatan kasar. Referensinya satu
    halaman A4 = ~31 detik.
    """
    if area_points <= 0:
        return 0.0
    return area_points / PAGE_AREA_REF * OCR_SECONDS_PER_PAGE


def _run_ocr_tasks(
    file_path: Path,
    tasks: Sequence[OcrTask],
    *,
    dpi: int,
    cache: OcrCache | None,
    content_hash: str | None,
    use_cache: bool,
    log: Callable[[str], None],
) -> dict[str, str]:
    """Jalankan OCR untuk sekumpulan tugas, memakai cache bila diminta.

    Satu tugas bisa berupa seluruh halaman atau satu potongan gambar di
    halaman tersebut. Kuncinya adalah ``OcrTask.token``. Pekerjaan yang
    hasilnya sudah ada di cache tidak diulang.
    """
    import fitz  # PyMuPDF
    from rapidocr_onnxruntime import RapidOCR

    results: dict[str, str] = {}
    # Semua tugas wajib dikerjakan secara default. Daftar ini hanya
    # dipersempit kalau memang ada cache yang bisa dipakai.
    pending: list[OcrTask] = list(tasks)
    cached_count = 0

    if use_cache and cache is not None and content_hash:
        pending = []
        for task in tasks:
            text = cache.get_page(content_hash, dpi, task.page, task.part)
            if text is None:
                pending.append(task)
            else:
                results[task.token] = text
                cached_count += 1
        if cached_count:
            log(f"    {cached_count} hasil OCR diambil dari cache.")

    if not pending:
        if cached_count:
            log("    Semua OCR yang dibutuhkan sudah ada di cache.")
        return results

    started_at = time.perf_counter()
    with fitz.open(str(file_path)) as pdf:
        pages = {number: page for number, page in enumerate(pdf, start=1)}

        def area_of(task: OcrTask) -> float:
            if task.clip is not None:
                width = max(task.clip[2] - task.clip[0], 0.0)
                height = max(task.clip[3] - task.clip[1], 0.0)
                return width * height
            page = pages.get(task.page)
            return abs(page.rect.get_area()) if page else PAGE_AREA_REF

        estimate = sum(estimate_ocr_seconds(area_of(task)) for task in pending)
        potongan = any(task.clip is not None for task in pending)
        log(
            f"    Menjalankan OCR {len(pending)} "
            f"{'potongan gambar' if potongan else 'halaman'} (dpi={dpi}); "
            f"perkiraan {format_duration(estimate)}."
        )

        ocr = RapidOCR()
        for done, task in enumerate(pending, start=1):
            page = pages.get(task.page)
            if page is None:
                results[task.token] = ""
                continue
            if task.clip is not None:
                pix = page.get_pixmap(dpi=dpi, clip=fitz.Rect(task.clip))
            else:
                pix = page.get_pixmap(dpi=dpi)
            detected, _ = ocr(pix.tobytes("png"))  # [box, teks, skor]
            text = "\n".join(line[1] for line in detected) if detected else ""
            results[task.token] = text
            if use_cache and cache is not None and content_hash:
                cache.put_page(content_hash, dpi, task.page, text, task.part)
            if done % 5 == 0 or done == len(pending):
                elapsed = time.perf_counter() - started_at
                log(
                    f"      {done}/{len(pending)} selesai "
                    f"({elapsed / done:.1f} detik/bagian, sisa "
                    f"{format_duration(elapsed / done * (len(pending) - done))})"
                )
    return results


def detect_image_regions(
    file_path: Path,
    *,
    min_area_ratio: float = 0.15,
) -> dict[int, list[ImageRegion]]:
    """Cari gambar berukuran signifikan pada setiap halaman PDF.

    Dipakai untuk halaman yang **punya lapisan teks tetapi sebagian isinya
    berupa gambar**. Pada PDF seperti itu PyPDFLoader hanya mengambil teksnya,
    sedangkan isi tabel/grafik/screenshot yang tertanam sebagai gambar hilang
    tanpa jejak. Fungsi ini menentukan gambar mana yang perlu dibaca OCR.

    Gambar kecil (logo, garis dekoratif, ikon) dilewati supaya OCR tidak
    membengkak tanpa manfaat. ``min_area_ratio`` adalah rasio luas gambar
    terhadap luas halaman, dan nilai 0 mematikan fitur ini.
    """
    if min_area_ratio <= 0:
        return {}

    import fitz  # PyMuPDF

    regions: dict[int, list[ImageRegion]] = {}
    with fitz.open(str(file_path)) as pdf:
        for number, page in enumerate(pdf, start=1):
            page_area = abs(page.rect.get_area()) or 1.0
            found: list[ImageRegion] = []
            for info in page.get_image_info():
                rect = fitz.Rect(info["bbox"])
                coverage = abs(rect.get_area()) / page_area
                if coverage >= min_area_ratio:
                    found.append(
                        ImageRegion(
                            clip=(
                                round(rect.x0, 1),
                                round(rect.y0, 1),
                                round(rect.x1, 1),
                                round(rect.y1, 1),
                            ),
                            coverage=coverage,
                        )
                    )
            if found:
                regions[number] = found
    return regions


def ocr_page_images(
    file_path: Path,
    regions: dict[int, list[tuple[float, float, float, float]]],
    *,
    dpi: int = 200,
    cache: OcrCache | None = None,
    content_hash: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[int, str]:
    """OCR hanya potongan gambar tertentu pada tiap halaman.

    Mengembalikan ``{nomor_halaman: teks_hasil_ocr}``. Hanya area gambar yang
    dirender, jadi halaman yang teksnya sudah ada tidak dibaca ulang.
    """
    tasks = [
        OcrTask(page=page, part=f"i{index}", clip=clip)
        for page in sorted(regions)
        for index, clip in enumerate(regions[page])
    ]
    if not tasks:
        return {}

    results = _run_ocr_tasks(
        file_path,
        tasks,
        dpi=dpi,
        cache=cache,
        content_hash=content_hash,
        use_cache=True,
        log=log,
    )

    merged: dict[int, str] = {}
    for page in sorted(regions):
        parts = [
            results.get(OcrTask(page=page, part=f"i{index}").token, "")
            for index in range(len(regions[page]))
        ]
        text = "\n".join(part for part in parts if part.strip())
        if text.strip():
            merged[page] = text
    return merged


def merge_page_text(text_layer: str, image_text: str) -> str:
    """Gabungkan teks lapisan PDF dengan hasil OCR potongan gambarnya.

    Baris hasil OCR yang isinya sudah ada di lapisan teks dibuang supaya tidak
    terjadi duplikasi (misalnya judul tabel yang ikut terbaca ulang).
    """
    normalized_layer = " ".join(text_layer.lower().split())
    keep: list[str] = []
    seen: set[str] = set()
    for line in image_text.splitlines():
        key = " ".join(line.lower().split())
        if len(key) < 4 or key in seen or key in normalized_layer:
            continue
        seen.add(key)
        keep.append(line.strip())
    if not keep:
        return text_layer
    return text_layer.rstrip() + "\n\n" + "\n".join(keep)


def ocr_pdf(
    file_path: Path,
    *,
    dpi: int = 200,
    cache: OcrCache | None = None,
    content_hash: str | None = None,
    pages_to_ocr: Iterable[int] | None = None,
    log: Callable[[str], None] = print,
) -> list[Document]:
    """OCR untuk PDF per halaman (hasil scan).

    Menggunakan PyMuPDF untuk merender tiap halaman menjadi gambar,
    lalu RapidOCR (ONNX) untuk mengekstrak teks. Impor pustaka dilakukan
    lazy agar tidak membebani proses yang tidak membutuhkan OCR.

    Hasil tiap halaman disimpan ke cache sehingga run yang terhenti di
    tengah jalan tidak mengulang OCR dari nol. OCR adalah tahap paling
    mahal di seluruh pipeline (terukur ~31 detik/halaman di CPU), jadi
    jangan hapus folder cache kecuali memang ingin mengulang dari awal.

    ``pages_to_ocr`` (1-based) membatasi OCR pada halaman tertentu saja. Ini
    dipakai untuk PDF campuran: halaman yang sudah punya lapisan teks tidak
    perlu di-OCR lagi. Kalau ``None``, semua halaman di-OCR dan hasilnya
    disimpan sebagai satu kesatuan di cache.
    """
    full = pages_to_ocr is None
    if full and cache is not None and content_hash:
        cached = cache.get(content_hash, dpi)
        if cached is not None and any(text.strip() for text in cached):
            log(f"    OCR diambil dari cache: {len(cached)} halaman (dpi={dpi}).")
            return [
                Document(
                    page_content=text,
                    metadata={"source": str(file_path), "page": i},
                )
                for i, text in enumerate(cached, start=1)
            ]
        if cached is not None:
            # Hasil OCR seluruh dokumen yang kosong hampir selalu berarti
            # kegagalan, bukan kenyataan. Lebih baik diulang daripada
            # diam-diam menghasilkan file tanpa isi.
            log(
                "    [!] Cache OCR file ini kosong seluruhnya "
                f"({len(cached)} halaman); OCR dijalankan ulang."
            )

    import fitz  # PyMuPDF

    with fitz.open(str(file_path)) as pdf:
        total_pages = pdf.page_count

    if full:
        target = list(range(1, total_pages + 1))
    else:
        target = sorted({int(page) for page in pages_to_ocr if 1 <= int(page) <= total_pages})

    tasks = [OcrTask(page=page) for page in target]
    results = _run_ocr_tasks(
        file_path,
        tasks,
        dpi=dpi,
        cache=cache,
        content_hash=content_hash,
        # Pada mode "full" hasilnya disimpan sebagai satu kesatuan per file,
        # jadi cache per halaman tidak dipakai.
        use_cache=not full,
        log=log,
    )

    if full:
        page_texts = [results.get(str(page), "") for page in range(1, total_pages + 1)]
        if cache is not None and content_hash:
            cache.put(content_hash, dpi, page_texts)
            log(f"    Hasil OCR disimpan ke cache ({len(page_texts)} halaman).")
        return [
            Document(page_content=text, metadata={"source": str(file_path), "page": page})
            for page, text in enumerate(page_texts, start=1)
        ]

    return [
        Document(
            page_content=results.get(str(page), ""),
            metadata={"source": str(file_path), "page": page},
        )
        for page in target
    ]


def load_file_by_page(
    file_path: Path,
    *,
    ocr_dpi: int = 200,
    ocr_image_min_area: float = 0.15,
    ocr_cache: OcrCache | None = None,
    content_hash: str | None = None,
    log: Callable[[str], None] = print,
) -> list[Document]:
    """Memuat satu file menjadi unit-unit per halaman.

    - PDF: setiap halaman menjadi satu dokumen (metadata 'page' 1-based).
      Teks diambil dari lapisan PDF bila ada. Halaman yang tidak punya teks
      (hasil scan) dan gambar berukuran signifikan di halaman berteks
      (tabel/grafik/screenshot yang tertanam sebagai gambar) dibaca lewat OCR.
    - TXT/MD: seluruh isi file menjadi satu dokumen dengan page = 1.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        documents = PyPDFLoader(str(file_path)).load()
        for doc in documents:
            # PyPDFLoader memakai nomor halaman 0-based -> ubah jadi 1-based
            doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1

        blank = [
            int(doc.metadata["page"]) for doc in documents if not doc.page_content.strip()
        ]
        if blank and len(blank) == len(documents):
            log(f"    PDF tanpa lapisan teks ({file_path.name}) -> menjalankan OCR.")
            documents = ocr_pdf(
                file_path,
                dpi=ocr_dpi,
                cache=ocr_cache,
                content_hash=content_hash,
                log=log,
            )
        elif blank:
            # PDF campuran (sebagian hasil scan): hanya halaman kosong yang di-OCR,
            # halaman yang sudah punya teks dipakai apa adanya.
            log(
                f"    {len(blank)} dari {len(documents)} halaman tanpa teks "
                f"({file_path.name}) -> OCR hanya halaman tersebut."
            )
            recovered = {
                int(doc.metadata["page"]): doc.page_content
                for doc in ocr_pdf(
                    file_path,
                    dpi=ocr_dpi,
                    cache=ocr_cache,
                    content_hash=content_hash,
                    pages_to_ocr=blank,
                    log=log,
                )
            }
            for doc in documents:
                text = recovered.get(int(doc.metadata["page"]))
                if text:
                    doc.page_content = text

        text_by_page = {int(doc.metadata["page"]): doc.page_content for doc in documents}
        selected: dict[int, list[tuple[float, float, float, float]]] = {}
        skipped_pages = 0
        for page_number, found in detect_image_regions(
            file_path, min_area_ratio=ocr_image_min_area
        ).items():
            if page_number not in text_by_page or not text_by_page[page_number].strip():
                continue  # halaman kosong sudah ditangani lewat OCR seluruh halaman
            if (
                any(item.coverage >= IMAGE_PAGE_SKIP_RATIO for item in found)
                and len(text_by_page[page_number].strip()) >= TEXT_LAYER_TRUST_CHARS
            ):
                # Kemungkinan besar PDF "searchable": teksnya sudah hasil OCR
                # dari gambar itu sendiri.
                skipped_pages += 1
                continue
            selected[page_number] = [item.clip for item in found]

        if skipped_pages:
            log(
                f"    {skipped_pages} halaman dilewati OCR gambar karena "
                f"lapisan teksnya sudah lengkap ({file_path.name})."
            )

        if selected:
            total_region = sum(len(clips) for clips in selected.values())
            log(
                f"    {total_region} gambar berukuran besar pada {len(selected)} "
                f"halaman berteks ({file_path.name}) -> OCR potongan gambar itu."
            )
            from_image = ocr_page_images(
                file_path,
                selected,
                dpi=ocr_dpi,
                cache=ocr_cache,
                content_hash=content_hash,
                log=log,
            )
            for doc in documents:
                extra = from_image.get(int(doc.metadata["page"]))
                if extra:
                    doc.page_content = merge_page_text(doc.page_content, extra)
        return documents

    if suffix in (".txt", ".md"):
        content = file_path.read_text(encoding="utf-8")
        return [
            Document(
                page_content=content,
                metadata={"source": str(file_path), "page": 1},
            )
        ]

    raise ValueError(
        f"Tipe file tidak didukung: {suffix}. Gunakan .txt, .md, atau .pdf."
    )
