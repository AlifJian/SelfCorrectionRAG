"""Dukungan proses indeks berskala besar: cache OCR, checkpoint, dan resume.

Tiga masalah yang diselesaikan modul ini, semuanya muncul begitu korpus
membesar (ratusan dokumen scan, ribuan halaman):

1. **OCR mahal** (praktis ~31 detik/halaman di CPU). Hasil OCR disimpan ke
   disk per (isi file, dpi) sehingga run yang terhenti tidak perlu mengulang
   OCR dari nol.
2. **Tidak ada penanda sampai mana**. Sebuah file state JSON mencatat tiap
   file: sudah selesai atau baru sebagian, dan sampai chunk ke berapa.
   Diperbarui setelah SETIAP batch, ditulis secara atomik.
3. **Tidak tahan error API**. Setiap request dibungkus retry dengan backoff.
   Kalau kuota harian API habis, proses berhenti dengan rapi (bukan crash)
   dan bisa dilanjutkan kapan saja dengan menjalankan perintah yang sama.

Idempotensi: chunk diberi ID deterministik (fingerprint file + halaman +
urutan chunk) dan Chroma menulisnya dengan ``upsert``. Menjalankan ulang
batch yang sama tidak akan menggandakan data.

Modul ini sengaja **tidak** mengimpor ``rag_self_correction`` agar tidak
terjadi impor melingkar.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from langchain_core.documents import Document


DEFAULT_OCR_CACHE_DIR = Path("storage/ocr_cache")
DEFAULT_STATE_FILE = Path("storage/index_state.json")
STATE_VERSION = 1

# Versi cara ekstraksi teks. Naikkan angka ini setiap kali logika ekstraksi
# berubah (misalnya OCR potongan gambar mulai dijalankan) supaya indeks lama
# tidak dianggap selesai padahal isinya belum lengkap.
#
# "3": model embedding ikut dihitung sebagai identitas indeks. Vektor dari
# model berbeda tidak sebanding (dimensi/ruang vektornya beda), jadi indeks
# lama WAJIB dianggap basi begitu model embedding diganti.
FINGERPRINT_VERSION = "3"

# Penanda error yang berasal dari gangguan layanan sementara (kuota habis,
# server penuh, timeout). Dipakai untuk memutuskan apakah embedding dihentikan
# dengan label "kuota habis" atau "gangguan sementara", supaya run bisa
# dilanjutkan dari checkpoint tanpa salah diagnosa.
_QUOTA_MARKERS = (
    "429",
    "503",
    "resource_exhausted",
    "resource has been exhausted",
    "quota",
    "rate limit",
    "ratelimit",
    "too many requests",
    "exceeded your current quota",
    "unavailable",
    "overloaded",
    "servererror",
    "internal server error",
    "deadline exceeded",
    "deadline_exceeded",
    "timeout",
    "timed out",
)


class EmbeddingStopped(RuntimeError):
    """Embedding dihentikan; checkpoint sudah tersimpan dan run bisa dilanjutkan."""


class QuotaExhausted(EmbeddingStopped):
    """Kuota/limit API habis; sisa pekerjaan dilanjutkan di run berikutnya."""


def is_quota_error(exc: BaseException) -> bool:
    """Perkirakan apakah exception berasal dari limit/kuota API."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _QUOTA_MARKERS)


def format_duration(seconds: float) -> str:
    """Ubah detik menjadi teks durasi yang enak dibaca (tanpa karakter non-ASCII)."""
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.0f} detik"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{minutes:.1f} menit"
    hours = seconds / 3600.0
    if hours < 48:
        return f"{hours:.1f} jam"
    return f"{hours / 24.0:.1f} hari"


def compute_file_hash(path: Path, block_size: int = 1 << 20) -> str:
    """Hash isi file (sha256, dibaca per blok agar hemat memori)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_key(path: Path, base: Path) -> str:
    """Kunci state yang portabel: path relatif terhadap folder sumber (posix)."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def model_slug(model: str) -> str:
    """Nama folder yang aman dari id model embedding.

    ``models/gemini-embedding-2`` -> ``gemini-embedding-2``. Dipakai untuk
    memberi setiap model embedding folder vector store sendiri, sehingga
    vektor dari model berbeda tidak pernah tercampur dalam satu collection.
    """
    name = str(model).rsplit("/", 1)[-1].strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._").lower()
    return slug or "model"


def build_fingerprint(
    content_hash: str,
    chunk_size: int,
    chunk_overlap: int,
    ocr_dpi: int,
    source_key: str = "",
    version: str = FINGERPRINT_VERSION,
    embedding_model: str = "",
) -> str:
    """Fingerprint indeks = identitas file + isi + parameter chunking + dpi OCR.

    Kalau salah satu parameter berubah, fingerprint berubah, sehingga chunk
    lama dianggap basi dan diganti (bukan menumpuk jadi duplikat).

    ``source_key`` (path relatif terhadap folder sumber) ikut dihitung supaya
    dua file berbeda yang isinya sama persis tidak menghasilkan ID chunk yang
    bertabrakan.

    ``version`` dinaikkan setiap kali cara ekstraksi teks berubah (misalnya
    OCR potongan gambar mulai dijalankan). Tanpa itu, indeks lama akan terus
    dianggap selesai walau isinya sudah tidak lengkap lagi.

    ``embedding_model`` ikut dihitung karena vektor dari model berbeda tidak
    sebanding. Tanpa ini, berkas yang sudah selesai diindeks oleh model A akan
    dianggap selesai juga oleh model B, sehingga indeks model B kosong tanpa
    peringatan apa pun.
    """
    raw = (
        f"{source_key}|{content_hash}|{chunk_size}|{chunk_overlap}"
        f"|{ocr_dpi}|{version}|{embedding_model}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def chunk_id(fingerprint: str, page: int, chunk_index: int) -> str:
    """ID deterministik sebuah chunk, dipakai agar penulisan ulang idempoten."""
    return f"{fingerprint[:16]}-p{page}-c{chunk_index}"


class OcrCache:
    """Cache hasil OCR per (hash isi file, dpi) di folder ``storage/ocr_cache``."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.hits = 0
        self.misses = 0

    def _path(self, content_hash: str, dpi: int) -> Path:
        return self.cache_dir / f"{content_hash[:24]}-dpi{dpi}.json"

    def get(self, content_hash: str, dpi: int) -> list[str] | None:
        path = self._path(content_hash, dpi)
        if not path.exists():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            pages = payload["pages"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            self.misses += 1
            return None
        if not isinstance(pages, list):
            self.misses += 1
            return None
        self.hits += 1
        return [str(page) for page in pages]

    def put(self, content_hash: str, dpi: int, pages: Sequence[str]) -> None:
        path = self._path(content_hash, dpi)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "dpi": dpi, "pages": list(pages)}
        self._write(path, payload)

    # -- cache per halaman ----------------------------------------------
    # Dipakai untuk PDF campuran: sebagian halaman punya lapisan teks, sebagian
    # hasil scan. Hanya halaman kosong yang perlu di-OCR, dan hasilnya
    # disimpan per halaman supaya resume tidak mengulang OCR dari awal.
    # ``part`` memisahkan OCR seluruh halaman ("") dari OCR potongan gambar
    # pada halaman itu ("i0", "i1", ...).
    def _page_path(self, content_hash: str, dpi: int, page: int, part: str = "") -> Path:
        suffix = f"-{part}" if part else ""
        return self.cache_dir / f"{content_hash[:24]}-dpi{dpi}-p{page}{suffix}.json"

    def get_page(
        self, content_hash: str, dpi: int, page: int, part: str = ""
    ) -> str | None:
        path = self._page_path(content_hash, dpi, page, part)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            text = payload["text"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            return None
        if not isinstance(text, str):
            return None
        self.hits += 1
        return text

    def put_page(
        self, content_hash: str, dpi: int, page: int, text: str, part: str = ""
    ) -> None:
        path = self._page_path(content_hash, dpi, page, part)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write(
            path,
            {"version": 1, "dpi": dpi, "page": page, "part": part, "text": text},
        )

    def _write(self, path: Path, payload: dict) -> None:
        tmp = path.parent / (path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)


@dataclass
class FileRecord:
    """Catatan checkpoint untuk satu file sumber."""

    content_hash: str = ""
    fingerprint: str = ""
    source: str = ""
    pages: int = 0
    chunks: int = 0
    embedded: int = 0
    status: str = "partial"  # "partial" | "done" | "failed"
    error: str = ""
    updated_at: str = ""

    @property
    def done(self) -> bool:
        return self.status == "done" and self.chunks > 0 and self.embedded >= self.chunks


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class IndexState:
    """File checkpoint ``storage/index_state.json``.

    Isinya: untuk tiap file sumber, fingerprint-nya, jumlah chunk, dan sudah
    berapa chunk yang benar-benar tersimpan. Ditulis atomik (tmp + replace)
    supaya file tidak rusak walau proses dimatikan paksa.
    """

    def __init__(self, path: Path = DEFAULT_STATE_FILE):
        self.path = Path(path)
        self.files: dict[str, FileRecord] = {}
        self.load()

    # -- baca / tulis ---------------------------------------------------
    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            raw_files = payload.get("files") or {}
        except (OSError, json.JSONDecodeError):
            print(f"[!] file checkpoint rusak dan diabaikan: {self.path}")
            return
        for key, raw in raw_files.items():
            try:
                self.files[key] = FileRecord(**raw)
            except TypeError:
                continue

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": STATE_VERSION,
            "updated_at": _now(),
            "files": {key: asdict(record) for key, record in self.files.items()},
        }
        tmp = self.path.parent / (self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(tmp, self.path)

    # -- query ----------------------------------------------------------
    def get(self, key: str) -> FileRecord | None:
        return self.files.get(key)

    def is_done(self, key: str, fingerprint: str) -> bool:
        record = self.files.get(key)
        return bool(record and record.fingerprint == fingerprint and record.done)

    def resume_offset(self, key: str, fingerprint: str) -> int:
        """Jumlah chunk yang sudah tersimpan untuk file ini (0 kalau mulai baru)."""
        record = self.files.get(key)
        if record is None or record.fingerprint != fingerprint:
            return 0
        return max(0, int(record.embedded))

    def completed_files(self) -> int:
        return sum(1 for record in self.files.values() if record.done)

    # -- mutasi ---------------------------------------------------------
    def start(
        self,
        key: str,
        *,
        content_hash: str,
        fingerprint: str,
        source: str,
        pages: int,
        chunks: int,
        embedded: int = 0,
    ) -> FileRecord:
        embedded = max(0, min(int(embedded), chunks))
        record = FileRecord(
            content_hash=content_hash,
            fingerprint=fingerprint,
            source=source,
            pages=pages,
            chunks=chunks,
            embedded=embedded,
            status="done" if chunks and embedded >= chunks else "partial",
            updated_at=_now(),
        )
        self.files[key] = record
        self.save()
        return record

    def advance(self, key: str, embedded: int) -> FileRecord:
        record = self.files[key]
        record.embedded = embedded
        record.status = "done" if embedded >= record.chunks else "partial"
        record.updated_at = _now()
        self.save()
        return record

    def forget(self, key: str) -> None:
        if key in self.files:
            del self.files[key]
            self.save()

    def mark_error(self, key: str, message: str) -> None:
        """Catat kegagalan satu file agar terlihat, tanpa menandainya selesai.

        Status ``failed`` sengaja TIDAK dianggap selesai, sehingga file yang
        gagal akan dicoba lagi pada run berikutnya, sementara file lain tetap
        bisa dilanjutkan.
        """
        record = self.files.get(key)
        if record is None:
            record = FileRecord(source=str(key))
            self.files[key] = record
        record.status = "failed"
        record.error = message
        record.updated_at = _now()
        self.save()


def embed_chunks_with_checkpoint(
    vector_store,
    chunks: Sequence[Document],
    ids: Sequence[str],
    *,
    batch_size: int = 40,
    request_delay: float = 600.0,
    max_retries: int = 4,
    retry_base_delay: float = 5.0,
    retry_max_delay: float = 120.0,
    start_at: int = 0,
    on_checkpoint: Callable[[int], None] | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Kirim chunk ke vector store secara bertahap, tahan error, bisa dilanjutkan.

    Alur satu request:

    1. Kirim satu batch (``batch_size`` chunk). Satu batch = satu request HTTP
       karena ``GoogleGenerativeAIEmbeddings`` membatching sendiri.
    2. Kalau gagal, coba lagi dengan backoff 5s, 10s, 20s, ... sampai
       ``max_retries``. Kalau masih gagal dan errornya soal kuota, hentikan
       run dengan rapi lewat :class:`QuotaExhausted` (checkpoint sudah aman).
    3. Setelah sukses, panggil ``on_checkpoint(jumlah_terkirim)`` supaya
       progres tercatat ke disk SEBELUM menunggu jeda panjang.
    4. Jeda ``request_delay`` detik sebelum request berikutnya.

    Mengembalikan jumlah chunk yang sudah tersimpan (termasuk ``start_at``).
    """
    total = len(chunks)
    if total == 0:
        return 0
    if start_at >= total:
        return total
    start_at = max(0, start_at)

    total_requests = math.ceil(total / batch_size)
    latencies: list[float] = []

    log(
        f"Embedding {total} chunk dalam {total_requests} request API "
        f"(maks {batch_size} chunk per request, jeda {format_duration(request_delay)} "
        "antar request)."
    )
    if start_at:
        log(f"Melanjutkan dari chunk ke-{start_at + 1} sesuai checkpoint terakhir.")

    for start in range(start_at, total, batch_size):
        batch = list(chunks[start : start + batch_size])
        batch_ids = list(ids[start : start + batch_size])

        attempt = 0
        while True:
            started_at = time.perf_counter()
            try:
                vector_store.add_documents(batch, ids=batch_ids)
                latencies.append(time.perf_counter() - started_at)
                break
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:  # noqa: BLE001 - klasifikasi error manual
                attempt += 1
                short = str(exc).replace("\n", " ")[:180]
                if attempt > max_retries:
                    resume_hint = (
                        "Jalankan perintah yang sama untuk melanjutkan; "
                        "pekerjaan yang sudah selesai tidak diulang."
                    )
                    if is_quota_error(exc):
                        raise QuotaExhausted(
                            f"Limit/kuota API habis setelah {attempt} percobaan "
                            f"({type(exc).__name__}): {short}\n{resume_hint}"
                        ) from exc
                    raise EmbeddingStopped(
                        f"Pengiriman ke API gagal setelah {attempt} percobaan "
                        f"({type(exc).__name__}): {short}\n{resume_hint}"
                    ) from exc
                wait = min(retry_base_delay * (2 ** (attempt - 1)), retry_max_delay)
                log(
                    f"  [!] percobaan {attempt}/{max_retries} gagal "
                    f"({type(exc).__name__}): {short}"
                )
                log(f"      tunggu {wait:.0f} detik lalu ulangi batch ini...")
                time.sleep(wait)

        done = min(start + batch_size, total)
        if on_checkpoint is not None:
            on_checkpoint(done)

        completed = min(math.ceil(done / batch_size), total_requests)
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        remaining = total - done
        line = (
            f"  [{completed}/{total_requests}] {done}/{total} chunk tersimpan "
            f"(rata-rata {avg_latency:.1f} detik/request)"
        )
        if remaining:
            requests_left = math.ceil(remaining / batch_size)
            eta = requests_left * (request_delay + avg_latency)
            line += f" | sisa {requests_left} request, perkiraan {format_duration(eta)}"
        log(line)

        if remaining and request_delay > 0:
            log(
                f"      jeda {format_duration(request_delay)} "
                "(Ctrl+C aman: progres sudah tersimpan)"
            )
            time.sleep(request_delay)

    return total


def delete_source_chunks(vector_store, source: str, log: Callable[[str], None] = print) -> None:
    """Hapus semua chunk lama milik satu file (dipakai saat file berubah)."""
    if not source:
        return
    try:
        vector_store.delete(where={"source": source})
    except Exception as exc:  # noqa: BLE001 - penghapusan bersifat best-effort
        log(f"  [!] gagal menghapus chunk lama '{source}': {exc}")
        return
    log(f"  [i] chunk lama untuk '{Path(source).name}' dibersihkan.")
