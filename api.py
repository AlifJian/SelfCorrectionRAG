"""API FastAPI untuk RAG self-correction dengan metode indexing per halaman.

Menjalankan server (development):
    uvicorn api:app --reload

Dokumentasi interaktif otomatis:
    http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import quote, unquote

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag_self_correction import (
    DEFAULT_EMBEDDING_MODEL,
    RagSettings,
    answer_with_self_correction,
    index_uploaded_file,
    load_documents_by_page,
    load_vector_store,
    recreate_vector_store,
    require_api_key,
    resolve_vector_dir,
)
from llm_retry import LlmUnavailable, describe_failure, retry_after_seconds

load_dotenv()
require_api_key()

# Folder proyek backend (Percobaan-RAG). Dipakai agar path relatif seperti
# "data/source" selalu merujuk ke folder ini meskipun uvicorn dijalankan dari
# direktori lain (mis. lewat --app-dir dari folder Chatbot).
PROJECT_DIR = Path(__file__).resolve().parent

def _env_optional_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else None


def _env_optional_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


settings = RagSettings(
    source_dir=PROJECT_DIR / "data" / "source",
    vector_dir=PROJECT_DIR / "storage" / "chroma",
    # Model embedding menentukan folder vector store yang dipakai
    # (storage/chroma/<slug-model>). Ganti lewat env GOOGLE_EMBEDDING_MODEL.
    embedding_model=os.getenv("GOOGLE_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    model_name=os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite"),
    # Sampling generasi. Dibaca dari env supaya bisa diubah tanpa menyunting
    # kode; ingat `settings` dibangun sekali saat modul diimpor, jadi server
    # yang sudah berjalan tetap memakai nilai lama sampai di-restart.
    temperature=float(os.getenv("GOOGLE_TEMPERATURE", RagSettings().temperature)),
    top_p=_env_optional_float("GOOGLE_TOP_P"),
    top_k=_env_optional_int("GOOGLE_TOP_K"),
    # Penilai metrik dipisah dari generasi: gate CR/F harus stabil, jadi
    # temperature-nya default 0.0.
    metric_temperature=float(
        os.getenv("METRIC_TEMPERATURE", RagSettings().metric_temperature)
    ),
    # Gate Context Relevance: lantai absolut jumlah kalimat krusial DAN
    # lantai relatif CR = |S_ext|/|S|. Env rasio dibiarkan kosong = nonaktif,
    # agar perilaku default sama dengan CLI.
    context_relevance_min_sentences=int(
        os.getenv("CONTEXT_RELEVANCE_MIN_SENTENCES") or 1
    ),
    context_relevance_min_ratio=_env_optional_float(
        "CONTEXT_RELEVANCE_MIN_RATIO"
    )
    or 0.0,
    faithfulness_threshold=float(
        os.getenv("FAITHFULNESS_THRESHOLD", RagSettings().faithfulness_threshold)
    ),
)


def _source_relative(source: str | None) -> str:
    """Ubah metadata ``source`` menjadi path relatif POSIX terhadap data/source.

    Metadata Chroma menyimpan ``source`` sebagai path Windows
    (``data\\source\\Kategori\\berkas.pdf``), padahal URL hanya mengenal garis
    miring dan mount ``/files`` me-resolve path relatif dari ``data/source``.
    Tanpa normalisasi ini, tautan yang dibentuk frontend selalu 404.
    """
    if not source:
        return ""
    parts = Path(str(source).replace("\\", "/")).parts
    if "source" in parts:
        # Potong semua segmen sebelum folder "source" (termasuk "data").
        cut = len(parts) - parts[::-1].index("source")
        relative = "/".join(parts[cut:])
        if relative:
            return relative
    return Path(str(source)).name


def _file_url(relative: str) -> str:
    """Tautan statis siap pakai untuk dokumen di ``data/source``.

    Spasi dan karakter non-ASCII di-encode, sedangkan garis miring dibiarkan
    agar subfolder tetap terbaca. Contoh: ``/files/2%20-%20Peraturan/x.pdf``.
    """
    if not relative:
        return ""
    return "/files/" + quote(relative, safe="/")


_PAGE_COUNT_CACHE: dict[tuple[str, int, int], int | None] = {}


def _page_count(path: Path) -> int | None:
    """Jumlah halaman PDF, di-cache per (path, mtime, size).

    Membuka 334 PDF butuh ~9 detik; frontend memanggil endpoint ini setiap
    memuat daftar dokumen, jadi hasilnya di-cache sampai file berubah.
    """
    if path.suffix.lower() != ".pdf":
        return None
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key in _PAGE_COUNT_CACHE:
        return _PAGE_COUNT_CACHE[key]
    try:
        from pypdf import PdfReader

        value: int | None = len(PdfReader(str(path)).pages)
    except Exception:  # noqa: BLE001
        value = None
    _PAGE_COUNT_CACHE[key] = value
    return value


# ── Penyajian berkas sumber (/files) ──────────────────────────
# Daftar frontend bisa berasal dari versi lama, sehingga tautan yang dikirim
# berbentuk "/files/<nama file>" saja (tanpa subfolder kategori) atau masih
# membawa prefiks "data/source". Keduanya dulu dijawab 404 oleh StaticFiles
# karena mount hanya me-resolve path persis. Route di bawah menormalkan bentuk
# itu dan mencocokkan ulang lewat nama berkas.
_SOURCE_NAME_INDEX: dict[str, list[str]] = {}
_SOURCE_NAME_INDEX_ROOT: str | None = None


def _source_name_index(stale: bool = False) -> dict[str, list[str]]:
    """Peta ``nama berkas (lowercase) -> [path relatif POSIX]``.

    Dibangun sekali lalu dipakai ulang; dipanggil ulang hanya bila ada berkas
    baru yang belum ada di peta (mis. setelah unggahan admin).
    """
    global _SOURCE_NAME_INDEX, _SOURCE_NAME_INDEX_ROOT
    root = str(Path(settings.source_dir).resolve())
    if _SOURCE_NAME_INDEX_ROOT != root:
        stale = True
    if stale or not _SOURCE_NAME_INDEX:
        index: dict[str, list[str]] = {}
        for path in Path(root).rglob("*"):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                index.setdefault(path.name.lower(), []).append(relative)
        _SOURCE_NAME_INDEX = index
        _SOURCE_NAME_INDEX_ROOT = root
    return _SOURCE_NAME_INDEX


def _normalize_source_path(raw: str) -> list[str]:
    """Kandidat path relatif dari berbagai bentuk masukan.

    Menangani backslash Windows, prefiks ``data/source``, spasi ganda, dan
    pengodean ganda (``%2520`` -> ``%20`` -> spasi).
    """
    text = (raw or "").strip().replace("\\", "/")
    candidates = [text]
    decoded = text
    for _ in range(2):
        decoded = unquote(decoded)
        if decoded == text or decoded in candidates:
            break
        candidates.append(decoded)
    cleaned: list[str] = []
    for item in candidates:
        parts = [part for part in item.split("/") if part not in ("", ".")]
        if "source" in parts:
            parts = parts[len(parts) - parts[::-1].index("source"):]
        value = "/".join(parts)
        if value and value not in cleaned:
            cleaned.append(value)
    return cleaned


def _safe_source_file(relative: str) -> Path | None:
    """Path absolut di dalam ``data/source``; ``None`` bila keluar direktori."""
    root = Path(settings.source_dir).resolve()
    try:
        target = (root / relative).resolve()
    except (OSError, ValueError):
        return None
    if not target.is_relative_to(root):
        return None
    return target if target.is_file() else None


def _resolve_source_file(raw: str) -> tuple[Path | None, str]:
    """Cari berkas sumber dari path relatif, dengan fallback nama berkas.

    Mengembalikan ``(path, relative_posix)``; ``(None, "")`` bila tidak ada.
    """
    for relative in _normalize_source_path(raw):
        target = _safe_source_file(relative)
        if target is not None:
            return target, relative
    index = _source_name_index()
    for relative in _normalize_source_path(raw):
        name = relative.rsplit("/", 1)[-1].lower()
        hits = index.get(name) or []
        if len(hits) == 1:
            return _safe_source_file(hits[0]), hits[0]
        if hits and relative in hits:
            return _safe_source_file(relative), relative
        # Nama tidak dikenal: mungkin berkas baru, muat ulang peta satu kali.
        if not hits:
            hits = _source_name_index(stale=True).get(name) or []
            if len(hits) == 1:
                return _safe_source_file(hits[0]), hits[0]
    return None, ""


# ── Autentikasi admin ─────────────────────────────────────────
# Kredensial admin dibaca dari environment (file .env di folder ini):
#   ADMIN_USERNAME=admin
#   ADMIN_PASSWORD=isi_password_anda
# Token login berupa HMAC-SHA256 ber-timestamp (kedaluwarsa 8 jam),
# dibuat tanpa dependensi tambahan.
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
_ADMIN_TOKEN_SECRET = os.getenv("ADMIN_TOKEN_SECRET", "") or secrets.token_hex(32)
_ADMIN_TOKEN_TTL = 8 * 3600  # detik


def _create_admin_token(username: str) -> str:
    """Buat token login admin (payload base64url + tanda tangan HMAC)."""
    payload = base64.urlsafe_b64encode(
        json.dumps(
            {"username": username, "exp": time.time() + _ADMIN_TOKEN_TTL}
        ).encode("utf-8")
    ).decode("ascii")
    signature = hmac.new(
        _ADMIN_TOKEN_SECRET.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}.{signature}"


def _verify_admin_token(token: str) -> bool:
    """Periksa tanda tangan & masa berlaku token admin."""
    try:
        payload, signature = token.split(".", 1)
        expected = hmac.new(
            _ADMIN_TOKEN_SECRET.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return False
        data = json.loads(base64.urlsafe_b64decode(payload.encode("utf-8")))
        return float(data.get("exp", 0)) > time.time()
    except Exception:  # noqa: BLE001
        return False


def require_admin(authorization: str | None = Header(default=None)) -> None:
    """Dependency FastAPI: tolak request tanpa token admin yang valid."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401, detail="Autentikasi admin diperlukan."
        )
    token = authorization.split(" ", 1)[1].strip()
    if not _verify_admin_token(token):
        raise HTTPException(
            status_code=401, detail="Sesi admin tidak valid atau kedaluwarsa."
        )

# Chroma (SharedSystemClient) tidak aman dipakai dari beberapa thread secara
# paralel. FastAPI menjalankan endpoint di threadpool, sehingga /api/ask dan
# /api/stats yang jalan bersamaan bisa memicu error. Lock ini memastikan akses
# ke vector store terjadi berurutan (satu per satu).
_rag_lock = threading.Lock()

app = FastAPI(
    title="RAG Self-Correction API",
    description=(
        "API untuk bertanya ke dokumen dengan metode indexing per halaman "
        "dan mekanisme self-correction."
    ),
    version="1.0.0",
)

# Izinkan frontend (Vite dev server / build statis) memanggil API ini.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sajikan dokumen sumber (PDF/TXT/MD) agar frontend bisa membuka referensi,
# mis. /files/<kategori>/Buku%20Pedoman.pdf#page=35 (browser PDF viewer
# langsung membuka halaman tersebut).
# Route ini menggantikan `StaticFiles` karena mount hanya me-resolve path persis:
# tautan lama berbentuk "/files/<nama file>" (tanpa subfolder) atau masih
# membawa prefiks "data/source" selalu dijawab 404. `_resolve_source_file`
# menormalkan bentuk-bentuk itu. `FileResponse` tetap mendukung Range/ETag,
# jadi PDF besar tidak diunduh utuh sebelum halaman pertama tampil.
@app.get("/files/{file_path:path}", name="files")
def get_source_file(file_path: str) -> FileResponse:
    target, _ = _resolve_source_file(file_path)
    if target is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Berkas {file_path!r} tidak ditemukan di data/source. "
                "Gunakan field `url` dari /api/documents atau "
                "/api/ask (documents[].url)."
            ),
        )
    # Tanpa `filename=`, tidak ada Content-Disposition: attachment, sehingga PDF
    # terbuka langsung di viewer browser (bukan terunduh) dan anchor #page=N
    # tetap bekerja.
    return FileResponse(target)


class AskRequest(BaseModel):
    """Payload POST /api/ask.

    Klien hanya mengirim `question`. Seluruh parameter pipeline
    (retrieval_k, max_corrections, ambang gate, dsb.) dipatok pada
    `settings` di bagian atas modul ini, bukan lagi per-request.
    """

    question: str = Field(
        ..., min_length=1, max_length=2000, description="Pertanyaan user."
    )


class AttemptSummary(BaseModel):
    """Ringkasan satu percobaan self-correction beserta bukti metriknya."""

    attempt: int
    retrieval_k: int
    context_relevance: float
    faithfulness: float | None = None
    supported_statements: int = 0
    total_statements: int = 0
    crucial_sentences: int = 0
    hallucinated_sentences: int = 0
    decision: str
    reason: str = ""


class SourceRef(BaseModel):
    source: str = Field(description="Nama file dokumen sumber (untuk ditampilkan).")
    path: str = Field(
        default="",
        description=(
            "Path relatif terhadap data/source dalam format POSIX, "
            "mis. '2 - Peraturan Rektor/pos.pdf'."
        ),
    )
    url: str = Field(
        default="",
        description=(
            "Tautan statis siap pakai, mis. '/files/2%20-%20Peraturan%20Rektor/"
            "pos.pdf'. Tambahkan '#page=<page>' agar PDF langsung terbuka di "
            "halaman yang dimaksud."
        ),
    )
    page: int | None = Field(description="Nomor halaman PDF (1-based).")
    chunk_index: int | None = Field(description="Urutan chunk di dalam halaman.")
    snippet: str = Field(description="Potongan teks chunk (300 karakter pertama).")


class AskResponse(BaseModel):
    question: str
    answer: str
    attempts: int
    corrections: int
    total_documents: int
    documents: list[SourceRef] = Field(
        description="Dokumen (chunk) yang digunakan untuk menjawab beserta nomor halamannya."
    )
    faithfulness: float | None = Field(
        default=None,
        description="Nilai F = |V|/|S| hasil gate faithfulness.",
    )
    supported_statements: int = Field(
        default=0, description="Jumlah pernyataan jawaban yang didukung konteks."
    )
    total_statements: int = Field(
        default=0, description="Jumlah pernyataan atomik hasil dekomposisi jawaban."
    )
    context_relevance: float | None = Field(
        default=None,
        description="Nilai CR = |S_ext|/|S| hasil gate context relevance.",
    )
    context_relevance_extracted: int = Field(
        default=0, description="Jumlah kalimat konteks krusial (|S_ext|)."
    )
    context_sentences: int = Field(
        default=0, description="Jumlah kalimat konteks (|S|)."
    )
    stop_reason: str = Field(default="", description="Alasan loop berhenti.")
    citations_removed: int = Field(
        default=0,
        description=(
            "Jumlah label sitasi yang dibuang karena menunjuk sumber/nomor "
            "halaman yang tidak ada di konteks (sitasi halusinasi)."
        ),
    )
    degraded: bool = Field(
        default=False,
        description=(
            "True bila loop berhenti karena layanan LLM sedang tidak tersedia "
            "(mis. HTTP 503); jawaban yang dikirim adalah hasil terbaik yang "
            "sempat didapat dan belum tentu lolos kedua gate."
        ),
    )
    degraded_reason: str = Field(
        default="", description="Penyebab mode degradasi, bila degraded=True."
    )
    history: list[AttemptSummary] = Field(
        default_factory=list,
        description="Bukti metrik per percobaan self-correction.",
    )


class IndexResponse(BaseModel):
    status: str
    chunks: int
    pages: int


class UploadResponse(BaseModel):
    filename: str
    chunks: int
    pages: int


class StatsResponse(BaseModel):
    vector_store_exists: bool
    chunks: int
    documents: int
    embedding_model: str = Field(
        default="", description="Model embedding yang sedang dipakai."
    )
    vector_dir: str = Field(
        default="", description="Folder vector store untuk model embedding itu."
    )


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"message": "RAG Self-Correction API. Buka /docs untuk dokumentasi."}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Menjawab pertanyaan user menggunakan RAG self-correction.

    Kegagalan layanan LLM yang bersifat sementara (503/429/504) dipetakan
    menjadi respons HTTP yang jujur: ``503`` dengan header ``Retry-After``
    supaya klien tahu kapan boleh mencoba lagi, bukan ``500`` generik.
    """
    try:
        with _rag_lock:
            result = answer_with_self_correction(payload.question, settings)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LlmUnavailable as exc:
        # Retry (SDK + aplikasi) sudah habis: beri tahu klien untuk menunggu.
        wait = retry_after_seconds(exc) or 60
        raise HTTPException(
            status_code=503,
            detail=(
                "Layanan model bahasa sedang tidak tersedia. "
                f"Silakan coba lagi dalam {wait} detik."
            ),
            headers={"Retry-After": str(wait)},
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Permintaan ke model bahasa melebihi batas waktu.",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        # `describe_failure` hanya mengambil nama kelas + pesan pendek, supaya
        # dict mentah dari provider tidak bocor ke klien.
        raise HTTPException(
            status_code=500,
            detail=f"Gagal menjawab pertanyaan: {describe_failure(exc)}",
        ) from exc

    return AskResponse(
        question=payload.question,
        answer=result.answer,
        attempts=result.attempts,
        corrections=result.corrections,
        total_documents=result.total_document,
        faithfulness=result.faithfulness,
        supported_statements=result.supported_statements,
        total_statements=result.total_statements,
        context_relevance=result.context_relevance,
        context_relevance_extracted=result.context_relevance_extracted,
        context_sentences=result.context_sentences,
        stop_reason=result.stop_reason,
        citations_removed=result.citations_removed,
        degraded=result.degraded,
        degraded_reason=result.degraded_reason,
        history=[
            AttemptSummary(
                attempt=item.attempt,
                retrieval_k=item.retrieval_k,
                context_relevance=item.context_relevance,
                faithfulness=item.faithfulness,
                supported_statements=item.supported_statements,
                total_statements=item.total_statements,
                crucial_sentences=item.crucial_sentences,
                hallucinated_sentences=item.hallucinated_sentences,
                decision=item.decision,
                reason=item.reason,
            )
            for item in result.history
        ],
        documents=[
            SourceRef(
                source=Path(doc.metadata.get("source", "unknown")).name,
                path=relative,
                url=_file_url(relative),
                page=doc.metadata.get("page"),
                chunk_index=doc.metadata.get("chunk_index"),
                snippet=doc.page_content[:300],
            )
            for doc in result.used_documents
            for relative in [_source_relative(doc.metadata.get("source"))]
        ],
    )


@app.post("/api/index", response_model=IndexResponse)
def rebuild_index() -> IndexResponse:
    """Membangun ulang vector store dari folder data/source (indeks per halaman)."""
    try:
        _, chunk_count = recreate_vector_store(settings)
        pages = len(load_documents_by_page(settings.source_dir))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Gagal membangun index: {exc}"
        ) from exc

    return IndexResponse(status="ok", chunks=chunk_count, pages=pages)


def _write_upload_atomic(destination: Path, data: bytes) -> None:
    """Tulis file unggahan secara atomik, toleran terhadap file lock Windows.

    Data ditulis ke nama sementara unik lalu di-rename (os.replace) ke nama
    akhir. Bila rename terkena PermissionError (mis. antivirus sedang memindai
    atau file tujuan sedang dibuka aplikasi lain), lakukan fallback:
      1) hapus file tujuan (bila bisa) lalu rename lagi;
      2) tulis langsung ke tujuan (non-atomik).
    """
    tmp_path = destination.with_name(
        f".{destination.name}.upload-{os.getpid()}-{time.time_ns()}.tmp"
    )
    tmp_path.write_bytes(data)
    try:
        for attempt in range(5):
            try:
                os.replace(tmp_path, destination)
                return
            except PermissionError:
                if attempt == 4:
                    try:
                        destination.unlink(missing_ok=True)
                        os.replace(tmp_path, destination)
                        return
                    except OSError:
                        destination.write_bytes(data)
                        return
                time.sleep(0.3)
    finally:
        tmp_path.unlink(missing_ok=True)


async def _process_upload(file: UploadFile) -> UploadResponse:
    """Simpan file ke data/source lalu indeks ke vector store."""
    filename = Path(file.filename or "dokumen.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in (".txt", ".md", ".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Tipe file tidak didukung: '{suffix}'. Gunakan .txt, .md, atau .pdf.",
        )

    settings.source_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.source_dir / filename
    _write_upload_atomic(destination, await file.read())

    try:
        _, chunk_count, page_count = index_uploaded_file(settings, destination)
    except Exception as exc:  # noqa: BLE001
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500, detail=f"Gagal mengindeks file: {exc}"
        ) from exc

    return UploadResponse(filename=filename, chunks=chunk_count, pages=page_count)


@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Mengunggah dokumen (.txt, .md, .pdf) lalu mengindeksnya per halaman."""
    return await _process_upload(file)


class DocumentInfo(BaseModel):
    filename: str
    path: str = Field(
        default="", description="Path relatif terhadap data/source (POSIX)."
    )
    url: str = Field(default="", description="Tautan statis /files/... siap pakai.")
    size_bytes: int
    page_count: int | None = Field(
        description="Jumlah halaman PDF (None untuk file teks)."
    )


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    """Daftar dokumen sumber yang tersedia di data/source (termasuk subfolder)."""
    if not settings.source_dir.exists():
        return []

    documents: list[DocumentInfo] = []
    for path in sorted(settings.source_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".pdf", ".txt", ".md"):
            continue
        relative = path.relative_to(settings.source_dir).as_posix()
        documents.append(
            DocumentInfo(
                filename=path.name,
                path=relative,
                url=_file_url(relative),
                size_bytes=path.stat().st_size,
                page_count=_page_count(path),
            )
        )
    return documents


@app.get("/api/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    """Informasi status penyimpanan (jumlah chunk dan dokumen)."""
    vector_dir = resolve_vector_dir(settings)
    if not vector_dir.exists():
        return StatsResponse(
            vector_store_exists=False,
            chunks=0,
            documents=0,
            embedding_model=settings.embedding_model,
            vector_dir=str(vector_dir),
        )

    with _rag_lock:
        vector_store = load_vector_store(settings)
        collection = vector_store._collection
        chunk_count = collection.count()

        data = collection.get(include=["metadatas"])
        document_names = {
            Path(metadata.get("source", "unknown")).name
            for metadata in data["metadatas"]
            if metadata
        }

    return StatsResponse(
        vector_store_exists=True,
        chunks=chunk_count,
        documents=len(document_names),
        embedding_model=settings.embedding_model,
        vector_dir=str(vector_dir),
    )


# ── Endpoint admin (butuh login) ──────────────────────────────


class AdminLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, description="Username admin.")
    password: str = Field(..., min_length=1, description="Password admin.")


class AdminLoginResponse(BaseModel):
    token: str
    username: str
    expires_in: int = Field(description="Masa berlaku token dalam detik.")


class AdminDashboardResponse(BaseModel):
    vector_store_exists: bool
    documents: int = Field(description="Jumlah file dokumen di data/source.")
    chunks: int = Field(description="Jumlah chunk di vector store.")


@app.post("/api/admin/login", response_model=AdminLoginResponse)
def admin_login(payload: AdminLoginRequest) -> AdminLoginResponse:
    """Login admin dengan kredensial dari environment (.env)."""
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail=(
                "Autentikasi admin belum dikonfigurasi. "
                "Set ADMIN_USERNAME dan ADMIN_PASSWORD di file .env."
            ),
        )
    if payload.username != ADMIN_USERNAME or payload.password != ADMIN_PASSWORD:
        raise HTTPException(
            status_code=401, detail="Username atau password salah."
        )
    return AdminLoginResponse(
        token=_create_admin_token(payload.username),
        username=payload.username,
        expires_in=_ADMIN_TOKEN_TTL,
    )


@app.get(
    "/api/admin/dashboard",
    response_model=AdminDashboardResponse,
    dependencies=[Depends(require_admin)],
)
def admin_dashboard() -> AdminDashboardResponse:
    """Ringkasan untuk halaman admin: total dokumen & total chunk."""
    document_count = 0
    if settings.source_dir.exists():
        # rglob (bukan iterdir): dokumen boleh berada di subfolder kategori.
        document_count = sum(
            1
            for path in settings.source_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in (".pdf", ".txt", ".md")
        )

    if not resolve_vector_dir(settings).exists():
        return AdminDashboardResponse(
            vector_store_exists=False, documents=document_count, chunks=0
        )

    with _rag_lock:
        try:
            vector_store = load_vector_store(settings)
            chunk_count = vector_store._collection.count()
        except Exception:  # noqa: BLE001
            chunk_count = 0

    return AdminDashboardResponse(
        vector_store_exists=True,
        documents=document_count,
        chunks=chunk_count,
    )


@app.post(
    "/api/admin/upload",
    response_model=UploadResponse,
    dependencies=[Depends(require_admin)],
)
async def admin_upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Unggah dokumen baru (khusus admin)."""
    return await _process_upload(file)


def _metadata_source_matches(stored: str, name: str, relative: str) -> bool:
    """Cocokkan metadata 'source' dengan file target.

    Nilai metadata disimpan apa adanya saat indeks: API memakai path absolut,
    sedangkan CLI memakai path relatif terhadap cwd. Jadi pencocokan dilakukan
    lewat nama file + akhiran path relatif terhadap folder sumber.
    """
    if not stored:
        return False
    normalized = str(stored).replace("\\", "/")
    if Path(normalized).name != name:
        return False
    return normalized.endswith(relative)


@app.delete(
    "/api/admin/documents/{filename}",
    dependencies=[Depends(require_admin)],
)
def delete_document(filename: str) -> dict:
    """Hapus dokumen: file di data/source beserta chunk-nya di vector store.

    ``filename`` boleh nama file saja ("pos.pdf") atau path relatif terhadap
    folder sumber ("POS/pos.pdf"), supaya dokumen di dalam subfolder kategori
    tetap bisa dipilih.
    """
    parts = [
        part
        for part in str(filename).replace("\\", "/").strip().split("/")
        if part not in ("", ".")
    ]
    if not parts or any(part == ".." for part in parts):
        raise HTTPException(status_code=400, detail="Nama file tidak valid.")

    if len(parts) > 1:
        candidates = [settings.source_dir.joinpath(*parts)]
    else:
        candidates = list(settings.source_dir.rglob(parts[0]))
    candidates = sorted(path for path in candidates if path.is_file())

    if not candidates:
        raise HTTPException(
            status_code=404, detail=f"Dokumen tidak ditemukan: {filename}"
        )
    if len(candidates) > 1:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Nama file '{parts[0]}' ada di {len(candidates)} subfolder; "
                f"sebutkan path relatifnya, mis. 'Kategori/{parts[0]}'."
            ),
        )

    file_path = candidates[0]
    relative = file_path.relative_to(settings.source_dir).as_posix()

    # Hapus chunk milik dokumen ini dari vector store (bila ada).
    removed_chunks = 0
    if resolve_vector_dir(settings).exists():
        with _rag_lock:
            try:
                vector_store = load_vector_store(settings)
                collection = vector_store._collection
                data = collection.get(include=["metadatas"])
                ids = [
                    chunk_id_
                    for chunk_id_, metadata in zip(
                        data.get("ids") or [], data.get("metadatas") or []
                    )
                    if _metadata_source_matches(
                        (metadata or {}).get("source", ""), file_path.name, relative
                    )
                ]
                if ids:
                    collection.delete(ids=ids)
                removed_chunks = len(ids)
            except Exception:  # noqa: BLE001
                removed_chunks = 0

    file_path.unlink(missing_ok=True)

    return {
        "status": "ok",
        "filename": relative,
        "chunks_deleted": removed_chunks,
    }
