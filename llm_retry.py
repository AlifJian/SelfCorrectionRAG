"""Retry level-aplikasi untuk panggilan LLM (lapisan di atas retry internal SDK).

Latar belakang
--------------
SDK Google sudah mengulang sendiri request yang gagal dengan status
``503``/``429``/``5xx``. Namun ``max_retries=6`` hanya memberi total jeda
tunggu ``1+2+4+8+16 = 31`` detik. Spike kapasitas Gemini lazimnya
berlangsung 1-5 menit, jadi anggaran itu habis jauh sebelum layanan pulih
dan exception akhirnya mematikan seluruh permintaan user.

Modul ini menambah satu lapisan pengulangan yang:

* memberi jeda jauh lebih panjang (``20`` lalu ``40`` detik, bisa diatur),
* hanya mengulang error SEMENTARA (5xx, timeout, kuota, koneksi),
* langsung meneruskan error PERMANEN (400/403/404, payload salah),
* menghormati header ``Retry-After`` bila provider mengirimkannya.

Modul ini tidak mengimpor modul lain di proyek supaya bisa dipakai
``rag_config``, ``pipeline``, ``ragas_metrics``, dan ``api`` tanpa risiko
impor melingkar.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

# Status HTTP yang layak diulang: gangguan sementara di sisi penyedia.
TRANSIENT_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

# Pemetaan nama status gRPC (dipakai google-api-core) ke kode HTTP.
_GRPC_STATUS = {
    "CANCELLED": 499,
    "UNKNOWN": 500,
    "INVALID_ARGUMENT": 400,
    "DEADLINE_EXCEEDED": 504,
    "NOT_FOUND": 404,
    "ALREADY_EXISTS": 409,
    "PERMISSION_DENIED": 403,
    "RESOURCE_EXHAUSTED": 429,
    "FAILED_PRECONDITION": 400,
    "ABORTED": 409,
    "OUT_OF_RANGE": 400,
    "UNIMPLEMENTED": 501,
    "INTERNAL": 500,
    "UNAVAILABLE": 503,
    "DATA_LOSS": 500,
    "UNAUTHENTICATED": 401,
}

# Penanda teks pada pesan error yang menandakan gangguan sementara.
# Dipakai ketika exception tidak membawa kode status yang bisa dibaca.
_TRANSIENT_MARKERS = (
    "unavailable",
    "overloaded",
    "overload",
    "deadline exceeded",
    "deadline_exceeded",
    "timeout",
    "timed out",
    "resource exhausted",
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "too many requests",
    "quota",
    "try again later",
    "temporarily",
    "server error",
    "servererror",
    "internal error",
    "connection reset",
    "connection aborted",
    "connection error",
    "remotedisconnected",
    "service unavailable",
)

# Penanda pada NAMA kelas exception (mis. ``httpx.ReadTimeout``).
_TRANSIENT_CLASS_MARKERS = (
    "timeout",
    "connection",
    "unavailable",
    "deadline",
    "internalserver",
    "serviceunavailable",
)

_STATUS_IN_TEXT = re.compile(r"\b(?:408|429|500|502|503|504)\b")

DEFAULT_ATTEMPTS = 3
DEFAULT_BASE_DELAY = 20.0
DEFAULT_MAX_DELAY = 60.0


class LlmUnavailable(RuntimeError):
    """Panggilan LLM tetap gagal karena gangguan sementara setelah semua retry.

    Dilempar oleh :func:`invoke_with_retry`. Pemanggil diharapkan menanggapinya
    dengan degradasi anggun (pakai jawaban terbaik yang sudah ada) atau dengan
    HTTP 503 + ``Retry-After`` bila tidak ada hasil sama sekali.
    """


@dataclass(frozen=True)
class RetryPolicy:
    """Kebijakan pengulangan level aplikasi.

    ``attempts`` adalah TOTAL percobaan (bukan jumlah retry), jadi
    ``attempts=3`` berarti satu percobaan awal + dua pengulangan.
    """

    attempts: int = DEFAULT_ATTEMPTS
    base_delay: float = DEFAULT_BASE_DELAY
    max_delay: float = DEFAULT_MAX_DELAY

    def delay_for(self, attempt: int) -> float:
        """Jeda sebelum percobaan ke-``attempt + 1``: base, 2x, 4x, ... dibatasi."""
        if attempt < 1:
            attempt = 1
        return min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)


DEFAULT_POLICY = RetryPolicy()


def _exception_chain(exc: BaseException, depth: int = 4):
    """Telusuri exception beserta ``__cause__``/``__context__``-nya."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and depth > 0 and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__
        depth -= 1


def _coerce_status(value: Any) -> int | None:
    """Ubah kode status apa pun (int, str, enum gRPC) menjadi kode HTTP."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    mapped = _GRPC_STATUS.get(text.upper())
    if mapped is not None:
        return mapped
    name = getattr(value, "name", "")
    if isinstance(name, str):
        return _GRPC_STATUS.get(name.upper())
    return None


def error_status(exc: BaseException) -> int | None:
    """Ambil kode status HTTP dari exception bila tersedia."""
    for err in _exception_chain(exc):
        response = getattr(err, "response", None)
        for candidate in (
            getattr(err, "code", None),
            getattr(err, "status_code", None),
            getattr(response, "status_code", None),
        ):
            status = _coerce_status(candidate)
            if status is not None:
                return status
    return None


def describe_failure(exc: BaseException, limit: int = 200) -> str:
    """Ringkasan satu-baris yang aman ditampilkan ke klien."""
    message = str(exc).replace("\n", " ").strip()
    if len(message) > limit:
        message = f"{message[:limit]}..."
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def is_transient_error(exc: BaseException) -> bool:
    """True bila error layak diulang (gangguan sementara, bukan salah payload)."""
    status = error_status(exc)
    if status is not None:
        if status in TRANSIENT_STATUS_CODES:
            return True
        if 400 <= status < 500:
            return False  # 400/401/403/404 = permintaan salah, mengulang sia-sia

    text = " ".join(str(err) for err in _exception_chain(exc)).lower()
    if _STATUS_IN_TEXT.search(text):
        return True
    if any(marker in text for marker in _TRANSIENT_MARKERS):
        return True

    for err in _exception_chain(exc):
        name = type(err).__name__.lower()
        if any(marker in name for marker in _TRANSIENT_CLASS_MARKERS):
            return True
    return False


def retry_after_seconds(exc: BaseException) -> float | None:
    """Baca header ``Retry-After`` dari exception bila provider mengirimkannya."""
    for err in _exception_chain(exc):
        response = getattr(err, "response", None)
        for headers in (getattr(err, "headers", None), getattr(response, "headers", None)):
            if not headers:
                continue
            try:
                value = headers.get("retry-after") or headers.get("Retry-After")
            except AttributeError:
                continue
            if value is None:
                continue
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                continue
    return None


def invoke_with_retry(
    runnable: Any,
    payload: Any,
    *,
    policy: RetryPolicy | None = None,
    label: str = "LLM",
    log: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Jalankan ``runnable.invoke(payload)`` dengan pengulangan tahan gangguan.

    ``runnable`` cukup punya metode ``invoke``: chain LangChain, retriever,
    maupun callable apa pun yang menerima satu argumen.

    Melempar :class:`LlmUnavailable` bila semua percobaan habis karena error
    sementara, dan melempar exception aslinya bila error bersifat permanen.
    """
    active = policy or DEFAULT_POLICY
    total = max(1, int(active.attempts))
    last_exc: BaseException | None = None

    for attempt in range(1, total + 1):
        try:
            return runnable.invoke(payload)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - klasifikasi error manual
            last_exc = exc
            if not is_transient_error(exc):
                raise
            if attempt >= total:
                break
            delay = retry_after_seconds(exc)
            if delay is None:
                delay = active.delay_for(attempt)
            if log is not None:
                log(
                    f"    [!] {label} gagal sementara "
                    f"(percobaan {attempt}/{total}): {describe_failure(exc, 120)}"
                )
                log(f"        tunggu {delay:.0f} detik lalu ulangi...")
            sleep(delay)

    assert last_exc is not None  # hanya tercapai setelah ada exception
    raise LlmUnavailable(
        f"{label} gagal setelah {total} percobaan karena gangguan sementara: "
        f"{describe_failure(last_exc)}"
    ) from last_exc
