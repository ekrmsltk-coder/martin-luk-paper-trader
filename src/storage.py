"""Durum ve PDF rapor depolama katmanı (Yerel atomik JSON veya Google Cloud Storage)."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from src.config import Settings
from src.models import PortfolioState, utc_now_iso

logger = logging.getLogger(__name__)

_SAFE_PDF_RE = re.compile(r"^[A-Za-z0-9_.-]+\.pdf$")


def validate_report_filename(filename: str) -> str:
    """Path traversal saldırılarına karşı PDF dosya adını doğrular."""
    name = (filename or "").strip()
    if not name or ".." in name or "/" in name or "\\" in name or not _SAFE_PDF_RE.match(name):
        raise ValueError(f"Geçersiz PDF dosya adı: {filename!r}")
    return name


class StorageBackend(ABC):
    """Soyut depolama arayüzü."""

    @abstractmethod
    def load_state(self, initial_capital: float = 1000.0) -> PortfolioState:
        """Portföy durumunu yükler; yoksa başlangıç durumunu döndürür."""

    @abstractmethod
    def save_state(self, state: PortfolioState) -> None:
        """Portföy durumunu güvenli şekilde kaydeder."""

    @abstractmethod
    def save_report_bytes(self, filename: str, data: bytes) -> str:
        """PDF rapor baytlarını kaydeder ve erişim yolunu/URI'sini döndürür."""

    @abstractmethod
    def list_reports(self) -> List[Dict[str, object]]:
        """Kayıtlı PDF raporlarını en yeniden eskiye sıralı olarak döndürür."""

    @abstractmethod
    def read_report_bytes(self, filename: str) -> Optional[bytes]:
        """Belirtilen PDF raporunun baytlarını döndürür; yoksa None."""


class LocalStorageBackend(StorageBackend):
    """Yerel dosya sistemi üzerinde atomik JSON ve PDF depolama."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = Path(base_dir)
        self.state_dir = self.base_dir / "state"
        self.reports_dir = self.base_dir / "reports"
        self.state_path = self.state_dir / "portfolio.json"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def load_state(self, initial_capital: float = 1000.0) -> PortfolioState:
        if not self.state_path.exists():
            return PortfolioState(
                initial_capital=initial_capital,
                cash=initial_capital,
                peak_equity=initial_capital,
            )
        raw = self.state_path.read_text(encoding="utf-8")
        return PortfolioState.model_validate_json(raw)

    def save_state(self, state: PortfolioState) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        state.last_updated = utc_now_iso()
        payload = state.model_dump_json(indent=2)
        fd, tmp_path = tempfile.mkstemp(
            prefix="portfolio_", suffix=".tmp", dir=str(self.state_dir)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_path, self.state_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def save_report_bytes(self, filename: str, data: bytes) -> str:
        safe_name = validate_report_filename(filename)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.reports_dir / safe_name
        fd, tmp_path = tempfile.mkstemp(
            prefix="report_", suffix=".tmp", dir=str(self.reports_dir)
        )
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_path, out_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return str(out_path.resolve())

    def list_reports(self) -> List[Dict[str, object]]:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        items: List[Dict[str, object]] = []
        for path in self.reports_dir.glob("*.pdf"):
            if not path.is_file():
                continue
            stat = path.stat()
            items.append(
                {
                    "filename": path.name,
                    "size_bytes": stat.st_size,
                    "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
        items.sort(key=lambda x: str(x["updated_at"]), reverse=True)
        return items

    def read_report_bytes(self, filename: str) -> Optional[bytes]:
        safe_name = validate_report_filename(filename)
        path = self.reports_dir / safe_name
        if not path.exists() or not path.is_file():
            return None
        return path.read_bytes()


class GCSStorageBackend(StorageBackend):
    """Google Cloud Storage tabanlı, Cloud Run için kalıcı depolama (optimistic locking ile)."""

    def __init__(self, bucket_name: str, state_blob_name: str = "state/portfolio.json") -> None:
        if not bucket_name:
            raise ValueError("STORAGE_BACKEND=gcs iken GCS_BUCKET zorunludur.")
        from google.cloud import storage  # Lazy import

        self.client = storage.Client()
        self.bucket_name = bucket_name
        self.bucket = self.client.bucket(bucket_name)
        self.state_blob_name = state_blob_name
        self._last_generation: Optional[int] = None

    def load_state(self, initial_capital: float = 1000.0) -> PortfolioState:
        blob = self.bucket.blob(self.state_blob_name)
        if not blob.exists():
            self._last_generation = 0
            return PortfolioState(
                initial_capital=initial_capital,
                cash=initial_capital,
                peak_equity=initial_capital,
            )
        blob.reload()
        self._last_generation = blob.generation
        raw = blob.download_as_text(encoding="utf-8")
        return PortfolioState.model_validate_json(raw)

    def save_state(self, state: PortfolioState) -> None:
        from google.api_core.exceptions import PreconditionFailed

        state.last_updated = utc_now_iso()
        payload = state.model_dump_json(indent=2)
        blob = self.bucket.blob(self.state_blob_name)
        try:
            kwargs = {"content_type": "application/json"}
            if self._last_generation is not None:
                kwargs["if_generation_match"] = self._last_generation
            blob.upload_from_string(payload, **kwargs)
        except PreconditionFailed:
            logger.warning(
                "GCS optimistic lock çakışması tespit edildi; son generation üzerinden yeniden yazılıyor."
            )
            blob.reload()
            blob.upload_from_string(payload, content_type="application/json")
        blob.reload()
        self._last_generation = blob.generation

    def save_report_bytes(self, filename: str, data: bytes) -> str:
        safe_name = validate_report_filename(filename)
        blob_name = f"reports/{safe_name}"
        blob = self.bucket.blob(blob_name)
        blob.upload_from_string(data, content_type="application/pdf")
        return f"gs://{self.bucket_name}/{blob_name}"

    def list_reports(self) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []
        for blob in self.client.list_blobs(self.bucket_name, prefix="reports/"):
            name = blob.name.split("/", 1)[-1]
            if not name.endswith(".pdf") or "/" in name:
                continue
            updated = blob.updated.isoformat() if blob.updated else ""
            items.append(
                {
                    "filename": name,
                    "size_bytes": int(blob.size or 0),
                    "updated_at": updated,
                }
            )
        items.sort(key=lambda x: str(x["updated_at"]), reverse=True)
        return items

    def read_report_bytes(self, filename: str) -> Optional[bytes]:
        safe_name = validate_report_filename(filename)
        blob = self.bucket.blob(f"reports/{safe_name}")
        if not blob.exists():
            return None
        return blob.download_as_bytes()


def get_storage(settings: Settings) -> StorageBackend:
    """Konfigürasyona göre uygun depolama sınıfını döndürür."""
    backend = settings.storage_backend.strip().lower()
    if backend == "gcs":
        return GCSStorageBackend(bucket_name=settings.gcs_bucket)
    return LocalStorageBackend(base_dir=settings.local_data_dir)
