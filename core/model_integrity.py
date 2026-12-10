"""Helpers for pinned model revisions and local model-file integrity.

Silero currently has no publisher checksum in this project. In that case the
SHA-256 sidecar is a trust-on-first-use baseline created only after the model
passes the PyTorch package loader. It detects later local changes/corruption,
but it does not authenticate the first download against the upstream publisher.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Optional


class ModelIntegrityError(RuntimeError):
    """Raised when a model file does not match its expected SHA-256 digest."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_digest(value: str) -> str:
    digest = (value or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ModelIntegrityError("SHA-256 должен содержать ровно 64 шестнадцатеричных символа.")
    return digest


def sha256_sidecar_path(path: Path) -> Path:
    return Path(str(Path(path)) + ".sha256")


def write_sha256_sidecar(path: Path, digest: Optional[str] = None) -> str:
    path = Path(path)
    actual = _normalise_digest(digest) if digest else sha256_file(path)
    sidecar = sha256_sidecar_path(path)
    temp = sidecar.with_name(sidecar.name + f".tmp.{os.getpid()}")
    temp.write_text(f"{actual}  {path.name}\n", encoding="ascii")
    os.replace(temp, sidecar)
    return actual


def verify_sha256(
    path: Path,
    expected_sha256: Optional[str] = None,
    sidecar_path: Optional[Path] = None,
    create_sidecar: bool = False,
) -> str:
    """Compute and verify a SHA-256 digest, optionally using a local sidecar."""
    path = Path(path)
    if not path.is_file():
        raise ModelIntegrityError(f"Файл модели не найден: {path}")

    actual = sha256_file(path)
    expected = (expected_sha256 or "").strip().lower()
    if expected:
        expected = _normalise_digest(expected)
        if actual != expected:
            raise ModelIntegrityError(
                f"SHA-256 модели не совпадает с закреплённым значением: {path.name}. "
                f"Ожидалось {expected}, получено {actual}."
            )

    sidecar = Path(sidecar_path) if sidecar_path else sha256_sidecar_path(path)
    if sidecar.is_file():
        fields = sidecar.read_text(encoding="ascii", errors="replace").strip().split()
        if not fields:
            raise ModelIntegrityError(f"Пустой SHA-256 sidecar: {sidecar}")
        recorded = _normalise_digest(fields[0])
        if actual != recorded:
            raise ModelIntegrityError(
                f"SHA-256 файла {path.name} не совпадает с локальным контрольным значением. "
                f"Файл мог быть повреждён или изменён."
            )
    elif create_sidecar:
        write_sha256_sidecar(path, actual)
    return actual


def revision_marker_path(directory: Path) -> Path:
    return Path(directory) / ".voiceclone_revision"


def revision_matches(directory: Path, revision: Optional[str]) -> bool:
    if not revision:
        return False
    marker = revision_marker_path(directory)
    try:
        return marker.read_text(encoding="ascii").strip() == revision
    except OSError:
        return False


def write_revision_marker(directory: Path, revision: str) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    marker = revision_marker_path(directory)
    temp = marker.with_name(marker.name + f".tmp.{os.getpid()}")
    temp.write_text(revision + "\n", encoding="ascii")
    os.replace(temp, marker)


def download_pinned_snapshot(repo_id: str, revision: str, local_dir: Path) -> Path:
    """Download a snapshot at a fixed commit and record the applied revision."""
    from huggingface_hub import snapshot_download

    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(local_dir))
    write_revision_marker(local_dir, revision)
    return local_dir
