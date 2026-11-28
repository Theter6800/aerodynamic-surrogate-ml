"""Dataset acquisition module for the NASA Airfoil Learning dataset.

Provides disk-space pre-checks, resumable streamed HTTP downloading,
SHA256 checksum computation, safe ZIP extraction (with ZipSlip protection),
and provenance metadata recording.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from tqdm import tqdm


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration using cross-platform relative paths."""
    root = get_project_root()
    cfg_file = config_path if config_path is not None else root / "configs" / "phase1_config.yaml"
    with cfg_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_remote_archive(url: str, timeout: int = 30) -> Dict[str, Any]:
    """Query remote archive metadata via HTTP HEAD."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_length = resp.headers.get("Content-Length")
        accept_ranges = resp.headers.get("Accept-Ranges", "none")
        last_modified = resp.headers.get("Last-Modified", "")
        etag = resp.headers.get("ETag", "")
        return {
            "url": url,
            "status": resp.status,
            "content_length_bytes": int(content_length) if content_length else None,
            "accept_ranges": accept_ranges,
            "last_modified": last_modified,
            "etag": etag,
        }


def check_disk_space(target_dir: Path, required_bytes: int) -> Dict[str, int]:
    """Check available disk space at target_dir and raise if insufficient."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    if usage.free < required_bytes:
        raise RuntimeError(
            f"Insufficient disk space in {target_dir}: "
            f"free={usage.free / 1e9:.2f} GB, required>={required_bytes / 1e9:.2f} GB"
        )
    return {
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA256 hex digest for a file in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file_resumable(
    url: str,
    dest_path: Path,
    chunk_size: int = 1024 * 1024,
    timeout: int = 60,
) -> Path:
    """Download a file using streamed I/O with HTTP Range resume support."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    meta = check_remote_archive(url, timeout=timeout)
    expected_size = meta["content_length_bytes"]

    if dest_path.exists() and expected_size is not None and dest_path.stat().st_size == expected_size:
        return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.exists() else 0

    if expected_size is not None and existing_bytes > expected_size:
        part_path.unlink()
        existing_bytes = 0

    headers: Dict[str, str] = {}
    mode = "wb"
    if existing_bytes > 0 and meta["accept_ranges"].lower() == "bytes":
        headers["Range"] = f"bytes={existing_bytes}-"
        mode = "ab"
    else:
        existing_bytes = 0

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if mode == "ab" and resp.status != 206:
            # Server ignored Range header; restart from zero.
            mode = "wb"
            existing_bytes = 0

        total = expected_size if expected_size is not None else None
        with part_path.open(mode) as out_f, tqdm(
            total=total,
            initial=existing_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {dest_path.name}",
        ) as pbar:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))

    if expected_size is not None and part_path.stat().st_size != expected_size:
        raise IOError(
            f"Downloaded size mismatch: got {part_path.stat().st_size}, expected {expected_size}"
        )

    part_path.replace(dest_path)
    return dest_path


def safe_extract_zip(archive_path: Path, extract_dir: Path) -> Dict[str, Any]:
    """Safely extract a ZIP archive after validating against path traversal."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = extract_dir.resolve()

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        total_uncompressed = sum(info.file_size for info in infos)
        check_disk_space(extract_dir, total_uncompressed + 500_000_000)

        for info in infos:
            target_path = (resolved_root / info.filename).resolve()
            if not (target_path == resolved_root or str(target_path).startswith(str(resolved_root) + os.sep)):
                raise ValueError(f"Unsafe archive member path detected: {info.filename}")

        # Skip extraction only if all non-directory files already exist with matching size
        file_infos = [i for i in infos if not i.is_dir()]
        already_extracted = all(
            (resolved_root / i.filename).exists() and (resolved_root / i.filename).stat().st_size == i.file_size
            for i in file_infos
        )

        if not already_extracted:
            for info in tqdm(infos, desc="Extracting archive", unit="file"):
                zf.extract(info, resolved_root)

    return {
        "total_members": len(infos),
        "file_members": len([i for i in infos if not i.is_dir()]),
        "total_uncompressed_bytes": total_uncompressed,
        "already_extracted": already_extracted,
    }


def acquire_dataset(config_path: Optional[Path] = None, skip_download: bool = False) -> Dict[str, Any]:
    """Run full Phase 1 Task 2 acquisition, checksum verification, and safe extraction."""
    root = get_project_root()
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]

    raw_dir = root / ds_cfg["raw_dir"]
    archive_path = raw_dir / ds_cfg["archive_filename"]
    extracted_dir = root / ds_cfg["extracted_dir"]
    metrics_dir = root / cfg["outputs"]["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)

    remote_meta = check_remote_archive(ds_cfg["archive_url"])
    archive_bytes = remote_meta["content_length_bytes"] or 0

    if not skip_download:
        # Ensure space for download if not already present
        if not archive_path.exists():
            check_disk_space(raw_dir, archive_bytes + 6_500_000_000)
        download_file_resumable(ds_cfg["archive_url"], archive_path)

    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found at {archive_path}")

    sha256 = compute_sha256(archive_path)
    extract_stats = safe_extract_zip(archive_path, extracted_dir)
    disk_after = shutil.disk_usage(root)

    provenance = {
        "dataset_name": ds_cfg["name"],
        "repo_url": ds_cfg["repo_url"],
        "source_url": ds_cfg["archive_url"],
        "license": ds_cfg["license"],
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "remote_metadata": remote_meta,
        "archive_relative_path": str(archive_path.relative_to(root)),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256,
        "extracted_relative_dir": str(extracted_dir.relative_to(root)),
        "extraction_stats": extract_stats,
        "disk_free_after_bytes": disk_after.free,
    }

    provenance_path = metrics_dir / "dataset_provenance.json"
    with provenance_path.open("w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire and safely extract the NASA Airfoil Learning dataset.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to YAML config.")
    parser.add_argument("--skip-download", action="store_true", help="Verify and extract an already downloaded archive.")
    args = parser.parse_args()

    provenance = acquire_dataset(config_path=args.config, skip_download=args.skip_download)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
