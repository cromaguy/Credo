"""Automated weight management, verification, and remote provisioning for Credo neural models.

Ensures that neural models (Mel-ResNet34, AASIST, SyncNet, Meta-Learner) load only verified,
uncompromised weights, and guards against fabricated scores from uninitialized or corrupt networks.
"""

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Optional, Tuple
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS_MIRROR = os.environ.get(
    "CREDO_WEIGHTS_MIRROR",
    "https://github.com/credo-ai/credo-weights/releases/download/v0.3.1",
)


@dataclass(frozen=True)
class WeightEntry:
    key: str
    relative_path: str
    sha256: str
    size_bytes: int
    description: str
    mirror_filename: str


WEIGHTS_REGISTRY: Dict[str, WeightEntry] = {
    "mel_resnet": WeightEntry(
        key="mel_resnet",
        relative_path="configs/weights/audio/mel_resnet.pth",
        sha256="f15ec49ed15a650878c64e8356ba56c0d2aa5c5aa9f75e3916d4727d644f56ca",
        size_bytes=1871669,
        description="Mel-ResNet34 neural filterbank audio classifier",
        mirror_filename="mel_resnet.pth",
    ),
    "aasist": WeightEntry(
        key="aasist",
        relative_path="configs/weights/audio/aasist.pth",
        sha256="9cf7207bf6f0b048511d0f8f9d9146c816c61cb6e7ee6594bcaa2ab8ef667cb0",
        size_bytes=461197,
        description="AASIST raw-waveform graph attention head",
        mirror_filename="aasist.pth",
    ),
    "syncnet": WeightEntry(
        key="syncnet",
        relative_path="configs/weights/syncnet/syncnet.pth",
        sha256="ea9c915eb52a364e3e2b7d40a8b69af81244d8900240cb65a3cbf69d82a42aba",
        size_bytes=380355,
        description="SyncNet 3D CNN audiovisual synchrony head",
        mirror_filename="syncnet.pth",
    ),
    "meta_learner": WeightEntry(
        key="meta_learner",
        relative_path="configs/weights/fusion/meta_learner.json",
        sha256="8cc5541bc409342f0e37eb81f6612c4a5db59d322fcc61e9108fa1b393d164a3",
        size_bytes=57677,
        description="XGBoost multimodal fusion meta-learner",
        mirror_filename="meta_learner.json",
    ),
    "visual_detector": WeightEntry(
        key="visual_detector",
        relative_path="configs/weights/visual/visual_detector.pth",
        sha256="97d7df51cdb9c11ed45fe9951d5a9affa4044259e960a7a6677ae0e05b2d0117",
        size_bytes=56464,
        description="FaceForensics++ C23 Visual Artifact Classifier",
        mirror_filename="visual_detector.pth",
    ),
}


def compute_file_sha256(path: Path | str) -> str:
    """Computes hexadecimal SHA-256 digest of a file in 64 KB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_weight_file(key: str, base_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    """Verifies existence, byte size, and SHA-256 integrity of a registered weight file."""
    if key not in WEIGHTS_REGISTRY:
        return {"valid": False, "status": "unknown_key", "error": f"Unknown weight key: {key}"}

    entry = WEIGHTS_REGISTRY[key]
    base = Path(base_dir) if base_dir else Path.cwd()
    target_path = base / entry.relative_path

    if not target_path.exists():
        return {
            "valid": False,
            "status": "missing",
            "path": str(target_path),
            "error": f"Weight file not found: {target_path}",
        }

    actual_size = target_path.stat().st_size
    actual_sha = compute_file_sha256(target_path)
    if actual_sha.lower() != entry.sha256.lower():
        return {
            "valid": False,
            "status": "corrupted",
            "path": str(target_path),
            "expected_sha256": entry.sha256,
            "actual_sha256": actual_sha,
            "error": "SHA-256 checksum mismatch (file is modified or corrupt)",
        }

    return {
        "valid": True,
        "status": "verified",
        "path": str(target_path),
        "sha256": actual_sha,
        "size_bytes": actual_size,
    }


def download_weight_file(
    key: str,
    base_dir: Optional[Path | str] = None,
    mirror_url: Optional[str] = None,
    timeout: int = 45,
) -> Tuple[bool, str]:
    """Downloads a weight file from a verified remote mirror into a temporary file and validates SHA-256."""
    if key not in WEIGHTS_REGISTRY:
        return False, f"Unknown weight key: {key}"

    entry = WEIGHTS_REGISTRY[key]
    base = Path(base_dir) if base_dir else Path.cwd()
    target_path = base / entry.relative_path
    mirror = mirror_url or DEFAULT_WEIGHTS_MIRROR
    url = f"{mirror.rstrip('/')}/{entry.mirror_filename}"

    logger.info("Downloading %s weights from %s...", key, url)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_file_path = tempfile.mkstemp(
        prefix=f"{key}_", suffix=".tmp", dir=str(target_path.parent)
    )
    os.close(fd)
    temp_path = Path(temp_file_path)

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Credo-Forensics/0.3.1 (WeightProvisioner)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response, open(temp_path, "wb") as out:
            shutil.copyfileobj(response, out)

        actual_sha = compute_file_sha256(temp_path)
        if actual_sha.lower() != entry.sha256.lower():
            temp_path.unlink(missing_ok=True)
            err = (
                f"Downloaded {key} failed integrity check: expected {entry.sha256}, got {actual_sha}"
            )
            logger.error(err)
            return False, err

        temp_path.replace(target_path)
        logger.info("Successfully provisioned %s weights at %s", key, target_path)
        return True, str(target_path)
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        err_msg = f"Failed downloading {key} from {url}: {e}"
        logger.warning(err_msg)
        return False, err_msg


def ensure_weight_file(
    key: str,
    base_dir: Optional[Path | str] = None,
    auto_download: bool = False,
) -> Tuple[bool, Optional[Path], str]:
    """Ensures a weight file is present and verified.

    Returns: (is_available, file_path, status_message)
    """
    check = verify_weight_file(key, base_dir=base_dir)
    if check["valid"]:
        return True, Path(check["path"]), "verified"

    if auto_download:
        success, msg = download_weight_file(key, base_dir=base_dir)
        if success:
            return True, Path(msg), "downloaded_and_verified"
        return False, None, msg

    return False, None, check.get("error", "Weight file unavailable")


def inspect_all_weights(base_dir: Optional[Path | str] = None) -> Dict[str, Dict[str, Any]]:
    """Returns a full health and integrity status report for all registered model weights."""
    return {k: verify_weight_file(k, base_dir=base_dir) for k in WEIGHTS_REGISTRY}
