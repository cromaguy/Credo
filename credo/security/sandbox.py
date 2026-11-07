import ipaddress
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

DISALLOWED_SCHEMES = {"file", "gopher", "dict", "ftp", "tftp", "ldap", "data"}
DISALLOWED_HOSTS = {"169.254.169.254", "metadata.google.internal"}


def validate_safe_url(url: str, allow_local_files: bool = True) -> str:
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty")
    if allow_local_files and (Path(cleaned).is_file() or Path(cleaned).is_absolute()):
        validate_safe_path(cleaned)
        return cleaned
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme in DISALLOWED_SCHEMES:
        raise ValueError(f"URL scheme '{scheme}' is forbidden for security")
    if scheme not in {"http", "https"}:
        raise ValueError(f"URL scheme must be http or https, got '{scheme}'")
    hostname = (parsed.hostname or "").lower()
    if hostname in DISALLOWED_HOSTS:
        raise ValueError(f"Access to host '{hostname}' is restricted")
    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_link_local:
            raise ValueError(f"Access to link-local IP '{hostname}' is restricted")
    except ValueError:
        pass
    return cleaned


def validate_safe_path(path: str | Path, base_dir: Optional[Path] = None) -> Path:
    p = Path(path).resolve()
    if "\x00" in str(path):
        raise ValueError("Path contains illegal null bytes")
    if base_dir is not None:
        base = Path(base_dir).resolve()
        try:
            p.relative_to(base)
        except ValueError:
            raise ValueError(f"Path '{p}' escapes base directory '{base}'")
    return p


def run_sandboxed_command(
    cmd: List[str],
    timeout: int = 30,
    capture_output: bool = True,
    cwd: Optional[Path] = None,
    **kwargs: Any,
) -> subprocess.CompletedProcess:
    for arg in cmd:
        if "\x00" in arg:
            raise ValueError("Command argument contains null byte")
    env = os.environ.copy()
    sanitized_env = {
        k: v
        for k, v in env.items()
        if not k.startswith("AWS_SECRET") and not k.startswith("DB_PASSWORD")
    }
    return subprocess.run(
        cmd,
        capture_output=capture_output,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        cwd=str(cwd) if cwd else None,
        env=sanitized_env,
        **kwargs,
    )
