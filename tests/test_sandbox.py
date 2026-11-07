import pytest

from credo.security.sandbox import run_sandboxed_command, validate_safe_path, validate_safe_url


def test_validate_safe_url_valid():
    assert (
        validate_safe_url("https://www.youtube.com/watch?v=123")
        == "https://www.youtube.com/watch?v=123"
    )
    assert validate_safe_url("http://example.com/video.mp4") == "http://example.com/video.mp4"


def test_validate_safe_url_forbidden_schemes():
    with pytest.raises(ValueError, match="forbidden"):
        validate_safe_url("gopher://evil.com/payload", allow_local_files=False)
    with pytest.raises(ValueError, match="forbidden"):
        validate_safe_url("ftp://server/file", allow_local_files=False)


def test_validate_safe_url_restricted_host():
    with pytest.raises(ValueError, match="restricted"):
        validate_safe_url("http://169.254.169.254/latest/meta-data/")


def test_validate_safe_path_traversal(tmp_path):
    base = tmp_path / "content_lake"
    base.mkdir()
    child = base / "safe.mp4"
    child.touch()
    assert validate_safe_path(child, base_dir=base) == child.resolve()
    with pytest.raises(ValueError, match="escapes"):
        validate_safe_path(tmp_path / "outside.mp4", base_dir=base)


def test_run_sandboxed_command():
    proc = run_sandboxed_command(["python", "-c", "import sys; sys.stdout.write('hello')"])
    assert proc.returncode == 0
    assert proc.stdout == "hello"
