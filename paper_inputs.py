"""Resolve the paper's archived inputs after moving or cloning the repository."""
import hashlib
from pathlib import Path, PureWindowsPath


def local_input(results, recorded):
    """Old manifests contain absolute paths from the machine that ran inference."""
    local = results / PureWindowsPath(recorded).name
    if local.is_file():
        return local
    original = Path(recorded)
    if original.is_absolute() and original.is_file():
        return original
    raise FileNotFoundError(f"Missing paper input: {local}. See README.md for data requirements.")


def check_text_hash(path, expected):
    """Require the recorded bytes, allowing Git's LF/CRLF checkout conversion."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return 'exact'
    lf = data.replace(b'\r\n', b'\n')
    for candidate in (lf, lf.replace(b'\n', b'\r\n')):
        if hashlib.sha256(candidate).hexdigest() == expected:
            return 'line endings'
    raise ValueError(f'SHA-256 mismatch: {path}')
