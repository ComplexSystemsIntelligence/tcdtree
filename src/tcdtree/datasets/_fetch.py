"""Local data folder and verified downloads."""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Optional

__all__ = ["data_home", "fetch", "sha256_of"]


def data_home(path: Optional[str] = None) -> Path:
    """Folder for downloaded data sets.

    ``path``, else the environment variable ``TCDTREE_DATA``, else
    ``~/.cache/tcdtree``.  The folder is created if needed.
    """
    p = Path(path or os.environ.get("TCDTREE_DATA") or Path.home() / ".cache" / "tcdtree").expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, filename: str, sha256: Optional[str] = None, home: Optional[str] = None,
          verbose: bool = True, strict: bool = False) -> Path:
    """Download ``url`` once into the data folder and verify its SHA-256.

    A file that is already present is reused.  A checksum mismatch raises with
    ``strict=True`` and otherwise gives a warning (results may then differ from
    those of the paper).
    """
    target = data_home(home) / filename
    if not target.exists():
        if verbose:
            print(f"[tcdtree] downloading {url}", file=sys.stderr)
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh)
        tmp.replace(target)
    if sha256 is not None:
        got = sha256_of(target)
        if got != sha256:
            msg = (f"{target.name}: SHA-256 {got} differs from the archive used in the paper ({sha256}); "
                   "results may differ from the published ones")
            if strict:
                raise ValueError(msg)
            import warnings
            warnings.warn(msg, stacklevel=2)
    return target
