"""Download the full CUAD dataset (contracts + annotations) from the official repo.

Usage:
    python data/fetch_data.py
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/The-Atticus-Project/cuad/raw/main/data.zip"
RAW = Path("data/raw")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "cuad_data.zip"
    if not archive.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(RAW / "cuad")
    print(f"CUAD ready in {RAW / 'cuad'}")


if __name__ == "__main__":
    main()
