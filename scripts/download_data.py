"""Download the livedoor news corpus and convert it to one CSV.

The corpus (RONDHUIT, CC BY-ND 2.1 JP) is downloaded at run time and never
committed. Each article file is: URL, date, title, then the body.

Usage:
    python scripts/download_data.py
"""
from __future__ import annotations

import csv
import io
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.rondhuit.com/download/ldcc-20140209.tar.gz"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "ldcc-20140209.tar.gz"
OUT = ROOT / "data" / "livedoor.csv"


def download() -> None:
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} …")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        RAW.write_bytes(resp.read())


def parse_article(text: str) -> tuple[str, str, str] | None:
    lines = text.splitlines()
    if len(lines) < 4:
        return None
    url, date, title = lines[0].strip(), lines[1].strip(), lines[2].strip()
    body = "\n".join(line.strip() for line in lines[3:] if line.strip())
    return date, title, body


def convert() -> int:
    rows = []
    with tarfile.open(RAW, "r:gz") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            # text/<category>/<category>-<id>.txt  (skip LICENSE.txt / README files)
            if len(parts) != 3 or not member.isfile() or not parts[2].startswith(parts[1]):
                continue
            raw = tar.extractfile(member)
            if raw is None:
                continue
            parsed = parse_article(io.TextIOWrapper(raw, encoding="utf-8").read())
            if parsed:
                date, title, body = parsed
                rows.append((parts[1], date, title, body))
    rows.sort()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "date", "title", "body"])
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    download()
    n = convert()
    print(f"Wrote {n} articles to {OUT.relative_to(ROOT)}")
