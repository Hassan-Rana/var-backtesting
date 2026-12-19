"""Download and parse files from Kenneth French's data library (Dartmouth, free for research).

Each zip holds one CSV with several tables stacked on top of each other (value-weighted
monthly returns, then equal-weighted, then annual tables …), separated by free-text lines.
`parse_first_table` reads only the first table: a header line followed by rows whose first
cell is a date (YYYYMM for monthly files, YYYYMMDD for daily files). Returns are in percent;
missing values are coded −99.99 or −999.
"""
from __future__ import annotations

import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def download(name: str, dest: Path, retries: int = 4) -> str:
    """Download `<name>_CSV.zip` (cached in `dest`) and return the CSV text."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{name}_CSV.zip"
    if not path.exists():
        for attempt in range(retries):
            try:
                req = urllib.request.Request(BASE + path.name, headers={"User-Agent": "Mozilla/5.0 (research script)"})
                path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
                break
            except OSError:
                if attempt == retries - 1:
                    raise
                time.sleep(10 * (attempt + 1))
    with zipfile.ZipFile(path) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def parse_first_table(text: str) -> pd.DataFrame:
    header, rows = None, []
    for raw in io.StringIO(text):
        cells = [c.strip() for c in raw.strip().split(",")]
        first = cells[0]
        is_date = first.isdigit() and len(first) in (6, 8)
        if header is None:
            if len(cells) > 1 and first == "" and all(c and not _isnum(c) for c in cells[1:]):
                header = cells[1:]
            continue
        if is_date and len(cells) == len(header) + 1:
            rows.append(cells)
        elif rows:
            break                                       # end of the first table
    if header is None or not rows:
        raise ValueError("no table found")
    fmt = "%Y%m" if len(rows[0][0]) == 6 else "%Y%m%d"
    idx = pd.to_datetime([r[0] for r in rows], format=fmt)
    if fmt == "%Y%m":
        idx = idx + pd.offsets.MonthEnd(0)
    data = np.array([[float(x) for x in r[1:]] for r in rows])
    data[(data <= -99.99 + 1e-9)] = np.nan
    return pd.DataFrame(data / 100.0, index=idx, columns=header)


def _isnum(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
