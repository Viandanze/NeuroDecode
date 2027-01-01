#!/usr/bin/env python3
"""Parallel download of PhysioNet eegmmidb EDFs (S001-S010, runs 4/8/12) into MNE cache layout.

v2: AWS Open Data S3 mirror (4-5x faster than physionet.org) + strict size check
(complete EDFs are 2.5-2.6 MB; anything smaller is a partial download and gets re-fetched).

Usage:
    python scripts/download_eegbci.py            # S001-S010, runs 4/8/12
    python scripts/download_eegbci.py 4 5 6      # custom run list
"""
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Repo-relative: <repo>/data/MNE-eegbci-data/files/eegmmidb/1.0.0
BASE = Path(__file__).resolve().parent.parent / "data" / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"
URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/{s}/{s}R{r:02d}.edf"
MIN_COMPLETE = 2_400_000  # complete files are ~2.55-2.6 MB
SUBJECTS = range(1, 11)
DEFAULT_RUNS = (4, 8, 12)


def fetch(item):
    s, r, dest = item
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    url = URL.format(s=s, r=r)
    curl = shutil.which("curl")
    for attempt in range(3):
        p = subprocess.run([curl, "-s", "-f", "-o", str(tmp), "--max-time", "600", url],
                           capture_output=True)
        if p.returncode == 0 and tmp.exists() and tmp.stat().st_size >= MIN_COMPLETE:
            tmp.replace(dest)  # atomic: only complete files land at final name
            return f"{s}R{r:02d} OK {dest.stat().st_size}"
    return f"{s}R{r:02d} FAIL (attempt {attempt + 1})"


def main(runs=DEFAULT_RUNS):
    if shutil.which("curl") is None:
        raise SystemExit("curl not found on PATH; install curl or download the EDFs with mne.datasets.eegbci.")

    todo = []
    for subj in SUBJECTS:
        s = f"S{subj:03d}"
        for r in runs:
            dest = BASE / s / f"{s}R{r:02d}.edf"
            if not (dest.exists() and dest.stat().st_size >= MIN_COMPLETE):
                todo.append((s, r, dest))

    print(f"to download: {len(todo)}", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=10) as ex:
            for msg in ex.map(fetch, todo):
                print(msg, flush=True)

    n_ok = 0
    for subj in SUBJECTS:
        for r in runs:
            f = BASE / f"S{subj:03d}" / f"S{subj:03d}R{r:02d}.edf"
            if f.exists() and f.stat().st_size >= MIN_COMPLETE:
                n_ok += 1
    print(f"DONE. {n_ok}/{len(list(SUBJECTS)) * len(runs)} files complete", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download PhysioNet eegmmidb EDFs (S001-S010) into MNE cache layout.")
    ap.add_argument("runs", nargs="*", type=int, default=list(DEFAULT_RUNS),
                    help="EEG runs to download (default: 4 8 12 = left/right fist motor imagery)")
    main(tuple(ap.parse_args().runs))
