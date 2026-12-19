"""Fetch the public Zenodo file in resumable ranges and verify the release digest."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SIZE = 37479271148
MD5 = "bfba2224b6540e1390a579569b475510"
FILE = "SPICE-2.0.1.hdf5"
BASE = "https://zenodo.org/api/records/10975225"
CHUNK = 64 * 2**20


def fetch(path, i):
    first = i * CHUNK
    end = min(SIZE, first + CHUNK)
    chunk = path / f"{i:04d}.part"
    for trial in range(7):
        offset = chunk.stat().st_size if chunk.exists() else 0
        lo = first + offset
        if lo == end:
            return chunk
        if lo > end:
            raise ValueError(chunk)
        req = urllib.request.Request(
            BASE + "/files/" + FILE + "/content",
            headers={
                "Range": f"bytes={lo}-{end - 1}",
                "User-Agent": "MolNex benchmark (public dataset download)",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=110) as r:
                if r.status != 206 or r.headers["Content-Range"] != f"bytes {lo}-{end - 1}/{SIZE}":
                    raise ValueError("Server returned another region")
                with chunk.open("ab") as f:
                    while v := r.read(512 * 1024):
                        f.write(v)
            if chunk.stat().st_size == end - first:
                return chunk
        except (OSError, urllib.error.URLError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404):
                raise
            delay = min(2 ** (trial + 1), 90)
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                delay = max(delay, int(error.headers.get("Retry-After", "60")))
            print(i, trial, str(error), delay, flush=True)
            time.sleep(delay)
    raise RuntimeError(chunk)


def run(dst, temp, threads):
    if not 1 <= threads <= 8:
        raise ValueError("Thread count")
    dst.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=True)
    metadata = dst / "record.json"
    if not metadata.exists():
        with urllib.request.urlopen(BASE, timeout=90) as f:
            metadata.write_bytes(f.read())
    meta = json.loads(metadata.read_bytes())["files"][0]
    if meta["key"] != FILE or meta["size"] != SIZE or meta["checksum"] != "md5:" + MD5:
        raise ValueError(meta)
    target = dst / FILE
    if target.exists():
        with target.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != MD5:
                raise ValueError("Different MD5")
        return
    start = time.monotonic()
    n = (SIZE + CHUNK - 1) // CHUNK
    files = {}
    with ThreadPoolExecutor(threads) as pool:
        jobs = {pool.submit(fetch, temp, i): i for i in range(n)}
        for j, fut in enumerate(as_completed(jobs), 1):
            i = jobs[fut]
            files[i] = fut.result()
            if j < 8 or j % 8 == 0 or j == n:
                print(j, n, i, round(time.monotonic() - start, 1), flush=True)
    combined = dst / (FILE + ".part")
    h = hashlib.md5(usedforsecurity=False)
    h2 = hashlib.sha256()
    with combined.open("wb") as out:
        for i in range(n):
            b = files[i].read_bytes()
            out.write(b)
            h.update(b)
            h2.update(b)
    if h.hexdigest() != MD5 or combined.stat().st_size != SIZE:
        raise ValueError("Bad SPICE download")
    combined.replace(target)
    (dst / "source.sha256").write_text(f"{h2.hexdigest()}  {FILE}\n")
    print("verified", target, SIZE, h.hexdigest(), h2.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst", type=Path)
    p.add_argument("temp", type=Path)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    run(a.dst, a.temp, a.threads)
