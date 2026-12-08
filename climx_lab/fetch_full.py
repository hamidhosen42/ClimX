"""Selective, resumable download of full-resolution ClimX daily fields.

Fetches only the HDF5 chunks (one chunk = one day map) of the variables/days we
need via HTTP range requests, decodes them (deflate + shuffle), keeps only the
AR6 land cells that the metric scores, and writes them to memmaps:

    data/full_land/<scenario>_<var>.npy   shape (n_days, n_land)
        temperatures: int16, value = round((K - 250) * 100)
        pr:           float32, kg m-2 s-1
    data/full_land/<scenario>_days.npy     source time indices (into the file)
    data/full_land/land_index.npy          flat indices (lat*288+lon) of land cells

Usage: python -m climx_lab.fetch_full JOB [JOB ...]
  JOB = scenario:var[:first_year-last_year], e.g. ssp126:pr  hist:tasmax:1961-2014
"""
from __future__ import annotations

import json
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
import h5py
import numpy as np
import requests

from climx_lab.core import REPO

BASE = "https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_"
FILES = {"hist": "hist_train_1932_2014.nc", "ssp126": "train_ssp126.nc",
         "ssp370": "train_ssp370.nc", "ssp585": "train_ssp585.nc"}
FIRST_YEAR = {"hist": 1932, "ssp126": 2015, "ssp370": 2015, "ssp585": 2015}
OUT = REPO / "data" / "full_land"
NLAT, NLON = 192, 288
MAX_REQ = 8 * 2**20
WORKERS = 10


def land_index() -> np.ndarray:
    p = OUT / "land_index.npy"
    if p.exists():
        return np.load(p)
    import rnNSE
    mask, _ = rnNSE._decode_mask()
    idx = np.flatnonzero(mask.reshape(-1) >= 0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(p, idx)
    return idx


def chunk_index(scn: str, var: str) -> np.ndarray:
    """(n_time, 2) array of [byte_offset, size] for each day, cached on disk."""
    p = OUT / "index" / f"{scn}_{var}.npy"
    if p.exists():
        return np.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    h = h5py.File(fsspec.open(BASE + FILES[scn], block_size=16 * 1024).open(), "r")
    d = h[var]
    assert d.chunks[1] == 1 and d.chunks[2:] == (NLAT, NLON), d.chunks
    assert d.compression == "gzip" and d.shuffle and d.dtype == np.float32
    out = np.zeros((d.shape[1], 2), dtype=np.int64)
    d.id.chunk_iter(lambda c: out.__setitem__(c.chunk_offset[1], (c.byte_offset, c.size)))
    assert (out[:, 1] > 0).all(), "missing chunks"
    np.save(p, out)
    print(f"[index] {scn}:{var} {len(out)} chunks in {time.time()-t:.0f}s", flush=True)
    return out


def decode(raw: bytes) -> np.ndarray:
    b = np.frombuffer(zlib.decompress(raw), dtype=np.uint8)
    return b.reshape(4, -1).T.copy().view(np.float32).reshape(NLAT, NLON)


def encode(var: str, field: np.ndarray, land: np.ndarray):
    x = field.reshape(-1)[land]
    if var == "pr":
        return x.astype(np.float32)
    return np.clip(np.round((x - 250.0) * 100.0), -32768, 32767).astype(np.int16)


class Url:
    """Resolve the HF redirect once; refresh the signed CDN URL on 403/expiry."""
    def __init__(self, url):
        self.url, self.lock, self.final = url, threading.Lock(), None

    def get(self, refresh=False):
        with self.lock:
            if refresh or self.final is None:
                r = requests.head(self.url, allow_redirects=True, timeout=60)
                self.final = r.url
            return self.final


def run_job(scn: str, var: str, years: tuple[int, int] | None, land: np.ndarray):
    idx = chunk_index(scn, var)
    n_time = len(idx)
    days = np.arange(n_time)
    if years:
        # noleap: day i of the file -> year FIRST_YEAR + i // 365
        yr = FIRST_YEAR[scn] + days // 365
        days = days[(yr >= years[0]) & (yr <= years[1])]
    tag = f"{scn}_{var}" + (f"_{years[0]}_{years[1]}" if years else "")
    dtype = np.float32 if var == "pr" else np.int16
    arr_p, done_p = OUT / f"{tag}.npy", OUT / f"{tag}.done.npy"
    arr = np.lib.format.open_memmap(arr_p, mode="r+" if arr_p.exists() else "w+",
                                    dtype=dtype, shape=(len(days), len(land)))
    done = np.load(done_p) if done_p.exists() else np.zeros(len(days), bool)
    np.save(OUT / f"{tag}.days.npy", days)
    todo = np.flatnonzero(~done)
    if not len(todo):
        print(f"[skip] {tag} complete", flush=True)
        return
    # group requested chunks into contiguous byte ranges (sorted by offset)
    order = todo[np.argsort(idx[days[todo], 0])]
    groups, cur, cur_end, cur_bytes = [], [], -1, 0
    for j in order:
        off, sz = idx[days[j]]
        if cur and off == cur_end and cur_bytes + sz <= MAX_REQ:
            cur.append(j); cur_end += sz; cur_bytes += sz
        else:
            if cur:
                groups.append(cur)
            cur, cur_end, cur_bytes = [j], off + sz, sz
    if cur:
        groups.append(cur)
    url = Url(BASE + FILES[scn])
    total = int(idx[days[todo], 1].sum())
    print(f"[fetch] {tag}: {len(todo)} days, {total/1e9:.2f} GB in {len(groups)} requests", flush=True)

    def fetch(g):
        start = int(idx[days[g[0]], 0]); end = int(idx[days[g[-1]], 0] + idx[days[g[-1]], 1]) - 1
        for attempt in range(8):
            try:
                r = requests.get(url.get(refresh=attempt > 0), headers={"Range": f"bytes={start}-{end}"}, timeout=300)
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    break
            except requests.RequestException:
                pass
            time.sleep(min(60, 2 ** attempt))
        else:
            raise RuntimeError(f"failed range {start}-{end}")
        buf, out = r.content, []
        for j in g:
            o = int(idx[days[j], 0]) - start
            out.append((j, encode(var, decode(buf[o:o + int(idx[days[j], 1])]), land)))
        return out

    t0, got, last_save = time.time(), 0, time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        for fut in as_completed([ex.submit(fetch, g) for g in groups]):
            for j, row in fut.result():
                arr[j] = row; done[j] = True
                got += int(idx[days[j], 1])
            if time.time() - last_save > 30:
                arr.flush(); np.save(done_p, done); last_save = time.time()
                el = time.time() - t0
                print(f"  {tag}: {done.mean()*100:5.1f}%  {got/el/1e6:.2f} MB/s  eta {(total-got)/max(got/el,1)/60:.0f} min", flush=True)
    arr.flush(); np.save(done_p, done)
    print(f"[done] {tag} in {(time.time()-t0)/60:.1f} min", flush=True)


def verify_decode():
    """Check our chunk decoder against h5py on one remote chunk."""
    idx = chunk_index("ssp126", "pr")
    url = Url(BASE + FILES["ssp126"]).get()
    off, sz = idx[5]
    raw = requests.get(url, headers={"Range": f"bytes={off}-{off+sz-1}"}, timeout=120).content
    mine = decode(raw)
    h = h5py.File(fsspec.open(BASE + FILES["ssp126"], block_size=256 * 1024).open(), "r")
    ref = h["pr"][0, 5]
    assert np.array_equal(mine, ref), "decoder mismatch"
    print("[verify] decoder matches h5py", float(mine.mean()), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    land = land_index()
    if sys.argv[1] == "verify":
        verify_decode(); sys.exit()
    for job in sys.argv[1:]:
        parts = job.split(":")
        yrs = tuple(int(x) for x in parts[2].split("-")) if len(parts) > 2 else None
        run_job(parts[0], parts[1], yrs, land)
