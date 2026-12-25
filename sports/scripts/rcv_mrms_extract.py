"""Extract hourly MRMS Pass2 values (mm; -3 = no coverage, -1 = missing) at the grid cells of a point list.
Run with the grib venv: ~/.claude/quant-sports/data/rain_cover/venv_grib/bin/python rcv_mrms_extract.py cells.parquet out.parquet [product] [ymd_lo ymd_hi]
cells.parquet has int columns row, col (0.01 deg grid; row 0 = 54.99-55.00N, col 0 = 130.00-129.99W). File stamp = END of the hour."""
import sys, re, gzip, os, numpy as np, pandas as pd, eccodes as ec
from pathlib import Path
from multiprocessing import Pool
MR = Path.home() / ".claude/quant-sports/data/mrms"
def read(f):
    b = gzip.decompress(Path(f).read_bytes())
    h = ec.codes_new_from_message(b)
    try:
        ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
        assert (ni, nj) == (7000, 3500), (ni, nj)
        la1, lo1 = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"), ec.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        assert abs(la1 - 54.995) < 1e-3 and abs(lo1 - 230.005) < 1e-3, (la1, lo1)
        assert ec.codes_get(h, "jScansPositively") == 0 and ec.codes_get(h, "iScansNegatively") == 0
        v = ec.codes_get_values(h).reshape(nj, ni)
    finally:
        ec.codes_release(h)
    return v
R = C = None
def init(r, c):
    global R, C; R, C = r, c
def one(f):
    st = re.search(r"(\d{8})-(\d{6})", f.name).groups()
    try:
        return "".join(st), read(f)[R, C].astype("float32")
    except Exception as e:
        return "".join(st), repr(e)
if __name__ == "__main__":
    cells = pd.read_parquet(sys.argv[1])[["row", "col"]].drop_duplicates().reset_index(drop=True)
    prod = sys.argv[3] if len(sys.argv) > 3 else "MultiSensor_QPE_01H_Pass2_00.00"
    fs = sorted((MR / prod).glob("*.grib2.gz"))
    if len(sys.argv) > 5:
        fs = [f for f in fs if sys.argv[4] <= re.search(r"(\d{8})-", f.name).group(1) <= sys.argv[5]]
    with Pool(3, init, (cells.row.values, cells.col.values)) as p:
        res = p.map(one, fs, chunksize=4)
    bad = [(k, v) for k, v in res if isinstance(v, str)]; good = [(k, v) for k, v in res if not isinstance(v, str)]
    print("files", len(fs), "bad", bad[:5], len(bad), "cells", len(cells))
    M = pd.DataFrame(np.stack([v for _, v in good], 1), columns=[k for k, _ in good])
    out = pd.concat([cells, M], axis=1)
    out.to_parquet(sys.argv[2])
