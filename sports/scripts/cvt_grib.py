"""Shared NOAA code for the cover_temp forecaster: HRRR (AWS noaa-hrrr-bdp-pds) and NBM (noaa-nbm-grib2-pds) 2 m temperature by byte range,
decode, and point -> grid cell. Run with ~/.claude/quant-sports/data/rain_cover/venv_grib/bin/python. All temperatures leave here in degrees F."""
import re, time, threading, datetime as dt, numpy as np, requests, eccodes as ec
from email.utils import parsedate_to_datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
HB = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"; NB = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
_L = threading.local(); UTC = dt.timezone.utc
def ses():
    if not hasattr(_L, "s"):
        _L.s = requests.Session(); _L.s.mount("https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=.5, status_forcelist=[500, 502, 503, 504])))
    return _L.s
def getr(u, **k):
    for i in range(5):
        try:
            r = ses().get(u, timeout=60, **k)
            if r.status_code in (200, 206): return r
            if r.status_code in (403, 404): return None
        except requests.RequestException: _L.__dict__.pop("s", None)
        time.sleep(1 + 2 * i)
    return None
def hrrr_url(run, f): return f"{HB}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{f:02d}.grib2"
def nbm_url(run, f): return f"{NB}/blend.{run:%Y%m%d}/{run:%H}/core/blend.t{run:%H}z.core.f{f:03d}.co.grib2"
def messages(url, pats):
    """{name: (grib bytes, S3 Last-Modified epoch)} for the idx lines matching each regex in pats; None if the file is not there."""
    r = getr(url + ".idx")
    if r is None: return None
    ls = r.text.strip().splitlines(); off = [int(l.split(":")[1]) for l in ls]; out = {}
    for k, p in pats.items():
        hit = [i for i, l in enumerate(ls) if re.search(p, l)]
        if len(hit) != 1: continue
        i = hit[0]; end = off[i + 1] - 1 if i + 1 < len(off) else ""
        rr = getr(url, headers={"Range": f"bytes={off[i]}-{end}"})
        if rr is None or rr.content[:4] != b"GRIB" or rr.content[-4:] != b"7777": continue
        out[k] = (rr.content, parsedate_to_datetime(rr.headers["Last-Modified"]).timestamp())
    return out
def decode(b):
    """-> 2-D array [j, i] in grid order. NBM scans alternate rows in opposite directions (scanningMode 80): un-flip, then prove rows are smooth."""
    h = ec.codes_new_from_message(b); nj, ni = ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni")
    v = ec.codes_get_values(h).reshape(nj, ni).astype("float64")
    if ec.codes_get(h, "alternativeRowScanning"): v[1::2] = v[1::2, ::-1].copy()
    ec.codes_release(h)
    a, c = v[nj // 4:3 * nj // 4:2].ravel(), v[nj // 4 + 1:3 * nj // 4 + 1:2].ravel(); n = min(len(a), len(c))
    if a.std() > 0 and np.corrcoef(a[:n], c[:n])[0, 1] < .9: raise ValueError(f"row scanning wrong, r = {np.corrcoef(a[:n], c[:n])[0, 1]:.3f}")
    return v
class Lambert:
    """Spherical Lambert conformal grid from the GRIB header (tangent or secant)."""
    def __init__(s, lat1, lon1, lad, lov, l1, l2, dx, ni, nj, R=6371229.0):
        r = np.radians; s.ni, s.nj, s.dx, s.R, s.lov = ni, nj, dx, R, lov
        s.n = np.sin(r(l1)) if abs(l1 - l2) < 1e-9 else np.log(np.cos(r(l1)) / np.cos(r(l2))) / np.log(np.tan(np.pi / 4 + r(l2) / 2) / np.tan(np.pi / 4 + r(l1) / 2))
        s.F = np.cos(r(l1)) * np.tan(np.pi / 4 + r(l1) / 2) ** s.n / s.n; s.r0 = R * s.F / np.tan(np.pi / 4 + r(lad) / 2) ** s.n
        s.x0, s.y0 = 0., 0.; s.x0, s.y0 = s._xy(lat1, lon1)
    def _xy(s, lat, lon):
        rho = s.R * s.F / np.tan(np.pi / 4 + np.radians(lat) / 2) ** s.n; th = s.n * np.radians((np.asarray(lon) - s.lov + 180) % 360 - 180)
        return rho * np.sin(th) - s.x0, s.r0 - rho * np.cos(th) - s.y0
    def ij(s, lat, lon):
        """fractional (j, i)"""
        x, y = s._xy(lat, lon); return y / s.dx, x / s.dx
def grid_of(b):
    h = ec.codes_new_from_message(b); g = lambda k: ec.codes_get(h, k)
    assert g("gridType") == "lambert" and g("jScansPositively") == 1
    R = 6371229.0 if g("shapeOfTheEarth") == 6 else (float(g("scaledValueOfRadiusOfSphericalEarth")) / 10 ** g("scaleFactorOfRadiusOfSphericalEarth") if g("shapeOfTheEarth") == 1 else None)
    L = Lambert(g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees"), g("LaDInDegrees"), g("LoVInDegrees"), g("Latin1InDegrees"), g("Latin2InDegrees"),
                g("DxInMetres"), g("Ni"), g("Nj"), R)
    ec.codes_release(h); return L
HRRR = Lambert(21.138123, 237.280472, 38.5, 262.5, 38.5, 38.5, 3000., 1799, 1059)
NBM = Lambert(19.229, 233.723448, 25., 265., 25., 25., 2539.703, 2345, 1597, 6371200.0)
def cells(L, lat, lon):
    j, i = L.ij(np.asarray(lat, float), np.asarray(lon, float)); j, i = np.rint(j).astype(int), np.rint(i).astype(int)
    assert ((j >= 0) & (j < L.nj) & (i >= 0) & (i < L.ni)).all(), "point outside grid"
    return j, i
K2F = lambda k: (k - 273.15) * 1.8 + 32
T2 = r":TMP:2 m above ground:[^:]*:(ENS=[^:]*)?$"
