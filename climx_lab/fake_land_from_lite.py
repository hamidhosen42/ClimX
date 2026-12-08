"""Build a full_land-format store from lite data (all 216 cells = 'land') to test full_pipeline."""
import numpy as np
from pathlib import Path
from climx_lab.core import open_scenario, REPO
from climx_lab.fetch_full import encode
OUT = REPO / "cache" / "fake_land"; OUT.mkdir(parents=True, exist_ok=True)
land = np.arange(216); np.save(OUT / "land_index.npy", land)
def dump(tag, da, first_file_year, years=None):
    yrs = da.time.dt.year.values
    file_first = first_file_year
    # emulate the file's day index: (year - first_file_year)*365 + doy
    days = (yrs - file_first) * 365 + da.time.dt.dayofyear.values - 1
    if years:
        keep = (yrs >= years[0]) & (yrs <= years[1]); da, days = da.isel(time=keep), days[keep]
    v = tag.split("_")[1]
    arr = np.stack([encode(v, f, land) for f in da.transpose("time", "lat", "lon").values])
    np.save(OUT / f"{tag}.npy", arr); np.save(OUT / f"{tag}.days.npy", days)
h = open_scenario("hist").sel(time=slice("1932", "2014"))
for v in ("tasmax", "tasmin", "pr"):
    dump(f"hist_{v}_1961_2014", h[v].load(), 1932, (1961, 2014))
    for s in ("ssp126", "ssp370", "ssp585"):
        dump(f"{s}_{v}", open_scenario(s)[v].load(), 2015)
dump("ssp370_tas_2015_2024", open_scenario("ssp370")["tas"].load(), 2015, (2015, 2024))
print("ok", sorted(p.name for p in OUT.glob("*.npy"))[:6])
