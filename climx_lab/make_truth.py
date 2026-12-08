import sys, time
from climx_lab.core import *
variant = sys.argv[1] if len(sys.argv) > 1 else "lite"
for s in ["ssp370", "ssp126", "ssp585"]:
    t = time.time()
    ds = open_scenario(s, variant)[INDEX_VARS].load()
    idx = compute_indices(ds, variant)
    idx.to_netcdf(REPO / "cache" / f"truth_idx_{s}_{variant}.nc")
    print(s, dict(idx.sizes), f"{time.time()-t:.0f}s", flush=True)
