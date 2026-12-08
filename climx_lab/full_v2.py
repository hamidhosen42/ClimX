"""Full-resolution SSP2-4.5 run with the experiment model (climx_lab.exp.run_block) over all land cells.

    python -m climx_lab.full_v2 OUTNAME key=val ...   (same keys as climx_lab.exp; block=400 workers=5)
Writes submissions/OUTNAME_land.npz; then: python -m climx_lab.assemble submit OUTNAME
"""
import sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from climx_lab import full_pipeline as F
from climx_lab.exp import run_block
from climx_lab.core import INDEX_COLS, REPO

def main():
    name = sys.argv[1]
    cfg = dict(tf="v1", K=50, Kp=50, tmode="annual", vscale=False, pmode="scale", block=400, workers=5)
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        cfg[k] = eval(v) if k not in ("tmode", "pmode", "tf", "comp") else v
    land = np.load(F.LAND / "land_index.npy")
    pool, ptf, tgt_tf, yrs, order = F.analog_plan("ssp245", max(cfg["K"], cfg["Kp"]), cfg["tf"], cfg.get("aw", 0.0), cfg.get("tw", 0.0))
    cfg["pc"], cfg["tc"] = F.LAST_COMPONENTS_TAU if cfg.get("comp") == "tau" else F.LAST_COMPONENTS
    print(f"cfg { {k: v for k, v in cfg.items() if k not in ('pc', 'tc')} } | pool {len(pool)} | target {yrs[0]}-{yrs[-1]}", flush=True)
    blocks = [np.arange(i, min(i + cfg["block"], len(land))) for i in range(0, len(land), cfg["block"])]
    pred = {n: np.zeros((86, len(land)), np.float32) for n in INDEX_COLS}
    t0 = time.time(); done = 0
    bdir = REPO / "cache" / "full_v2" / name
    bdir.mkdir(parents=True, exist_ok=True)
    todo = []
    for i, b in enumerate(blocks):                      # resume: reuse finished blocks
        bp = bdir / f"block_{i}.npz"
        if bp.exists():
            z = np.load(bp)
            for n in INDEX_COLS:
                pred[n][:, b] = z[n]
            done += 1
        else:
            todo.append((i, b))
    print(f"resuming: {done} blocks cached, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        futs = [ex.submit(run_block, (b, pool, ptf, tgt_tf, order, "ssp245", cfg, i)) for i, b in todo]
        for f in futs:
            i, cells, res, _, dt = f.result()
            np.savez(bdir / f"block_{i}.npz", **res)
            for n in INDEX_COLS:
                pred[n][:, cells] = res[n]
            done += 1
            print(f"  block {done}/{len(blocks)} ({dt:.0f}s), elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    np.savez_compressed(REPO / "submissions" / f"{name}_land.npz", land=land, **pred)
    print("saved", name, flush=True)

if __name__ == "__main__":
    main()
