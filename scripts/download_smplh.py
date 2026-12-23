"""usage: python download_smplh.py <split> <rawdir> : downloads smplh body_pose/global_orient/translation/is_valid for every recording dir in rawdir -> rawdir/<id>/smplh/<f>.npy"""
import os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
split, raw = sys.argv[1], sys.argv[2]
BASE = f"https://dl.fbaipublicfiles.com/seamless_interaction/improvised/{split}/smplh"
F = ["body_pose", "global_orient", "translation", "is_valid"]
ids = [d for d in sorted(os.listdir(raw)) if os.path.isdir(os.path.join(raw, d))]
def job(fid):
    d = f"{raw}/{fid}/smplh"
    if os.path.exists(f"{d}/.done"): return fid, "skip"
    os.makedirs(d, exist_ok=True)
    for f in F:
        p = f"{d}/{f}.npy"
        for a in range(3):
            try: urllib.request.urlretrieve(f"{BASE}/{f}/{fid}.npy", p + ".part"); os.replace(p + ".part", p); break
            except Exception as e:
                if a == 2: print("FAIL", fid, f, e, flush=True); return fid, "fail"
    open(f"{d}/.done", "w").close(); return fid, "ok"
with ThreadPoolExecutor(6) as ex:
    for i, (fid, st) in enumerate(ex.map(job, ids)): print(i + 1, len(ids), fid, st, flush=True)
