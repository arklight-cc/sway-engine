"""Compare two frame files (JSON lines {"t","pose"} from sway_engine replay, rt_replay.py, ts/bench/rt_replay.ts): per-channel max / mean abs diff, first frame that differs.
usage: python -I scripts/rt_frames_diff.py <a.jsonl> <b.jsonl> [--tol 0.002]"""
import sys, json, numpy as np
def flat(o, p=""): return {k2: v2 for k, v in o.items() for k2, v2 in flat(v, p + k + ".").items()} if isinstance(o, dict) else {p[:-1]: o}
load = lambda f: [{"t": o["t"], "p": flat(o["pose"])} for o in map(json.loads, filter(str.strip, open(f)))]
A, B = load(sys.argv[1]), load(sys.argv[2])
tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.002
n = min(len(A), len(B)); print(f"frames {len(A)} / {len(B)}; t equal: {all(abs(A[i]['t'] - B[i]['t']) < 1e-6 for i in range(n))}")
keys = list(A[0]["p"]); worst = []
for k in keys:
    a = np.array([A[i]["p"][k] for i in range(n)]); b = np.array([B[i]["p"].get(k, np.nan) for i in range(n)]); d = np.abs(a - b)
    bad = np.nonzero(d > tol)[0]; worst.append((k, d.max(), d.mean(), int(bad[0]) if len(bad) else None))
for k, mx, mn, fb in sorted(worst, key=lambda x: -x[1]): print(f"  {k:18s} max {mx:.4f} mean {mn:.5f} first>{tol}: {'-' if fb is None else '%d (t %.2f)' % (fb, A[fb]['t'])}")
