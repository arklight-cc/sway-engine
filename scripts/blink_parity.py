"""The blink-shape generator in Rust against the numpy one (same Mulberry seed): python -I scripts/blink_parity.py <sway_engine.exe> <engine dir> [n 3000]"""
import sys, os, json, subprocess, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from blink_gen import NpGen
class Mulberry:      # = rt_core.Mulberry (that module loads every model)
    def __init__(s, seed): s.a = int(seed) & 0xFFFFFFFF
    def random(s):
        M_ = 0xFFFFFFFF; s.a = (s.a + 0x6D2B79F5) & M_; a = s.a; t = ((a ^ (a >> 15)) * (a | 1)) & M_; t = ((t + (((t ^ (t >> 7)) * (t | 61)) & M_)) & M_) ^ t; return ((t ^ (t >> 14)) & M_) / 4294967296.0
    def categorical(s, p):
        u = s.random(); c = 0.0
        for i, v in enumerate(p):
            c += float(v)
            if u < c: return i
        return len(p) - 1
exe, d = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
R = [np.array(json.loads(l)) for l in subprocess.run([exe, "blinks", str(n), "--seed", "7", "--engine-dir", d], capture_output=True, text=True, check=True).stdout.splitlines()]
g, r = NpGen(torch.load("data/blink_gen.pt", weights_only=True)["sd"]), Mulberry(7); P = [g.shape(r) for _ in range(n)]
same = [len(a) == len(b) for a, b in zip(R, P)]; print(f"{n} blinks: same length {np.mean(same):.4f}; max |difference| {max(np.abs(a - b).max() if len(a) else 0 for a, b, s in zip(R, P, same) if s):.2e}; first mismatch at {same.index(False) if False in same else None}")
