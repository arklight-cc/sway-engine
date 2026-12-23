"""Replay a list of message batches (rt_events.py) through rt_core (one call; a batch, then advance(now)): frames as JSON lines {"t","pose"}.
For the comparison with the Rust and TypeScript engines run it with RT_RNG=shared RT_OMNI=ggml.
usage: python -I scripts/rt_replay.py <events.jsonl> <out.jsonl> [--seed N] [--self-profile <npz>] [--other-profile <npz>|running] [--lead 0.3]"""
import sys, os, json, base64, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument("events"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0);
ap.add_argument("--self-profile", default="data/rt/prof_self.npz"); ap.add_argument("--other-profile", default="running"); ap.add_argument("--lead", type=float, default=0.3)
args = ap.parse_args(); EV, OUTP = os.path.abspath(args.events), os.path.abspath(args.out)
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rt_core as R
M = R.Models(live=os.environ.get("RT_OMNI") != "ggml")
if M.MH is None:      # GGML Omni: still the torch mouth head
    import torch
    from train_mouth_head import MouthHead
    M.MH = MouthHead(); M.MH.load_state_dict(torch.load(os.environ["MOUTH_HEAD"], weights_only=True)["sd"]); M.MH = M.MH.to(R.dev).eval()
def load_prof(p):
    if p == "running": return R.Profile(dict(np.load("data/rt/prof_default.npz")), running=True, w0=125)
    return R.Profile(dict(np.load(p)))
au_s, au_o, vs, vo, tags = R.Audio(live=False), R.Audio(live=True), R.Vad(), R.Vad(), R.Tags(args.seed)
ps = load_prof(args.self_profile)
if ps.q0 is None: d = dict(np.load("data/rt/prof_self.npz")); ps.q0, ps.q1 = np.float32(d["q0"]), np.float32(d["q1"])
eng = R.Engine(M, R.LiveFeat(M, au_s, mouth=True), R.LiveFeat(M, au_o), ps, load_prof(args.other_profile), vs, vo, tags, seed=args.seed, lead_out=args.lead)
now = 0.0; nfr = 0; tb = time.time()
with open(OUTP, "w") as f:
    for line in open(EV):
        for m in json.loads(line):
            ty = m["type"]
            if ty == "audio":
                x = np.frombuffer(base64.b64decode(m["pcm"]), dtype="<f4").astype(np.float32); a = int(round(float(m["t"]) * R.SR))
                if m.get("stream") == "self": au_s.write(a, x)
                else: au_o.write(a, x); now = max(now, (a + len(x)) / R.SR)
            elif ty == "vad": (vs if m.get("stream") == "self" else vo).__getattribute__("on" if m.get("on") else "off")(float(m["t"]))
            elif ty == "tag": tags.add(float(m["t"]), m.get("end"), m.get("tag"), m.get("w", 1.0))
        for o in R.to_pose(M, eng.advance(now)): f.write(json.dumps(o, separators=(",", ":")) + "\n"); nfr += 1
print(f"rt_replay: {nfr} frames, {now:.1f} s of audio in {time.time() - tb:.1f} s", file=sys.stderr)
