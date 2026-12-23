"""Mouth-shape regression data from Seamless Interaction (Meta).
Target = 8 mouth channels (train_mouth_head.NAMES) from Seamless movement/FAUValue (30 fps):
  jawOpen<-JawDrop  pucker<-LipPuckerer  funnel<-LipFunneler  smile<-LipCornerPuller  stretch<-LipStretcher
  lowerDown<-LowerLipDepressor  upperUp<-UpperLipRaiser  close<-LipPressor         (z-scored per speaker in training)
Input = Omni W2V L12 at 20 ms, streaming protocol (omni_w2v.omni_native), on the WIN_MIN-minute window of each stream
with the most own speech (vad.jsonl).  mask m = movement is_valid.
Split: session in data/ds_val -> val, else train.  Every speaker of the test list (data/sel_test.txt) is skipped.
usage: python -I scripts/build_mouth_seam.py <out_dir>   (GPU, ~1.5 h for 720 streams)   env WIN_MIN (default 3)
out: <out_dir>/<split>/seam_<stream>.npz   X f16 [n,1024], Y f32 [n,8], m bool [n], spk str"""
import sys, os, glob, json, time, numpy as np, soundfile as sf
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni_w2v import omni_native, load_omni

AU = ["InnerBrowRaiser", "OuterBrowRaiser", "BrowLowerer", "UpperLidRaiser", "CheekRaiser", "LidTightener", "NoseWrinkler", "UpperLipRaiser", "LipCornerPuller", "CheekPuffer", "Dimpler",
      "LipCornerDepressor", "LowerLipDepressor", "ChinRaiser", "LipPuckerer", "LipStretcher", "LipFunneler", "LipTightener", "LipPressor", "LipsParts", "JawDrop", "LipSuck", "JawSideways", "EyesClosed"]
MAP = ["JawDrop", "LipPuckerer", "LipFunneler", "LipCornerPuller", "LipStretcher", "LowerLipDepressor", "UpperLipRaiser", "LipPressor"]
spk = lambda fid: fid.rsplit("_P", 1)[1].rstrip("A"); WIN = float(os.environ.get("WIN_MIN", "3")) * 60

if __name__ == "__main__":
    out = sys.argv[1]; OM = load_omni()
    test = {spk(f) for l in open("data/sel_test.txt") for f in l.split()[1:]}; val = {os.path.basename(f)[:-4] for f in glob.glob("data/ds_val/*.npz")}
    for d in sorted(glob.glob("data/raw*/*/")):
        d = d.rstrip("/\\"); fid = os.path.basename(d)
        if "raw_test" in d or spk(fid) in test: continue
        w = f"{d}/{fid}.wav"; fp = f"{d}/movement/FAUValue.npy"
        if not (os.path.exists(w) and os.path.exists(fp)): continue
        sp = "val" if fid.rsplit("_P", 1)[0] in val else "train"; os.makedirs(f"{out}/{sp}", exist_ok=True); op = f"{out}/{sp}/seam_{fid}.npz"
        if os.path.exists(op): continue
        t0 = time.time(); F = np.load(fp); V = np.load(f"{d}/movement/is_valid.npy")[:, 0] > 0.5; tf = np.arange(len(F)) / 30
        a, sr = sf.read(w, dtype="float32"); a = a.mean(1) if a.ndim > 1 else a; dur = len(a) / sr
        # window with the most own speech
        sec = np.zeros(int(dur) + 1)
        for s in map(json.loads, open(f"{d}/vad.jsonl")): sec[int(s["start"]):int(s["end"]) + 1] = 1
        L = int(min(WIN, dur)); cs = np.r_[0, np.cumsum(sec)]; st = int(np.argmax(cs[L:] - cs[:-L])) if len(sec) > L else 0
        a = resample_poly(a[int(st * sr):int((st + L) * sr)], 1, sr // 16000).astype(np.float32) if sr % 16000 == 0 else resample_poly(a[int(st * sr):int((st + L) * sr)], 16000, sr).astype(np.float32)
        X = omni_native(OM, a); n = len(X); tk = st + 0.02 * np.arange(n) + 0.01
        Y = np.stack([np.interp(tk, tf, F[:, AU.index(c)]) for c in MAP], 1)
        m = np.interp(tk, tf, V.astype(float)) > 0.99; ok = tk <= tf[-1]
        np.savez(op + ".tmp.npz", X=X[ok], Y=Y[ok].astype(np.float32), m=m[ok], spk=np.array(spk(fid))); os.replace(op + ".tmp.npz", op)
        print(sp, fid, int(ok.sum()), "valid %.2f" % m[ok].mean(), "%.0fs" % (time.time() - t0), flush=True)
