"""Mean and sd of the 46 prosody features over the training pairs -> data/hand_stats.npz (mu, sd [46]). Run after build_targets2.py.
usage: python -I scripts/make_stats.py"""
import glob, os, numpy as np
A = [np.load(f"data/ds_train/{os.path.basename(f)}")[f"{s}_hand"].astype(np.float32) for f in sorted(glob.glob("data/tgt2_train/*.npz")) for s in "AB"]
A = np.concatenate(A); np.savez("data/hand_stats.npz", mu=A.mean(0), sd=A.std(0) + 1e-6); print("data/hand_stats.npz", A.shape)
