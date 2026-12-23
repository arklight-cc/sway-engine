"""MediaPipe FaceLandmarker blendshapes (52) + head pose per frame (every STEP frames).  
usage: python -I scripts/mp_blend.py <part> <nparts> <video_dir> <out_dir>      all *.EXT in video_dir (env EXT, default mp4; STEP, default 2); needs models/face_landmarker.task"""
import sys, os, glob, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
part, npart, vd, od = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]; STEP = int(os.environ.get("STEP", "2")); os.makedirs(od, exist_ok=True)
hc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
vids = sorted(glob.glob(f"{vd}/**/*." + os.environ.get("EXT", "mp4"), recursive=True))[part::npart]
for vid in vids:
    out = f"{od}/{os.path.splitext(os.path.basename(vid))[0]}.npz"
    if os.path.exists(out): continue
    cap = cv2.VideoCapture(vid); N = int(cap.get(7)); boxes = []
    for i in range(0, N, max(1, N // 12)):
        cap.set(1, i); ok, f = cap.read()
        if not ok: continue
        d = hc.detectMultiScale(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(60, 60))
        if len(d): boxes.append(max(d, key=lambda b: b[2] * b[3]))
    H, W = int(cap.get(4)), int(cap.get(3))
    if boxes:
        b = np.median(np.array(boxes), 0); cx, cy, s = int(b[0] + b[2] / 2), int(b[1] + b[3] / 2), int(max(b[2], b[3]) * 1.8)
        s = min(s, W // 2, H // 2); x0 = max(0, min(W - 2 * s, cx - s)); y0 = max(0, min(H - 2 * s, cy - s))
    else: x0, y0, s = 0, 0, min(W, H) // 2
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path="models/face_landmarker.task"), running_mode=vision.RunningMode.VIDEO, output_facial_transformation_matrixes=True, output_face_blendshapes=True, num_faces=1))
    cap.set(1, 0); idx = []; bs = []; pose = []; names = None
    for i in range(N):
        if i % STEP: 
            if not cap.grab(): break
            continue
        ok, f = cap.read()
        if not ok: break
        c = cv2.cvtColor(f[y0:y0 + 2 * s, x0:x0 + 2 * s], cv2.COLOR_BGR2RGB); r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(c)), int(i * 1000 / 30))
        idx.append(i)
        if r.face_blendshapes:
            names = [q.category_name for q in r.face_blendshapes[0]]; bs.append([q.score for q in r.face_blendshapes[0]])
            R = np.array(r.facial_transformation_matrixes[0])[:3, :3]; R = R / np.linalg.norm(R, axis=0)
            pose.append([np.degrees(np.arctan2(-R[1, 2], R[2, 2])), np.degrees(np.arcsin(np.clip(R[0, 2], -1, 1))), np.degrees(np.arctan2(-R[0, 1], R[0, 0]))])
        else: bs.append([np.nan] * 52); pose.append([np.nan] * 3)
    lm.close(); bs = np.array(bs, np.float32)
    np.savez(out, idx=np.array(idx), bs=bs, pose=np.array(pose, np.float32), names=np.array(names if names else []), n=N, crop=np.array([x0, y0, 2 * s]))
    print(os.path.basename(vid), N, "detected %.3f" % np.isfinite(bs[:, 0]).mean(), flush=True)
