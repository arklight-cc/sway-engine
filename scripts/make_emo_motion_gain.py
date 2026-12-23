"""data/beat_emotion_body.pkl (beat_emo_body.py) -> data/emo_motion_gain.json : per emotion, BEAT speaker-wise ratio emotion/neutral of
motion amount (sd). head = head-on-chest yaw/pitch/roll -> channels 0,1,2 ; torso = spine yaw/pitch/roll -> channels 7,8,9.  usage: python -I scripts/make_emo_motion_gain.py"""
import pickle, json
d = pickle.load(open("data/beat_emotion_body.pkl", "rb"))["res"]
MAP = {"anger": "02_anger", "disgust": "07_disgust", "fear": "06_fear", "happy": "01_happiness", "sad": "03_sadness", "surprise": "05_surprise"}
out = {"_doc": __doc__}
for e, k in MAP.items():
    r = d[k]["ratio"]; out[e] = {"head": [float(x) for x in r["head_sd"]], "torso": [float(x) for x in r["torso_sd"]], "head_speed": float(r["head_speed"][0]), "torso_speed": float(r["torso_speed"][0])}
json.dump(out, open("data/emo_motion_gain.json", "w"), indent=1)
