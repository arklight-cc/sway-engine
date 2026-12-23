"""Tag control for the avatar. Tags at the start of a line's text: [happy] [angry:0.6] [sad] [surprised] [fear] [disgust] [neutral] [thinking] [sulk]
What a tag does (rt_core.Tags, face_shift, frown; all amounts learned from data):
  emotion e with strength s -> (1) the emotion probability used for the amount of head / body motion (data/emo_motion_gain.json) is pulled
      to s*onehot(e) + (1-s)*neutral; (2) smile / brow channels are shifted by s*shift[e] (data/emo_face_effect.json).
  thinking -> head / body motion scaled by the ratio measured in mid-turn pauses, and the measured mean shifts of head pitch / gaze / brow / smile
      (data/tag_levels.json); gaze goes to one side by the measured |gaze x| increase (side chosen per event).
The measured face shifts are hardly visible (acted corpora move brows and mouth corners very little). Direction and the ratios between emotions stay
  from data; the visible size is a style knob per part: TAG_BROW_K (brows, 12), TAG_MOUTH_K (mouth-corner frown, 40, data/emo_mouth_effect.json), TAG_FACE_K (smile, 1).
sulk -> NOT measured (no corpus has it); composed from measured parts: sad (motion amount + face) + contempt face (brows, frown) + the
  thinking gaze aversion (|gaze x| of mid-turn pauses), all at the tag strength.
Timing (measured in Seamless): ramp on over TAG_ON (0.6 s), held to the segment end + TAG_HOLD (1.0 s), ramp off over TAG_OFF (0.8 s);
a following tag on the same speaker takes over from where the ramp is.
"""
import re, json, os, numpy as np
EMS = ["neutral", "anger", "disgust", "fear", "happy", "sad", "surprise"]
ALIAS = {"angry": "anger", "anger": "anger", "happy": "happy", "joy": "happy", "sad": "sad", "surprised": "surprise", "surprise": "surprise",
         "fear": "fear", "scared": "fear", "disgust": "disgust", "neutral": "neutral", "thinking": "thinking", "think": "thinking",
         "sulk": "sulk", "sulky": "sulk", "pout": "sulk"}
TAG_RE = re.compile(r"\[([a-zA-Z]+)(?::([0-9.]+))?\]")
def parse(text):
    """'[angry:0.6]text' -> [('anger', 0.6)], 'text' (tags removed)"""
    tags = [(ALIAS[m.group(1).lower()], float(m.group(2) or 1.0)) for m in TAG_RE.finditer(text) if m.group(1).lower() in ALIAS]
    return tags, TAG_RE.sub("", text).strip()
def _k(c): return float(os.environ.get("TAG_BROW_K", "12")) if c in (11, 12, 13) else float(os.environ.get("TAG_FACE_K", "1"))
