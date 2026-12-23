# Rebuilding the weights from the start

This makes the released weights (`engine.bin`, `engine.json`, `omni/omni12_f16.gguf`) in order, from getting the data.
Unless noted, run the commands from the top of the repository, in bash (Git Bash on Windows).

[日本語](TRAINING.ja.md)

## 1. How it works

```
two voices (16 kHz)
  -> audio features: layer 12 of Omnilingual W2V 300M (1024 dimensions) + 46 prosody features
  -> motion model (prior): picks "motion tokens" by probability every 0.96 s
  -> tokenizer (VQ): turns the tokens back into a path of 36 points (37.5 Hz)
  -> blinks, eyelids, mouth, smile, emotion, finishing
  -> named numeric channels
```

- **Time steps**: audio features come every 80 ms; motion has 3 points per 80 ms frame (37.5 Hz).
- **Omnilingual is computed as a stream**: each 0.4 s block sees only 4 s of past and 0.5 s of future audio. Training does the same.
- **Tokenizer**: a path of about 1 s is split into its size (16 levels) and its shape (a residual VQ of 4 stages). There are two sets: head and body (K=256), and face (K=128).
- **Prior**: a GRU of 2 layers (384). Its inputs are both voices' features (−0.96 to +0.48 s), who is speaking, and the present pose and speed. The previous tokens are not given.
- **Hiding the other voice**: in a real conversation, what the other person says next has not arrived when the motion is made. Training also shows only what is known at that moment (0.3 s before display) (`vq8_lib.live_other_mask`).
- **Blinks**: one model predicts when they happen (`eyes9_train.py`), and another makes a new shape each time (`blink_gen.py`). No recorded blink goes into the weights.
- **Mouth**: predicted directly from the avatar's own voice features (`train_mouth_head.py`). How far it opens is also multiplied by loudness.
- **Emotion**: the voice is sorted into 7 emotions, which change how much the head and body move by ratios measured in BEAT. A tag overrides the emotion and also shifts the brows, mouth and smile (`tags.py`).
- **Finishing settings**: the released values are in `STD` in `rt_core.py`. Environment variables of the same names change them.
- **Test speakers** are never used for training or for choosing a model.

## 2. What you need

- Python 3.10. Versions used: numpy 2.2.6, scipy 1.15.3, torch 2.6.0 (CUDA 12.4), transformers 5.20.2, scikit-learn 1.7.2, librosa 0.11.0, numba 0.68.1, soundfile 0.14.0, huggingface_hub 2.7.0, mediapipe 1.3.0, opencv 5.1.0, matplotlib 3.10.9
- an NVIDIA GPU (6 GB is enough) and 32 GB of memory
- about 250 GB of free space (79 GB of it for BEAT)
- what the engine's build needs (README, "Running it")

All data goes under `data/`. Large folders can be on another disk, with a link.

## 3. Get the data

| Data | From | Put it in | Used for |
|---|---|---|---|
| Seamless Interaction | the scripts below | `data/raw*` | all motion |
| Omnilingual W2V 300M | `omniASR-W2V-300M.pt` at https://huggingface.co/facebook/omniASR-W2V-300M | `data/models/omni_w2v_300m/` | audio features |
| otoSpeech | https://huggingface.co/datasets/otoearth/otoSpeech-video-full-duplex-21h | `data/otospeech/repo/` | ordinary speech ("neutral") for the emotion classifier |
| JVNV | https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus | `data/dl_jvnv/x/jvnv_v1/` | emotion classifier |
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D (git-lfs) | `data/dl_cremad/repo/` | emotion classifier, face shift per emotion |
| BEAT | `bash scripts/dl_beat.sh` | `data/dl_beat/` | amount of motion and face shift per emotion |
| MediaPipe Face Landmarker | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | `models/` | measuring the CREMA-D videos |

Check the terms of use with each publisher.

**Seamless Interaction** (only the audio, face and body motion, and speech times; about 50 GB in all)

```bash
mkdir -p data/meta
curl -L -o data/meta/filelist.csv https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/assets/filelist.csv
python -I scripts/select_pairs.py 60 4 > data/selected.txt                                       # 60 pairs for validation (dev)
python -I scripts/select_pairs2.py test 12 2 data/sel_test.txt                                   # list of the test speakers; no download needed
python -I scripts/select_pairs2.py train 100 1 data/sel_train.txt                                # 100 pairs for training
python -I scripts/select_pairs2.py train 400 3 data/sel_more.txt data/sel_train.txt 200          # 200 more pairs for training

python -I scripts/download_list.py data/selected.txt data/raw dev
python -I scripts/download_list.py data/sel_train.txt data/raw_train train
python -I scripts/download_list.py data/sel_more.txt data/raw_more train
python -I scripts/download_smplh.py dev data/raw
python -I scripts/download_smplh.py train data/raw_train
python -I scripts/download_smplh.py train data/raw_more
```

The training pairs contain nobody who appears in dev or test.

**Splitting the otoSpeech speakers**: make `data/oto_split.json` yourself, in the form `{"test": [speaker ID, …], "val": [speaker ID, …]}`. The release used 4 people for test and 3 for val, chosen so that little data is thrown away. The speaker IDs are in `speakers` in each call's JSON, which step 8 extracts.

## 4. Make the features and the training data

```bash
# convert Omnilingual to the transformers layout (the last argument is any speech file, used to check the conversion)
python -I scripts/omni_convert.py data/models/omni_w2v_300m/omniASR-W2V-300M.pt data/models/omni_w2v_300m_hf <speech.wav>

# the 46 prosody features (CPU, about 30 s per file; SHARD=0/4 … 3/4 splits the work to run in parallel)
for r in raw raw_train raw_more; do python -I scripts/extract_handcrafted.py data/$r data/feats; done

# data per pair
python -I scripts/build_dataset.py data/raw data/feats data/ds_val
python -I scripts/build_dataset.py data/raw_train data/feats data/ds_train
python -I scripts/build_dataset.py data/raw_more data/feats data/ds_train2
python -I scripts/build_targets2.py data/ds_val data/raw data/tgt2_val
python -I scripts/build_targets2.py data/ds_train data/raw_train data/tgt2_train
python -I scripts/build_targets2.py data/ds_train2 data/raw_more data/tgt2_train2
python -I scripts/build_targets3.py val train train2
python -I scripts/make_stats.py

# Omnilingual features (GPU)
python -I scripts/extract_omni_streams.py seamless data/feats_new/omni12_seamless
```

Without the recordings that could not be used, the release had 89 pairs in train, 175 in train2 and 55 in val.

One frame of training data has 14 values (`data/tgt3_*`).

| Number | What |
|---|---|
| 0, 1, 2 | head yaw, pitch (+ is up), roll (degrees) |
| 3, 4 | gaze, horizontal and vertical |
| 5 | eye opening (1 is open) |
| 6 | the brows as one value |
| 7, 8, 9 | body yaw, pitch (+ leans forward), roll (degrees) |
| 10 | smile |
| 11, 12, 13 | brows: inner up, outer up, down |

## 5. Train the motion model

```bash
python -I scripts/vq8_train_tok.py            # tokenizer -> data/vq8_tok_brow3.pt (GPU, about 10 min)
python -I scripts/vq8_train_prior.py          # prior -> data/more_omni_brow3_om3.pt (12 epochs, GPU, about 10 min)
```

The table at the end compares the error with the real audio, with the audio removed, and with another person's audio. **If the real audio does not have the smallest error, the voice has no effect.** The release has (head and body / face): real 23.12 / 19.60, removed 23.27 / 19.82, another person 25.24 / 22.13.
To print only the table, run `python -I scripts/vq8_train_prior.py eval`.

The first run also makes `data/omni_pca512.pkl` (PCA from 1024 to 512 dimensions).

## 6. Eyes, blinks, smile

```bash
python -I scripts/eyes9_train.py              # when blinks happen, and eyelid height -> data/eyes9_omni16.pt
python -I scripts/eyes9b_fit.py               # match the spread of eyelid heights to real ones -> data/eyes9b.pt
python -I scripts/blink_events.py             # collect real blink shapes -> data/blink_events.npz (CPU, under 1 min)
python -I scripts/blink_gen.py                # the model that makes blink shapes -> data/blink_gen.pt (GPU, about 30 s)
python -I scripts/blink_gen_check.py          # compare with blinks of people not used in training (CPU, about 1 min)
python -I scripts/smile_level_fit.py          # voice to smile level -> data/smile_level_ridge_omni.pkl (CPU, about 2 min)
```

## 7. Mouth

```bash
python -I scripts/build_mouth_seam.py data/mouth_seam      # GPU, about an hour and a half (720 files)
python -I scripts/train_mouth_head.py                      # -> data/mouth_head_seam.pt (GPU, about 15 min)
```

## 8. Emotion

```bash
# otoSpeech: take out only the audio and metadata. The speakers can be seen here, so make data/oto_split.json before going on
python -I scripts/oto_extract.py data/otospeech/repo data/otospeech
python -I scripts/extract_omni_streams.py oto data/otospeech data/feats_new/omni12
python -I scripts/extract_hand_streams.py data/otospeech data/feats_new/hand
python -I scripts/build_ds_oto.py data/otospeech

# voice -> 7 emotions
python -I scripts/extract_emo_feats.py cremad
python -I scripts/extract_emo_feats.py jvnv
python -I scripts/emo_clf.py                               # -> data/emo_clf_omni.pkl

# how much the head and body move with each emotion (BEAT)
python -I scripts/beat_emo_body.py
python -I scripts/make_emo_motion_gain.py                  # -> data/emo_motion_gain.json

# how the face shifts with each emotion (CREMA-D videos and BEAT)
for p in 0 1 2 3 4 5; do EXT=flv STEP=1 python -I scripts/mp_blend.py $p 6 data/dl_cremad/repo/VideoFlash data/mp_blend_cremad & done; wait
python -I scripts/emo_face_effect.py                       # -> data/emo_face_effect.json
python -I scripts/emo_mouth_effect.py                      # -> data/emo_mouth_effect.json
python -I scripts/tag_levels.py                            # motion while thinking -> data/tag_levels.json
```

## 9. Make the voice profiles

These are the means and standard deviations that even out differences between voices.

```bash
mkdir -p data/rt
python -I scripts/rt_profile.py seamless data/rt/prof_default.npz              # the starting point for a voice not heard before
python -I scripts/rt_profile.py wav <avatar_voice.wav> data/rt/prof_self.npz --self
```

`<avatar_voice.wav>` is at least 1 minute of only the voice the avatar uses. The release used about 86 s of one synthetic voice (its speaking parts came from the known speech times, so its loudness reference for the mouth differs by about 1 dB from what this command gives). For another voice, make this again and export.

## 10. Export

```bash
python -I scripts/ts_export_engine.py data/ts_engine                           # -> engine.bin, engine.json
mkdir -p data/ts_engine/omni
python -I scripts/omni_to_gguf.py data/ts_engine/omni/omni12_f16.gguf f16
```

Pass `data/ts_engine` to `--engine-dir` and the engine runs.
`ts/assets/frontend.json` (the front end's constants) is in the repository. It needs making again only if the front end changes (`ts_export_frontend.py`).

## 11. Check

Build the engine first, as in the README. `<talk>` is a folder with a two-person conversation; its layout is described at the top of `scripts/rt_events.py`.

```bash
EXE=rust/sway_engine/target/release/sway_engine.exe
export OMNI_EXE="$PWD/data/build/omni_ggml/Release/omni_ggml.exe" OMNI_GGUF="$PWD/data/ts_engine/omni/omni12_f16.gguf"
mkdir -p data/ts_ref

# Omnilingual: GGML against torch
python -I scripts/omni_ggml_check.py $OMNI_EXE $OMNI_GGUF Vulkan0 <speech.wav>

# the engine against the Python reference (same random numbers, blink rate 1)
python -I scripts/rt_events.py <talk> data/ts_ref/ev.jsonl --secs 20
$EXE replay data/ts_ref/ev.jsonl data/ts_ref/rust.jsonl --engine-dir data/ts_engine --blink-rate 1
RT_RNG=shared RT_OMNI=ggml python -I scripts/rt_replay.py data/ts_ref/ev.jsonl data/ts_ref/python.jsonl
python -I scripts/rt_frames_diff.py data/ts_ref/rust.jsonl data/ts_ref/python.jsonl

# the TypeScript version
node ts/bench/rt_replay.ts data/ts_ref/ev.jsonl data/ts_ref/ts.jsonl
python -I scripts/rt_frames_diff.py data/ts_ref/rust.jsonl data/ts_ref/ts.jsonl
python -I scripts/ts_export_frontend.py <speech_48k.wav>
(cd ts && node --test test/*.test.ts)

# blink shapes: Rust and Python
python -I scripts/blink_parity.py $EXE data/ts_engine

# run in real time and see how many frames come late
python -I scripts/rt_client_test.py <talk> data/ts_ref/live.jsonl --realtime --secs 20 --engine-dir data/ts_engine
```

- Training results change a little with the GPU and library versions. The numbers equal the release only when exported from the same weights.
- The released prosody mean and standard deviation (`st.*`) differ slightly from what `make_stats.py` gives (by about 1% of a standard deviation at most). When rebuilding, every step uses the same values, so this does no harm.

## 12. Output channels

The engine gives these values 37.5 times a second, to 3 decimals. They are not cut to fit the range of any particular avatar.

| Channel | Unit, range | Direction |
|---|---|---|
| `head.yaw`, `body.yaw` | degrees | + is the avatar's own left (right on a screen facing you) |
| `head.pitch`, `body.pitch` | degrees | + is down (the body leans forward) |
| `head.roll`, `body.roll` | degrees | + tilts to the avatar's own left |
| `gaze.x` | −1 to 1 | + is the avatar's own left |
| `gaze.y` | −1 to 1 | + is up |
| `eyesClosed` | 0 to 1 | 0 is open, 1 is closed; the same value for both eyes |
| `eyeSmile.left`, `.right` | 0 to 1 (up to 0.6 for now) | eyes narrowed by a smile |
| `mouth` | 0 to 1 | how far the mouth is open |
| `mouthForm` | −1 to 1 | + is a smile, − is mouth corners down |
| `brows.left`, `.right`: `y` | −1 to 1 | + is raised |
| `angle` | −1 to 1 | + is inner end up (worried), − is inner end down (angry) |
| `form` | −1 to 1 (0 or below for now) | how the brow curves; more negative when it drops or only its inner end rises |
