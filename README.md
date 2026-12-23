# sway-engine

A small, real-time engine that turns conversation audio into avatar motion: head, body, gaze, blinks, brows, smile and mouth. It listens to both voices, so the avatar also moves while it listens.

It is made as a part for open-source AI VTubers. The output is named numeric channels, not tied to any avatar format.

[日本語](README.ja.md)

- **Weights:** https://huggingface.co/arklight-cc/sway-1-0.17B (free for any use, including commercial, with the three conditions in its LICENSE.md)
- **Code:** this repository, AGPL-3.0-or-later

## What is here

- `rust/sway_engine/`: the resident engine (Rust, no external crates). Audio goes in, motion frames come out.
- `ggml/`: runs the audio encoder, Omni, with GGML (`omni_lib.dll`).
- `scripts/`: Python code to prepare the data, train, export and check.
- `ts/`: a TypeScript version of the engine, and the front end's constants (`ts/assets/frontend.json`).
- `docs/TRAINING.md`: how to rebuild the weights from the start, how the model works, and the directions of the output channels.

**Not here**
- The training data. Get each set from its publisher.
- The trained weights. They are on Hugging Face (link above).
- An avatar model, a drawing library or a screen to show one.

## Output

37.5 frames a second of these channels:

| Channel | Range |
|---|---|
| `head.yaw` / `head.pitch` / `head.roll`, `body.yaw` / `body.pitch` / `body.roll` | degrees |
| `gaze.x` / `gaze.y` | −1 to 1 |
| `eyesClosed` | 0 (open) to 1 (closed) |
| `eyeSmile.left` / `.right` | 0 to 1 |
| `mouth` | 0 to 1 |
| `mouthForm` | −1 to 1 (+ is a smile) |
| `brows.left` / `.right`: `y` / `angle` / `form` | −1 to 1 |

The directions are in `docs/TRAINING.md` ("Output channels"), and the ranges seen in practice are in the model card. How the channels drive a particular avatar is up to you.

## Running it

Only a Windows 11 (x64) build with Vulkan has been tested.

**You need**
- Visual Studio 2022 (C++), CMake, Rust and the Vulkan SDK
- a CPU with AVX2 and a GPU with Vulkan
- the source of [ggml](https://github.com/ggml-org/ggml) v1.3.0

**Build** (PowerShell, from the top of the repository)
```powershell
$env:GGML_SRC = "<ggml v1.3.0 folder>"
$env:EXTRA = "-DGGML_VULKAN=ON"
scripts\build_ggml.bat all
ggml\build.bat
cd rust\sway_engine
cargo build --release
cd ..\..
copy data\build\omni_ggml\Release\*.dll rust\sway_engine\target\release
copy ts\assets\frontend.json rust\sway_engine\target\release
```
- Build files go to `data/build/`. To put them elsewhere, set `SWAY_DATA` to a folder used in place of `data`, and `OMNI_LIB_DIR` to the folder that holds `omni_lib.lib`.
- `JOBS` sets how many compile jobs run at once (8 by default).

**Start**
```powershell
rust\sway_engine\target\release\sway_engine.exe serve --engine-dir <weights folder>
```
- The weights folder holds the Hugging Face files as they are (`engine.bin`, `engine.json`, `omni/omni12_f16.gguf`). If they are next to the program, `--engine-dir` is not needed.
- It reads JSON lines on standard input and writes JSON lines on standard output.
  - In: both voices (16 kHz), when each one is speaking (VAD), and emotion tags if you want them.
  - Out: motion frames.
  - The messages and options are described at the top of `rust/sway_engine/src/main.rs`.
- `--device` picks the GPU (`Vulkan0` by default).

To convert Omni yourself, get `facebook/omniASR-W2V-300M` and run `scripts/omni_convert.py`, then `scripts/omni_to_gguf.py <out> f16`.

## Training

`docs/TRAINING.md` has the steps in order, from getting the data to exporting and checking.

## Training data

- Seamless Interaction (Meta): head, body, gaze, blinks, brows, smile and mouth
- otoSpeech-video-full-duplex-21h (otoearth): ordinary speech ("neutral") for the emotion classifier
- JVNV: the emotion classifier
- CREMA-D: the emotion classifier, and how the face shifts with each emotion
- BEAT: how much the body moves, and how the face shifts, with each emotion

## Licence

- Code: AGPL-3.0-or-later ([LICENSE](LICENSE)). Notices for the code it follows are in [THIRD_PARTY.md](THIRD_PARTY.md).
- Weights: not in this repository. See LICENSE.md on Hugging Face.
