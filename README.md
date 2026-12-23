# sway

話している声から、アバターの動きをリアルタイムで作る小さなモデルとエンジンです。動かすのは、首・体・視線・まばたき・眉・笑顔・口です。
オープンソースの AI VTuber を作るための部品として開発しています。出力は、名前の付いた数値のチャンネルです。

Small models and a real-time engine that turn conversation audio into avatar motion: head, body, gaze, blinks, brows, smile and mouth.

- 学習済みの重み：https://huggingface.co/arklight-cc/sway-1-0.17B （商用も含めて自由に使えます。3 つの条件は、そこの LICENSE.md にあります）
- コード：https://github.com/arklight-cc/sway （このリポジトリ、AGPL-3.0-or-later）

## このリポジトリに入っているもの

- `rust/sway_engine/`：常駐エンジン（Rust、外部の crate なし）。音声を受け取り、動きのコマを出します。
- `ggml/`：音声の特徴を作る Omni を GGML で動かす部分（`omni_lib.dll`）。
- `scripts/`：データ作り・学習・書き出し・確認の Python コード。
- `ts/`：TypeScript 版のエンジンと、前処理の定数（`ts/assets/frontend.json`）。
- `docs/TRAINING.md`：重みを一から作り直す手順、しくみ、出力のチャンネルの向き。

**入っていないもの**
- 学習データ。それぞれの入手元から入手してください。
- 学習済みの重み。上の Hugging Face にあります。
- アバターのモデル、描画ライブラリ、表示用の画面。

## 出力

エンジンは 1 秒に 37.5 コマ、名前の付いた数値のチャンネルを出します。

| チャンネル | 範囲 |
|---|---|
| `head.yaw` / `head.pitch` / `head.roll`、`body.yaw` / `body.pitch` / `body.roll` | 度 |
| `gaze.x` / `gaze.y` | −1〜1 |
| `eyesClosed` | 0（開）〜1（閉） |
| `eyeSmile.left` / `.right` | 0〜1 |
| `mouth` | 0〜1 |
| `mouthForm` | −1〜1（＋＝笑い） |
| `brows.left` / `.right` の `y` / `angle` / `form` | −1〜1 |

向きは [docs/TRAINING.md](docs/TRAINING.md) の「出力のチャンネル」に、実際に出る値の範囲はモデルカードにあります。どのアバターにどう当てはめるかは、使う人が決めます。

## 動かし方

確かめたのは、Windows 11（x64）で Vulkan を使うビルドだけです。

**要るもの**
- Visual Studio 2022（C++）、CMake、Rust、Vulkan SDK
- AVX2 の使える CPU と、Vulkan の使える GPU
- [ggml](https://github.com/ggml-org/ggml) v1.3.0 のソース

**ビルド**（PowerShell。リポジトリの一番上で）
```powershell
$env:GGML_SRC = "<ggml v1.3.0 のフォルダ>"
$env:EXTRA = "-DGGML_VULKAN=ON"
scripts\build_ggml.bat all
ggml\build.bat
cd rust\sway_engine
cargo build --release
cd ..\..
copy data\build\omni_ggml\Release\*.dll rust\sway_engine\target\release
copy ts\assets\frontend.json rust\sway_engine\target\release
```
- 途中の生成物は `data/build/` に入ります。別の場所にするときは、環境変数 `SWAY_DATA` で `data` の代わりのフォルダを指定します。そのときは `OMNI_LIB_DIR` に `omni_lib.lib` のフォルダも指定します。
- 並べて動かす数は `JOBS` で変えられます（既定 8）。

**起動**
```powershell
rust\sway_engine\target\release\sway_engine.exe serve --engine-dir <重みのフォルダ>
```
- 重みのフォルダは、Hugging Face のファイルをそのままの形で置いたものです（`engine.bin`、`engine.json`、`omni/omni12_f16.gguf`）。実行ファイルの横に置けば、`--engine-dir` も要りません。
- 標準入力に JSON の行を送り、標準出力から JSON の行を受け取ります。
  - 送るもの：2 人分の声（16 kHz）、それぞれの声が話しているかどうか（VAD）、感情のタグ（なくてもよい）。
  - 受け取るもの：動きのコマ。
  - やりとりの形とオプションは `rust/sway_engine/src/main.rs` の先頭に書いてあります。
- GPU は `--device` で選びます（既定は `Vulkan0`）。

Omni を自分で変換するときは、`facebook/omniASR-W2V-300M` を取ってきて、`scripts/omni_convert.py` と `scripts/omni_to_gguf.py <out> f16` を実行します。

## 学習

[docs/TRAINING.md](docs/TRAINING.md) に、データの入手から書き出しと確認まで、順番どおりに実行できる手順があります。

## 学習に使ったデータ

- Seamless Interaction（Meta）：首・体・視線・まばたき・眉・笑顔・口
- otoSpeech-video-full-duplex-21h（otoearth）：感情判定の「普通」の声
- JVNV：声からの感情判定
- CREMA-D：声からの感情判定、感情ごとの表情のずれ
- BEAT：感情ごとの動きの倍率と表情のずれ

## ライセンス

- コード：AGPL-3.0-or-later（[LICENSE](LICENSE)）。元にしたコードの表示は [THIRD_PARTY.md](THIRD_PARTY.md) にあります。
- 重み：このリポジトリには入っていません。条件は Hugging Face の LICENSE.md のとおりです。
