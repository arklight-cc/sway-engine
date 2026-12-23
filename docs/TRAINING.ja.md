# 重みを一から作り直す手順

[English](TRAINING.md)

公開している重み（`engine.bin`、`engine.json`、`omni/omni12_f16.gguf`）を、データの入手から順番に作ります。
コマンドは、断りがなければリポジトリの一番上で実行します。シェルは bash（Windows なら Git Bash）です。

## 1. しくみ

```
2 人の声（16 kHz）
  → 音声の特徴：Omnilingual W2V 300M の 12 層目（1024 次元）＋ 韻律 46 次元
  → 動きのモデル（prior）：0.96 秒ごとに「動きのトークン」を確率で選ぶ
  → トークナイザ（VQ）：トークンを 36 点（37.5 Hz）の軌跡に戻す
  → まばたき・まぶた・口・笑顔・感情・仕上げ
  → 名前の付いた数値のチャンネル
```

- **時間の単位**：音声の特徴は 80 ms ごと、動きは 1 コマ 80 ms に 3 点（37.5 Hz）。
- **Omnilingual はストリーミングで計算します**：0.4 秒のまとまりごとに、過去 4 秒と先 0.5 秒の音だけを見ます。学習でも同じにします。
- **トークナイザ**：約 1 秒の軌跡を、大きさ（16 段階）と形（4 段の残差 VQ）に分けます。首と体（K=256）、顔（K=128）の 2 組です。
- **prior**：2 層の GRU（384）。入力は、両方の声の特徴（−0.96〜+0.48 秒）、発話の有無、今の姿勢と速さです。前のトークンは入れません。
- **相手の声の隠し方**：実際の会話では、動きを作る時点で相手の先の声はまだ届いていません。学習でも、その時点（表示の 0.3 秒前）に分かっている分だけを見せます（`vq8_lib.live_other_mask`）。
- **まばたき**：いつ起きるかを予測するモデル（`eyes9_train.py`）と、形を毎回新しく作るモデル（`blink_gen.py`）に分かれています。録画のまばたきは重みに入りません。
- **口**：本人の声の特徴から直接予測します（`train_mouth_head.py`）。開き具合には声の大きさも掛けます。
- **感情**：声を 7 感情に分け、首と体の動きの量を、BEAT で測った比で変えます。タグを送ると、その感情を上書きし、眉・口・笑顔もずらします（`tags.py`）。
- **仕上げの設定**：公開版の値は `rt_core.py` の `STD` にあります。同じ名前の環境変数で変えられます。
- **テスト用の話者**は、学習にも選択にも使いません。

## 2. 用意するもの

- Python 3.10。使った版：numpy 2.2.6、scipy 1.15.3、torch 2.6.0（CUDA 12.4）、transformers 5.20.2、scikit-learn 1.7.2、librosa 0.11.0、numba 0.68.1、soundfile 0.14.0、huggingface_hub 2.7.0、mediapipe 1.3.0、opencv 5.1.0、matplotlib 3.10.9
- NVIDIA の GPU（6 GB で足ります）と、メモリ 32 GB
- 空き容量：およそ 250 GB（うち BEAT が 79 GB）
- エンジンのビルドに要るもの（README の「動かし方」）

データはすべて `data/` の下に置きます。大きいフォルダは、別のディスクに置いてリンクしてもかまいません。

## 3. データを入手する

| データ | 入手元 | 置き場所 | 使い道 |
|---|---|---|---|
| Seamless Interaction | 下のスクリプト | `data/raw*` | 動きのすべて |
| Omnilingual W2V 300M | https://huggingface.co/facebook/omniASR-W2V-300M の `omniASR-W2V-300M.pt` | `data/models/omni_w2v_300m/` | 音声の特徴 |
| otoSpeech | https://huggingface.co/datasets/otoearth/otoSpeech-video-full-duplex-21h | `data/otospeech/repo/` | 感情判定の「普通」の声 |
| JVNV | https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus | `data/dl_jvnv/x/jvnv_v1/` | 感情判定 |
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D （git-lfs） | `data/dl_cremad/repo/` | 感情判定、感情ごとの表情のずれ |
| BEAT | `bash scripts/dl_beat.sh` | `data/dl_beat/` | 感情ごとの動きの量と表情のずれ |
| MediaPipe Face Landmarker | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | `models/` | CREMA-D の映像の計測 |

利用の条件は、それぞれの配布元で確かめてください。

**Seamless Interaction**（音声、顔と体の動き、発話区間だけを取ります。合わせて約 50 GB）

```bash
mkdir -p data/meta
curl -L -o data/meta/filelist.csv https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/assets/filelist.csv
python -I scripts/select_pairs.py 60 4 > data/selected.txt                                       # 検証用（dev）60 組
python -I scripts/select_pairs2.py test 12 2 data/sel_test.txt                                   # テスト用の話者の一覧。ダウンロードは不要
python -I scripts/select_pairs2.py train 100 1 data/sel_train.txt                                # 学習用 100 組
python -I scripts/select_pairs2.py train 400 3 data/sel_more.txt data/sel_train.txt 200          # 学習用の追加 200 組

python -I scripts/download_list.py data/selected.txt data/raw dev
python -I scripts/download_list.py data/sel_train.txt data/raw_train train
python -I scripts/download_list.py data/sel_more.txt data/raw_more train
python -I scripts/download_smplh.py dev data/raw
python -I scripts/download_smplh.py train data/raw_train
python -I scripts/download_smplh.py train data/raw_more
```

学習用の組は、dev と test に出てくる人を含みません。

**otoSpeech の話者の分け方**：`data/oto_split.json` を自分で作ります。形は `{"test": [話者 ID, …], "val": [話者 ID, …]}` です。公開版は test 4 人、val 3 人で、捨てるデータが少なくなるように選びました。話者 ID は、手順 8 で取り出す各通話の JSON の `speakers` にあります。

## 4. 特徴と学習データを作る

```bash
# Omnilingual を transformers の形に変換（最後の引数は、変換を確かめるための音声ファイル。何でもよい）
python -I scripts/omni_convert.py data/models/omni_w2v_300m/omniASR-W2V-300M.pt data/models/omni_w2v_300m_hf <speech.wav>

# 韻律 46 次元（CPU。1 本およそ 30 秒。SHARD=0/4 … 3/4 を付けると分けて並列に動かせる）
for r in raw raw_train raw_more; do python -I scripts/extract_handcrafted.py data/$r data/feats; done

# 組ごとのデータ
python -I scripts/build_dataset.py data/raw data/feats data/ds_val
python -I scripts/build_dataset.py data/raw_train data/feats data/ds_train
python -I scripts/build_dataset.py data/raw_more data/feats data/ds_train2
python -I scripts/build_targets2.py data/ds_val data/raw data/tgt2_val
python -I scripts/build_targets2.py data/ds_train data/raw_train data/tgt2_train
python -I scripts/build_targets2.py data/ds_train2 data/raw_more data/tgt2_train2
python -I scripts/build_targets3.py val train train2
python -I scripts/make_stats.py

# Omnilingual の特徴（GPU）
python -I scripts/extract_omni_streams.py seamless data/feats_new/omni12_seamless
```

使えない録画を除いて、公開版では train 89 組、train2 175 組、val 55 組になりました。

学習データの 1 コマは 14 個の値です（`data/tgt3_*`）。

| 番号 | 中身 |
|---|---|
| 0, 1, 2 | 首の横、縦（＋＝上）、傾き（度） |
| 3, 4 | 視線の横、縦 |
| 5 | 目の開き（1＝開） |
| 6 | 眉を 1 つにまとめた値 |
| 7, 8, 9 | 体の横、前後（＋＝前に倒す）、傾き（度） |
| 10 | 笑顔 |
| 11, 12, 13 | 眉の内側上げ、外側上げ、下げ |

## 5. 動きのモデルを学習する

```bash
python -I scripts/vq8_train_tok.py            # トークナイザ → data/vq8_tok_brow3.pt（GPU 約 10 分）
python -I scripts/vq8_train_prior.py          # prior → data/more_omni_brow3_om3.pt（12 エポック、GPU 約 10 分）
```

最後に出る表で、本物の音声、消した音声、別の人の音声の誤差を比べます。**本物がいちばん小さくなければ、声が効いていません。** 公開版の値（首と体 / 顔）は、本物 23.12 / 19.60、消す 23.27 / 19.82、別の人 25.24 / 22.13 です。
表だけを出すには `python -I scripts/vq8_train_prior.py eval` を実行します。

初回は `data/omni_pca512.pkl`（1024 → 512 次元の PCA）も作ります。

## 6. 目・まばたき・笑顔

```bash
python -I scripts/eyes9_train.py              # まばたきの時刻と、まぶたの高さ → data/eyes9_omni16.pt
python -I scripts/eyes9b_fit.py               # まぶたの高さの分布を実際に合わせる → data/eyes9b.pt
python -I scripts/blink_events.py             # 実際のまばたきの形を集める → data/blink_events.npz（CPU 1 分以内）
python -I scripts/blink_gen.py                # まばたきの形を作るモデル → data/blink_gen.pt（GPU 約 30 秒）
python -I scripts/blink_gen_check.py          # 学習に使っていない人のまばたきと比べる（CPU 約 1 分）
python -I scripts/smile_level_fit.py          # 声から笑顔の強さ → data/smile_level_ridge_omni.pkl（CPU 約 2 分）
```

## 7. 口

```bash
python -I scripts/build_mouth_seam.py data/mouth_seam      # GPU 約 1 時間半（720 本）
python -I scripts/train_mouth_head.py                      # → data/mouth_head_seam.pt（GPU 約 15 分）
```

## 8. 感情

```bash
# otoSpeech：音声とメタデータだけを取り出す。話者の一覧はここで見られるので、data/oto_split.json を作ってから先へ進む
python -I scripts/oto_extract.py data/otospeech/repo data/otospeech
python -I scripts/extract_omni_streams.py oto data/otospeech data/feats_new/omni12
python -I scripts/extract_hand_streams.py data/otospeech data/feats_new/hand
python -I scripts/build_ds_oto.py data/otospeech

# 声 → 7 感情
python -I scripts/extract_emo_feats.py cremad
python -I scripts/extract_emo_feats.py jvnv
python -I scripts/emo_clf.py                               # → data/emo_clf_omni.pkl

# 感情ごとの首と体の動きの量（BEAT）
python -I scripts/beat_emo_body.py
python -I scripts/make_emo_motion_gain.py                  # → data/emo_motion_gain.json

# 感情ごとの表情のずれ（CREMA-D の映像と BEAT）
for p in 0 1 2 3 4 5; do EXT=flv STEP=1 python -I scripts/mp_blend.py $p 6 data/dl_cremad/repo/VideoFlash data/mp_blend_cremad & done; wait
python -I scripts/emo_face_effect.py                       # → data/emo_face_effect.json
python -I scripts/emo_mouth_effect.py                      # → data/emo_mouth_effect.json
python -I scripts/tag_levels.py                            # 考えている間の動き → data/tag_levels.json
```

## 9. 声の基準を作る

声ごとの違いをそろえるための、平均と標準偏差です。

```bash
mkdir -p data/rt
python -I scripts/rt_profile.py seamless data/rt/prof_default.npz              # 初めて聞く声の出発点
python -I scripts/rt_profile.py wav <avatar_voice.wav> data/rt/prof_self.npz --self
```

`<avatar_voice.wav>` は、アバターが使う声だけを 1 分以上録ったものです。公開版は、合成音声 1 種類の約 86 秒から作りました（話している区間は発話の時刻から決めたので、このコマンドの値とは口の音量の基準が 1 dB ほど違います）。別の声で使うなら、ここを作り直して書き出すと合います。

## 10. 書き出す

```bash
python -I scripts/ts_export_engine.py data/ts_engine                           # → engine.bin, engine.json
mkdir -p data/ts_engine/omni
python -I scripts/omni_to_gguf.py data/ts_engine/omni/omni12_f16.gguf f16
```

`data/ts_engine` を `--engine-dir` に渡すと、エンジンが動きます。
`ts/assets/frontend.json`（前処理の定数）はリポジトリに入っています。作り直すのは、前処理を変えたときだけです（`ts_export_frontend.py`）。

## 11. 確かめる

先に README の手順でエンジンをビルドします。`<talk>` は 2 人の会話を入れたフォルダです。形は `scripts/rt_events.py` の先頭に書いてあります。

```bash
EXE=rust/sway_engine/target/release/sway_engine.exe
export OMNI_EXE="$PWD/data/build/omni_ggml/Release/omni_ggml.exe" OMNI_GGUF="$PWD/data/ts_engine/omni/omni12_f16.gguf"
mkdir -p data/ts_ref

# Omnilingual：GGML と torch の差
python -I scripts/omni_ggml_check.py $OMNI_EXE $OMNI_GGUF Vulkan0 <speech.wav>

# エンジンと Python の基準実装（同じ乱数、まばたきの倍率 1）
python -I scripts/rt_events.py <talk> data/ts_ref/ev.jsonl --secs 20
$EXE replay data/ts_ref/ev.jsonl data/ts_ref/rust.jsonl --engine-dir data/ts_engine --blink-rate 1
RT_RNG=shared RT_OMNI=ggml python -I scripts/rt_replay.py data/ts_ref/ev.jsonl data/ts_ref/python.jsonl
python -I scripts/rt_frames_diff.py data/ts_ref/rust.jsonl data/ts_ref/python.jsonl

# TypeScript 版
node ts/bench/rt_replay.ts data/ts_ref/ev.jsonl data/ts_ref/ts.jsonl
python -I scripts/rt_frames_diff.py data/ts_ref/rust.jsonl data/ts_ref/ts.jsonl
python -I scripts/ts_export_frontend.py <speech_48k.wav>
(cd ts && node --test test/*.test.ts)

# まばたきの形：Rust と Python
python -I scripts/blink_parity.py $EXE data/ts_engine

# 実時間で動かして、遅れたコマの割合を見る
python -I scripts/rt_client_test.py <talk> data/ts_ref/live.jsonl --realtime --secs 20 --engine-dir data/ts_engine
```

- 学習の結果は、GPU やライブラリの版で少し変わります。公開版と同じ数値になるのは、同じ重みから書き出したときだけです。
- 公開版の韻律の平均と標準偏差（`st.*`）は、`make_stats.py` の値と少し違います（差は標準偏差の約 1% まで）。作り直すときは、すべての手順で同じ値を使うので問題ありません。

## 12. 出力のチャンネル

エンジンは 1 秒に 37.5 コマ、次の値を小数 3 桁で出します。値を特定のアバターの範囲に合わせて切ることはしません。

| チャンネル | 単位・範囲 | 向き |
|---|---|---|
| `head.yaw`、`body.yaw` | 度 | ＋＝本人の左（向かい合う画面では右） |
| `head.pitch`、`body.pitch` | 度 | ＋＝下（体は前に倒れる） |
| `head.roll`、`body.roll` | 度 | ＋＝本人の左に傾く |
| `gaze.x` | −1〜1 | ＋＝本人の左 |
| `gaze.y` | −1〜1 | ＋＝上 |
| `eyesClosed` | 0〜1 | 0＝開、1＝閉。両目とも同じ値 |
| `eyeSmile.left`、`.right` | 0〜1（今は 0.6 まで） | 笑って細くなる目 |
| `mouth` | 0〜1 | 口の開き |
| `mouthForm` | −1〜1 | ＋＝笑い、−＝口角が下がる |
| `brows.left`、`.right` の `y` | −1〜1 | ＋＝上がる |
| 同 `angle` | −1〜1 | ＋＝内側が上がる（困り眉）、−＝内側が下がる（怒り眉） |
| 同 `form` | −1〜1（今は 0 以下） | 眉の曲がり。眉が下がるか、内側だけが上がるほど − |
