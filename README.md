# vla_arm_cpp — 言葉で動くロボットアーム（SigLIP 2 ＋ 小さな行動の層、C++ / WebAssembly / Python）

**デモ**: https://yomei-o.github.io/vla_arm_cpp/
（机の上の積み木を、言葉でアームに運ばせる。AI はすべてブラウザの中で計算します）

VLA（Vision-Language-Action）の小さな見本です。

1. **見る**：机を上から撮った 256×256 の画像を SigLIP 2 ViT-B/32-256 の画像側に通し、プーリング前の 8×8＝64 マスの特徴（768 次元）を取る
2. **読む**：指示文を SigLIP 2 の言葉側に通して 768 次元のベクトルにする
3. **動く**：小さな双線形の層が、マスごとに「ここをつかむ」「ここに置く」の点数を出す
   `点数_i = (p_i U)·v/√r + p_i·a`、`v = relu(t A + c) V`（p_i: 標準化したマス i の特徴、t: 文のベクトル、ランク r=64、言葉側の MLP 256）。
   一番高いマスのまわり 3×3 の重心が行き先。つかむ点から 22 以内の一番近い物をつかむ

SigLIP 2 は凍結し、学習するのは 3 の層だけ。学習データは C++ で描いた机の画像と、雛形から作った指示文。

SigLIP 2 の C++ / numpy 版は [oshare_cpp](https://github.com/yomei-o/oshare_cpp) から（画像側・言葉側とも torch と一致）。
ここではパッチ特徴を返せるようにし、言葉側の埋め込みの行を外から渡せるようにした。

## 結果（初めて見る机 500 枚。正しい物をつかみ、正しいお皿の内側に置けた割合）

| 指示 | つかむ | 置く | 両方 |
|---|---|---|---|
| 決まった文（「赤い四角を青いお皿に置いて」） | 98.0% | 92.6% | **91.0%** |
| 学習にない雛形・言い換え（日本語） | 80.1% | 81.6% | 66.7% |
| 学習にない雛形（英語） | 94.4% | 91.1% | 86.3% |
| 手で書いた自然な日本語 756 文（`tools/make_free_test.py`） | 95.2% | 88.7% | **84.6%** |

- 机 3000 枚（皿 2 枚、物 3〜4 個。35% はお皿の上）、指示は約 6000 文（`model/texts.json`）。学習例 8.9 万。ランク 64、言葉側の MLP 256、Adam 500 回（ビルド機 20 コアで 30 分）。
- **SigLIP 2 の文のベクトルは「どの色が物で、どの色が皿か」を線形ではあまり持っていない**（`tools/probe_text.py`: 線形で当てると物の色 0.60、皿の色 0.62。形は 0.98）。
  MLP なら手書きの文で 0.85 / 0.89。そこで行動の層の言葉側に MLP を挟んだ（MLP なし → あり: 決まった文 88.4% → 91.0%、手書き 81.9% → 84.6%）。
- 色だけ（「赤いの」）・形だけ（「ボール」）の言い方は、机の上でそれが 1 つに決まるときだけ学習に使う。
- デモでは、置く点の近くでほかの物と重ならない所へ置く（`free_spot`）。重なった机は学習で見ていないため。

## C++ と Python の一致

| | 結果 |
|---|---|
| 描画（`tools/parity_render.py`） | 画素が完全に一致 |
| パッチ特徴（`tools/parity_feats.py`） | cos 1.00000000、最大差 2.8e-4（値は 34 まで） |
| 文のベクトル（`tools/parity_texts.py`） | トークン一致、cos ≥ 0.99999976 |
| 学習（200 シーン・20〜30 回、MLP あり／なし） | 重みの差 ≤ 3e-14 |
| ブラウザ用に小分けした言葉側（`vla_cli textweb`） | 元の重みと差 0 |

## ブラウザで自由な文を読むしくみ

SigLIP 2 の言葉側は int8 で 284MB あり、その 7 割は語彙 25.6 万語の埋め込みの表。そこで

- 表以外の重み（86MB）は `tw0.bin`/`tw1.bin`、表は 1024 行ずつ 250 個の `emb/eNNN.bin` に分け、文に出たトークンの塊だけ取ってくる（1 文で 8〜9 個、約 7MB）
- トークナイザは tokenizer.json を詰めて書き直した `tok.json`（13.7MB）を tokenizers_cpp（C++）で読む
- 文の計算は 64 トークン分（約 1〜1.5 秒）、机を見るのも約 1 秒

## ファイル

| | |
|---|---|
| `cpp/scene.hpp` / `python/scene.py` | 机の世界：乱数（splitmix64）でシーンを作り、上から見た画像を描く（C++ と Python で画素まで一致） |
| `cpp/policy.hpp` / `python/policy.py` | 行動の層：点数・行き先・学習（全例の Adam）・評価 |
| `cpp/clipvit.hpp`, `cpp/siglip_text.hpp` ほか | SigLIP 2（oshare_cpp から） |
| `cpp/vla_cli.cpp` / `python/vla.py` | 道具（render / feats / texts / train / eval / act / textweb） |
| `cpp/wasm_api.cpp`, `docs/` | ブラウザのデモ |
| `model/instr.json` | 指示文の雛形（決まった言葉の版） |
| `model/texts.json` | 自由な日本語に向けた指示文のリスト（`tools/make_texts.py`） |

## ライセンス

- コード: MIT
- SigLIP 2 の重みとトークナイザ: Google（Apache 2.0、big_vision。open_clip / timm 経由）
- tokenizers_cpp（`cpp/third_party/tokenizers.hpp` ほか）: MIT。nlohmann/json: MIT
