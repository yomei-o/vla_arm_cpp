# vla_arm_cpp — 言葉で動くロボットアーム（SigLIP 2 ＋ 小さな行動の層、C++ / WebAssembly / Python）

**デモ**: https://yomei-o.github.io/vla_arm_cpp/
（机の上の積み木を、言葉でアームに運ばせる。AI はすべてブラウザの中で計算します）

VLA（Vision-Language-Action）の小さな見本です。

1. **見る**：机を上から撮った 256×256 の画像を SigLIP 2 ViT-B/32-256 の画像側に通し、プーリング前の 8×8＝64 マスの特徴（768 次元）を取る
2. **読む**：指示文を SigLIP 2 の言葉側に通して 768 次元のベクトルにする
3. **動く**：小さな双線形の層が、マスごとに「ここをつかむ」「ここに置く」の点数を出す
   `点数_i = (p_i U)·(t V)/√r + p_i·a`（p_i: 標準化したマス i の特徴、t: 文のベクトル、ランク r=64）。
   一番高いマスのまわり 3×3 の重心が行き先。つかむ点から 22 以内の一番近い物をつかむ

SigLIP 2 は凍結し、学習するのは 3 の層だけ。学習データは C++ で描いた机の画像と、雛形から作った指示文。

SigLIP 2 の C++ / numpy 版は [oshare_cpp](https://github.com/yomei-o/oshare_cpp) から（画像側・言葉側とも torch と一致）。
ここではパッチ特徴を返せるようにし、言葉側の埋め込みの行を外から渡せるようにした。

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
