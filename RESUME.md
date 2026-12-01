# RESUME — vla_arm_cpp

## 2026-12-01 始め
- ユーザーの依頼:「軽量 xLM（＝oshare_cpp の SigLIP 2 の C++ 版）を組み合わせて VLA、GitHub Pages に C++ で面白いサンプル」。
  サンプルは「言葉で動くロボットアーム」。最初は決まった言葉で、そのあと自由な日本語に（ユーザー指示）。どんどん自動で進めてよい。
- ビルド機 `C:\prog\vla`（このリポの写し）。`build\`・`build2\`（実行中の exe を上書きできないので 2 つ）。
  `data\`: `train*.feats`（3000 シーン、seed 1..3000）、`test*.feats`（500 シーン、seed 100000..）、`temb*.bin/json`（文の埋め込み）、`policy*.json`。
  `_v2` は皿を大きくした（半径 44）あとの机。`web\` は `tools/export_text_web.py` の出力（docs/model に写す）。
- SigLIP 2 の重みはビルド機 `C:\prog\oshare\models\siglip\` を共用。

## 手順
```sh
vla_cli feats siglip2_b32_int8.bin 1 3000 data/train.feats            # 7 分（20 コア）
vla_cli texts siglip2_text_int8.bin siglip2_tokenizer.json model/html5_entities.txt model/texts.json data/temb2   # 3.5 分
vla_cli train data/train.feats data/temb2.bin model/texts.json data/policy.json 64 500 1.5e-3 1e-4
vla_cli eval data/policy.json data/test.feats data/temb2.bin model/texts.json fixed test
python tools/export_web.py data/policy.json data/temb2 docs/model      # policy.json と fixed.bin/json
python tools/export_text_web.py siglip2_text_int8.bin siglip2_tokenizer.json web   # 言葉側（1 回だけ）
sh build_wasm.sh
```

## 確かめたこと
- 描画: C++ と Python で画素が完全に一致（`tools/parity_render.py`）。
- パッチ特徴: cos 1.00000000、最大差 2.8e-4（値は 34 まで。`tools/parity_feats.py`）。
- 文の埋め込み: トークン 30/30 一致、cos ≥ 0.99999976（`tools/parity_texts.py`）。
- 学習: 200 シーン・30 ステップで重みの差 ≤ 3e-14（`tools/parity_train.py`）。
- ブラウザ用に小分けした言葉側（tw0/tw1＋emb/＋tok.json）: 元の重みと差 0（`vla_cli textweb`）。

## 落とし穴
- bash の heredoc で Python を書くと `\n` が改行になったり、引用符で失敗する。編集スクリプトは Write で書いて実行する。
- 続けて動かすと物が皿の上で重なり、学習で見ていない机になる → 皿を大きく、置くときは空いた所（`free_spot`）へ。

## 結果の流れ（初めて見る机 500 枚、両方できた割合）
| 版 | 決まった文 | 雛形の外 | 手書き 756 文 |
|---|---|---|---|
| 皿 34・雛形 11 通り（policy_r64、最初の公開） | 93.8% | 86.0%（雛形の外は易しい版） | — |
| 皿 44・文 3551・線形（policy_v2） | 88.4% | 68.0% | 81.9% |
| 皿 44・文 6896・言葉側 MLP 256（policy_v3、公開中） | 91.0% | 73.0% | 84.6% |
皿 44 にして物を皿に載せる割合を増やした分、課題は難しくなっている（数字は版の間で直接比べられない所がある）。

## 次の一手（候補）
- 文のトークンごとの特徴（64×768）に注意を向ける層にすれば、「どの色が皿か」をもっと取り出せるはず（今は最後の位置の 1 本だけ）。
- 「左の」「右の」「一番近い」など場所の言葉、複数の手順（「全部赤いお皿へ」）。
