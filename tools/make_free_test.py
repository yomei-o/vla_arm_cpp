# 手で書いた自然な日本語の指示（雛形とは別）→ model/free_test.json（split "free"）。学習には使わず、評価だけに使う。
# {c}{s}{p} は色・形・皿の色の言葉に置き換え、全部の組を作る。c/s が -1 は「言っていない」
# usage: python make_free_test.py out.json
import sys, json

C = ["赤い", "青い", "緑の", "黄色い", "紫の", "オレンジの"]
C_ONLY = ["赤いの", "青いの", "緑のやつ", "黄色いの", "紫のやつ", "オレンジのやつ"]
S = ["積み木", "ボール", "三角"]
FULL = [
    "{c}{s}、{p}お皿に乗っけといて",
    "すみません、{c}{s}を{p}お皿の上にお願いします",
    "{p}お皿へ{c}{s}を運んでおいて",
    "{c}{s}を拾って{p}お皿に置いてちょうだい",
    "次は{c}{s}を{p}お皿にしまって",
    "{c}{s}を{p}お皿にのせてほしいな",
]
CONLY = ["{co}、{p}お皿に置いといて", "{co}を{p}お皿にお願い"]
SONLY = ["{s}を{p}お皿に乗せておいて", "その{s}、{p}お皿まで持ってって"]
out = []
for c in range(6):
    for s in range(3):
        for p in range(6):
            for t in FULL: out.append({"text": t.format(c=C[c], s=S[s], p=C[p]), "c": c, "s": s, "p": p, "split": "free", "lang": "ja"})
for c in range(6):
    for p in range(6):
        for t in CONLY: out.append({"text": t.format(co=C_ONLY[c], p=C[p]), "c": c, "s": -1, "p": p, "split": "free", "lang": "ja"})
for s in range(3):
    for p in range(6):
        for t in SONLY: out.append({"text": t.format(s=S[s], p=C[p]), "c": -1, "s": s, "p": p, "split": "free", "lang": "ja"})
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(len(out))
