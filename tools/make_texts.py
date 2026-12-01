# 自由な日本語に向けた指示文のリストを作る → model/texts.json
#   [{"text", "c", "s", "p", "split", "lang"}]  c / s が -1 は「言っていない」（「赤いの」なら s=-1、「ボール」なら c=-1）
#   言い方・言葉の言い換えを乱数で組み合わせる。test は学習に使わない雛形と言い換えだけで作る（初めて見る言い方への強さを見る）。
#   fixed はデモの「決まった言葉」（instr.json と同じ文）。
# usage: python make_texts.py out.json
import sys, json, random

COLOR = [  # 物の色: (形の前に付ける言い方, 形なしの言い方)。最後の 1 つずつは test だけで使う
    (["赤い", "赤の", "赤色の", "真っ赤な"], ["赤いの", "赤いやつ", "赤いもの", "赤色のもの"]),
    (["青い", "青の", "青色の", "真っ青な"], ["青いの", "青いやつ", "青いもの", "青色のもの"]),
    (["緑の", "緑色の", "みどりの", "グリーンの"], ["緑のやつ", "緑のもの", "緑色のもの", "グリーンのやつ"]),
    (["黄色い", "黄色の", "きいろい", "イエローの"], ["黄色いの", "黄色いやつ", "黄色いもの", "きいろいの"]),
    (["紫の", "紫色の", "むらさきの", "パープルの"], ["紫のやつ", "紫のもの", "紫色のもの", "むらさきのやつ"]),
    (["オレンジの", "オレンジ色の", "だいだい色の", "橙色の"], ["オレンジのやつ", "オレンジのもの", "オレンジ色のもの", "だいだい色のやつ"]),
]
SHAPE = [
    ["四角", "箱", "積み木", "キューブ", "ブロック", "立方体", "サイコロ"],
    ["ボール", "玉", "球", "まり", "丸いの", "ボール玉", "たま"],
    ["三角", "三角形", "三角の積み木", "とんがった積み木", "さんかく", "三角のブロック", "三角のやつ"],
]
PLATE = [  # 皿の色
    ["赤い", "赤の", "赤色の", "真っ赤な"], ["青い", "青の", "青色の", "真っ青な"], ["緑の", "緑色の", "みどりの", "グリーンの"],
    ["黄色い", "黄色の", "きいろい", "イエローの"], ["紫の", "紫色の", "むらさきの", "パープルの"], ["オレンジの", "オレンジ色の", "だいだい色の", "橙色の"],
]
DISH = ["お皿", "皿", "プレート", "おさら"]          # 最後は test だけ
TRAIN_JA = [
    "{O}を{P}に置いて", "{O}を{P}にのせて", "{P}に{O}を入れて", "{O}を{P}へ", "{O}を{P}の上に移動して",
    "{O}をつかんで{P}に置く", "{O}を{P}に移して", "{O}を{P}まで運んで", "{O}を{P}に置いてください", "{P}の上に{O}を置いて",
    "{O}、{P}に", "{O}を取って{P}に乗せて", "{O}を{P}に持っていって", "{O}を{P}に動かしてください",
]
TEST_JA = [
    "{P}の上に{O}を持っていって", "{O}を取って{P}にお願い", "{O}は{P}へ片付けて", "{O}を{P}に入れといて",
    "ねえ、{O}を{P}に置いてくれる？", "{P}に{O}を移動させて",
]
EN_C = ["red", "blue", "green", "yellow", "purple", "orange"]
EN_S = [["cube", "block", "box"], ["ball", "sphere"], ["triangle"]]
TRAIN_EN = ["put the {O} on the {P} plate", "place the {O} onto the {P} plate", "move the {O} to the {P} plate",
            "pick up the {O} and put it on the {P} dish", "{O} to the {P} plate"]
TEST_EN = ["drop the {O} in the {P} bowl", "could you bring the {O} over to the {P} plate"]
FIXED_C = ["赤い", "青い", "緑の", "黄色い", "紫の", "オレンジの"]
FIXED_S = ["四角", "ボール", "三角"]

def ja(rng, split, c, s, p):
    tr = split == "train"
    pick = lambda v: rng.choice(v[:-1] if tr else v[-1:] + v[:-1])   # test は最後の言い換えをよく使う
    if s < 0: O = pick(COLOR[c][1])
    elif c < 0: O = pick(SHAPE[s])
    else: O = pick(COLOR[c][0]) + pick(SHAPE[s])
    P = pick(PLATE[p]) + pick(DISH)
    return rng.choice(TRAIN_JA if tr else TEST_JA).replace("{O}", O).replace("{P}", P)

def en(rng, split, c, s, p):
    tr = split == "train"
    if s < 0: O = EN_C[c] + " one"
    elif c < 0: O = rng.choice(EN_S[s])
    else: O = EN_C[c] + " " + rng.choice(EN_S[s])
    return rng.choice(TRAIN_EN if tr else TEST_EN).replace("{O}", O).replace("{P}", EN_C[p])

rng = random.Random(20261201); out = []; seen = set()
def add(text, c, s, p, split, lang):
    if (text, split) in seen: return
    seen.add((text, split)); out.append({"text": text, "c": c, "s": s, "p": p, "split": split, "lang": lang})
for c in range(6):
    for s in range(3):
        for p in range(6):
            for _ in range(14): add(ja(rng, "train", c, s, p), c, s, p, "train", "ja")
            for _ in range(5): add(en(rng, "train", c, s, p), c, s, p, "train", "en")
            for _ in range(4): add(ja(rng, "test", c, s, p), c, s, p, "test", "ja")
            for _ in range(2): add(en(rng, "test", c, s, p), c, s, p, "test", "en")
            add(FIXED_C[c] + FIXED_S[s] + "を" + FIXED_C[p] + "お皿に置いて", c, s, p, "fixed", "ja")
for p in range(6):            # 色だけ・形だけ
    for c in range(6):
        for _ in range(10): add(ja(rng, "train", c, -1, p), c, -1, p, "train", "ja")
        for _ in range(2): add(en(rng, "train", c, -1, p), c, -1, p, "train", "en")
        for _ in range(3): add(ja(rng, "test", c, -1, p), c, -1, p, "test", "ja")
    for s in range(3):
        for _ in range(14): add(ja(rng, "train", -1, s, p), -1, s, p, "train", "ja")
        for _ in range(3): add(en(rng, "train", -1, s, p), -1, s, p, "train", "en")
        for _ in range(4): add(ja(rng, "test", -1, s, p), -1, s, p, "test", "ja")
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
from collections import Counter
print(len(out), Counter((t["split"], t["lang"]) for t in out))
