# ブラウザ用に SigLIP 2 の言葉側を書き出す（自由な文を打てるようにするため）。
#   tw0.bin, tw1.bin : token_embedding 以外の重み（OSHW、int8 のまま。2 つに割る）
#   emb/eNNN.bin     : 埋め込みの行を 1024 行ずつ（行ごとに scale(float32) + 768 個の int8）。文に出たトークンの塊だけ取ってくる
#   tok.json         : トークナイザ（tokenizer.json を詰めて書き直したもの。中身は同じ）
# usage: python export_text_web.py siglip2_text_int8.bin siglip2_tokenizer.json out_dir
import sys, os, json, struct

src, tokp, out = sys.argv[1:4]
CH = 1024
b = open(src, "rb").read(); assert b[:4] == b"OSHW"
ver, n = struct.unpack_from("<II", b, 4); o = 12
keep = []; emb = None
for _ in range(n):
    st = o
    (L,) = struct.unpack_from("<H", b, o); o += 2
    k = b[o:o + L].decode(); o += L
    ty, nd = struct.unpack_from("<BB", b, o); o += 2
    shp = struct.unpack_from("<%dI" % nd, b, o); o += 4 * nd
    cnt = 1
    for s in shp: cnt *= s
    if ty == 0: o += 4 * cnt
    else:
        so = o; o += 4 * shp[0]; qo = o; o += cnt
        if k == "token_embedding.weight": emb = (shp, so, qo)
    if k != "token_embedding.weight": keep.append(b[st:o])
assert emb, "token_embedding がない（int8 の重みを渡す）"
body = b"".join(keep); head = b"OSHW" + struct.pack("<II", ver, len(keep))
w = head + body; half = len(w) // 2
os.makedirs(os.path.join(out, "emb"), exist_ok=True)
open(os.path.join(out, "tw0.bin"), "wb").write(w[:half]); open(os.path.join(out, "tw1.bin"), "wb").write(w[half:])
(R, C), so, qo = emb
nch = (R + CH - 1) // CH
for c in range(nch):
    r0, r1 = c * CH, min(R, (c + 1) * CH); parts = []
    for r in range(r0, r1): parts.append(b[so + 4 * r:so + 4 * r + 4]); parts.append(b[qo + r * C:qo + (r + 1) * C])
    open(os.path.join(out, "emb", "e%03d.bin" % c), "wb").write(b"".join(parts))
j = json.load(open(tokp, encoding="utf-8"))
open(os.path.join(out, "tok.json"), "w", encoding="utf-8").write(json.dumps(j, ensure_ascii=False, separators=(",", ":")))
print("重み %d バイト（2 つ）、埋め込み %d 行 × %d → %d 個、tok.json %d バイト" % (len(w), R, C, nch, os.path.getsize(os.path.join(out, "tok.json"))))
print(json.dumps({"total": len(w), "rows": R, "chunk": CH, "chunks": nch}))
