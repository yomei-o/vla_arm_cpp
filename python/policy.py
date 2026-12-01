"""policy: 小さな「行動の層」（C++ 版 cpp/policy.hpp と同じ計算）。
SigLIP 2 のパッチ特徴 (64,768) と指示文のベクトル (768) から「つかむ場所」「置く場所」を 8×8 のマスの点数で出す。
  点数_i = (p_i U)·v / √r + p_i·a、v = t V か relu(t A + c) V（hd>0: 言葉側に小さな MLP）"""
import json, struct, math, numpy as np
import scene as S_

G = 8; NP = G * G; D = 768; CELL = 256.0 / G
GRASP_R = 22.0

# ---------------------------------------------------------------- 指示文
def all_texts(J):
    """instr.json（雛形）→ [{text,c,s,p,split,lang}]（C++ の all_texts と同じ並び）。texts.json（文のリスト）ならそのまま"""
    if isinstance(J, list): return [{k: t[k] for k in ("text", "c", "s", "p", "split", "lang")} for t in J]
    out = []
    def fill(t, C, S, P): return t.replace("{C}", C).replace("{S}", S).replace("{P}", P)
    for c in range(S_.NCOLOR):
        for s in range(S_.NSHAPE):
            for p in range(S_.NCOLOR):
                for split in ("train", "test"):
                    for lang in ("ja", "en"):
                        for tp in J[split + "_" + lang]:
                            for syn in J["shape_" + lang][s]:
                                out.append({"text": fill(tp, J["color_" + lang][c], syn, J["color_" + lang][p]), "c": c, "s": s, "p": p, "split": split, "lang": lang})
                out.append({"text": fill(J["fixed"], J["color_ja"][c], J["shape_ja"][s][0], J["color_ja"][p]), "c": c, "s": s, "p": p, "split": "fixed", "lang": "ja"})
    return out

def make_samples(seeds, texts, split):
    """[(scene, item, plate, text)]（C++ の make_samples と同じ乱数の使い方）。
    物の言い方は「色と形」のほか、机の上でその色（形）の物が 1 つだけなら「色だけ」「形だけ」も使う"""
    idx = {}
    for i, t in enumerate(texts):
        if t["split"] == split: idx.setdefault((t["c"], t["s"], t["p"], t["lang"] == "en"), []).append(i)
    out = []
    for k, sd in enumerate(seeds):
        sc = S_.make_scene(sd); r = S_.Rng((sd * 1000003 + 7) & S_.M64)
        for i, it in enumerate(sc["items"]):
            nc = sum(o["color"] == it["color"] for o in sc["items"]); ns = sum(o["shape"] == it["shape"] for o in sc["items"])
            refs = [(it["color"], it["shape"]), (it["color"], -1), (-1, it["shape"])]
            for j, pl in enumerate(sc["plates"]):
                for q in range(3):
                    if (q == 1 and nc != 1) or (q == 2 and ns != 1): continue
                    for l in (0, 1):
                        v = idx.get((refs[q][0], refs[q][1], pl["color"], l == 1))
                        if not v: continue
                        out.append((k, i, j, v[r.below(len(v))]))
    return out

# ---------------------------------------------------------------- ファイル
def load_feats(path):
    b = open(path, "rb").read(); assert b[:4] == b"VLAF"
    (n,) = struct.unpack_from("<I", b, 4); o = 8; seeds = []; tok = np.empty((n, NP, D), np.float32)
    for i in range(n):
        (sd,) = struct.unpack_from("<Q", b, o); o += 8; seeds.append(sd)
        tok[i] = np.frombuffer(b, np.float32, NP * D, o).reshape(NP, D); o += NP * D * 4
    return seeds, tok

def save_feats(path, seeds, tok):
    with open(path, "wb") as f:
        f.write(b"VLAF" + struct.pack("<I", len(seeds)))
        for sd, t in zip(seeds, tok): f.write(struct.pack("<Q", sd)); f.write(np.asarray(t, np.float32).tobytes())

def load_temb(path):
    b = open(path, "rb").read(); assert b[:4] == b"VLAT"
    (n,) = struct.unpack_from("<I", b, 4)
    return np.frombuffer(b, np.float32, n * D, 8).reshape(n, D)

def save_temb(path, E):
    with open(path, "wb") as f: f.write(b"VLAT" + struct.pack("<I", len(E))); f.write(np.asarray(E, np.float32).tobytes())

def save_policy(P, path, info=None):
    j = {"mu": list(P["mu"]), "sd": list(P["sd"]), "info": info or {}}
    for h in ("pick", "place"):
        H = P[h]; j[h] = {"r": H["r"], "U": H["U"].ravel().tolist(), "V": H["V"].ravel().tolist(), "a": H["a"].tolist()}
        if H.get("hd"): j[h].update(hd=H["hd"], A=H["A"].ravel().tolist(), c=H["c"].tolist())
    open(path, "w").write(json.dumps(j))

def load_policy(path):
    j = json.load(open(path)); P = {"mu": np.array(j["mu"]), "sd": np.array(j["sd"])}
    for h in ("pick", "place"):
        r = j[h]["r"]; hd = j[h].get("hd", 0)
        P[h] = {"r": r, "hd": hd, "U": np.array(j[h]["U"]).reshape(D, r), "V": np.array(j[h]["V"]).reshape(hd or D, r), "a": np.array(j[h]["a"])}
        if hd: P[h]["A"] = np.array(j[h]["A"]).reshape(D, hd); P[h]["c"] = np.array(j[h]["c"])
    return P

# ---------------------------------------------------------------- 計算
def text_in(f):
    f = np.asarray(f, np.float64); return f * (math.sqrt(D) / np.linalg.norm(f))

def standardize(P, raw): return ((raw - P["mu"]) / P["sd"]).astype(np.float32)

def text_hidden(h, T):
    """文 (…,768) → MLP の隠れ層（hd=0 ならそのまま）"""
    return np.maximum(0.0, T @ h["A"] + h["c"]) if h.get("hd") else T

def scores(h, Ps, t):
    """Ps: (64,768) 標準化済み、t: (768,) → (64,)"""
    Ps = Ps.astype(np.float64)
    return (Ps @ h["U"]) @ (text_hidden(h, t) @ h["V"]) / math.sqrt(h["r"]) + Ps @ h["a"]

def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def decode(s):
    """点数 → 机の座標（一番高いマスのまわり 3×3 の重心）"""
    p = softmax(s); b = int(np.argmax(p)); bx, by = b % G, b // G
    w = sx = sy = 0.0
    for yy in range(max(0, by - 1), min(G - 1, by + 1) + 1):
        for xx in range(max(0, bx - 1), min(G - 1, bx + 1) + 1):
            q = p[yy * G + xx]; w += q; sx += q * (xx + 0.5) * CELL; sy += q * (yy + 0.5) * CELL
    return sx / w, sy / w

def target(x, y):
    t = np.zeros(NP)
    gx = min(G - 1.0, max(0.0, x / CELL - 0.5)); gy = min(G - 1.0, max(0.0, y / CELL - 0.5))
    x0 = min(G - 2, int(gx)); y0 = min(G - 2, int(gy)); fx = gx - x0; fy = gy - y0
    t[y0 * G + x0] += (1 - fx) * (1 - fy); t[y0 * G + x0 + 1] += fx * (1 - fy)
    t[(y0 + 1) * G + x0] += (1 - fx) * fy; t[(y0 + 1) * G + x0 + 1] += fx * fy
    return t

def act(P, sc, Ps, t):
    """→ (px,py, qx,qy, つかんだ物の番号 or -1)"""
    px, py = decode(scores(P["pick"], Ps, t)); qx, qy = decode(scores(P["place"], Ps, t))
    item, best = -1, GRASP_R
    for i, it in enumerate(sc["items"]):
        d = math.hypot(it["x"] - px, it["y"] - py)
        if d <= best: best, item = d, i
    return px, py, qx, qy, item

def place_ok(p, x, y): return math.hypot(p["x"] - x, p["y"] - y) < S_.PLATE_R - 10

# ---------------------------------------------------------------- 学習（C++ と同じ式。足す順は違うので結果は丸め誤差だけずれる）
class Adam:
    def __init__(self): self.m = None; self.t = 0
    def step(self, w, g, lr):
        if self.m is None: self.m = np.zeros_like(w); self.v = np.zeros_like(w)
        self.t += 1; c1 = 1 - 0.9 ** self.t; c2 = 1 - 0.999 ** self.t
        self.m = 0.9 * self.m + 0.1 * g; self.v = 0.999 * self.v + 0.001 * g * g
        w -= lr * (self.m / c1) / (np.sqrt(self.v / c2) + 1e-8)

def fit_norm(tok):
    x = tok.reshape(-1, D).astype(np.float64); mu = x.mean(0)
    return mu, np.sqrt(((x - mu) ** 2).mean(0)) + 1e-6

def init_head(rank, g, hidden=0):
    b = math.sqrt(3.0 / D)
    U = np.array([(g.uni() * 2 - 1) * b for _ in range(D * rank)]).reshape(D, rank)
    H = {"r": rank, "hd": hidden, "U": U, "a": np.zeros(D)}
    if hidden:
        bA = math.sqrt(6.0 / D); H["A"] = np.array([(g.uni() * 2 - 1) * bA for _ in range(D * hidden)]).reshape(D, hidden); H["c"] = np.zeros(hidden)
    vin = hidden or D; bV = math.sqrt(3.0 / vin)
    H["V"] = np.array([(g.uni() * 2 - 1) * bV for _ in range(vin * rank)]).reshape(vin, rank)
    return H

def prepare(P, seeds, tok, temb, samples):
    Ps = ((tok - P["mu"]) / P["sd"]).astype(np.float32).astype(np.float64)
    TT = np.stack([text_in(f) for f in temb])
    Yp = np.zeros((len(samples), NP)); Yq = np.zeros((len(samples), NP))
    cache = {}
    for m, (k, i, j, _) in enumerate(samples):
        sc = cache.get(k) or cache.setdefault(k, S_.make_scene(seeds[k]))
        Yp[m] = target(sc["items"][i]["x"], sc["items"][i]["y"]); Yq[m] = target(sc["plates"][j]["x"], sc["plates"][j]["y"])
    return Ps, TT, Yp, Yq

def head_grad(h, Ps, TT, samples, Y):
    r = h["r"]; inv = 1 / math.sqrt(r); M = len(samples)
    sidx = np.array([s[0] for s in samples]); tidx = np.array([s[3] for s in samples])
    u = Ps @ h["U"]; lin = Ps @ h["a"]                         # (S,64,r), (S,64)
    Ht = text_hidden(h, TT)                                    # 文ごとの MLP の隠れ層（hd=0 なら文そのもの）
    v = (Ht @ h["V"])[tidx]                                    # (M,r)
    sc = np.einsum("mir,mr->mi", u[sidx], v) * inv + lin[sidx]
    p = softmax(sc)
    loss = -(Y * np.log(np.maximum(p, 1e-300))).sum() / M
    g = (p - Y) / M                                            # (M,64)
    Gs = np.zeros(u.shape); np.add.at(Gs, sidx, g[:, :, None] * v[:, None, :] * inv)
    gU = np.einsum("sid,sir->dr", Ps, Gs)
    gs = np.zeros(lin.shape); np.add.at(gs, sidx, g)
    ga = np.einsum("sid,si->d", Ps, gs)
    W = np.einsum("mi,mir->mr", g, u[sidx]) * inv
    Wt = np.zeros((len(TT), r)); np.add.at(Wt, tidx, W)
    gV = Ht.T @ Wt
    gA = gc = None
    if h.get("hd"):
        Gz = (Wt @ h["V"].T) * (Ht > 0); gA = TT.T @ Gz; gc = Gz.sum(0)
    return loss, gU, gV, ga, gA, gc

def train(seeds, tok, temb, samples, rank=64, steps=300, lr=3e-3, lam=1e-4, log=print, hidden=0):
    mu, sd = fit_norm(tok); P = {"mu": mu, "sd": sd}
    Ps, TT, Yp, Yq = prepare(P, seeds, tok, temb, samples)
    g = S_.Rng(12345); P["pick"] = init_head(rank, g, hidden); P["place"] = init_head(rank, g, hidden)
    opt = {(h, k): Adam() for h in ("pick", "place") for k in "UVaAc"}
    for it in range(1, steps + 1):
        L = []
        for h, Y in (("pick", Yp), ("place", Yq)):
            H = P[h]; loss, gU, gV, ga, gA, gc = head_grad(H, Ps, TT, samples, Y); L.append(loss)
            gU += lam * H["U"]; gV += lam * H["V"]
            opt[h, "U"].step(H["U"], gU, lr); opt[h, "V"].step(H["V"], gV, lr); opt[h, "a"].step(H["a"], ga, lr)
            if H.get("hd"): gA += lam * H["A"]; opt[h, "A"].step(H["A"], gA, lr); opt[h, "c"].step(H["c"], gc, lr)
        if it == 1 or it % 25 == 0 or it == steps: log("step %d loss pick %.6f place %.6f" % (it, L[0], L[1]))
    return P

def evaluate(P, seeds, tok, temb, samples):
    """{つかむ, 置く, 両方} の割合"""
    a = b = c = 0
    for k, i, j, t in samples:
        sc = S_.make_scene(seeds[k])
        px, py, qx, qy, item = act(P, sc, standardize(P, tok[k]), text_in(temb[t]))
        ok1 = item == i; ok2 = place_ok(sc["plates"][j], qx, qy)
        a += ok1; b += ok2; c += ok1 and ok2
    n = len(samples); return a / n, b / n, c / n
