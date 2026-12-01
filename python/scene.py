"""scene: 机の上の世界（C++ 版 cpp/scene.hpp と同じ計算）。乱数でシーンを作り、上から見たカメラ画像を描く。
座標は「机の単位」= カメラ画像（256×256）の画素。"""
import math, numpy as np

M64 = (1 << 64) - 1

class Rng:
    """splitmix64（C++ と同じ列）"""
    def __init__(self, seed): self.s = seed & M64
    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64; z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)
    def uni(self): return (self.next() >> 11) * (1.0 / 9007199254740992.0)
    def below(self, n): return int(self.uni() * n)

PI = math.pi
NCOLOR, NSHAPE = 6, 3
COLORS = np.array([[215, 38, 38], [35, 85, 215], [35, 155, 60], [235, 200, 35], [135, 55, 180], [240, 125, 25]], np.float64)
COLOR_EN = ["red", "blue", "green", "yellow", "purple", "orange"]
SHAPE_EN = ["cube", "ball", "triangle"]
WOODS = np.array([[190, 152, 110], [170, 128, 88], [205, 180, 140]], np.float64)
ITEM_R, PLATE_R, TRI_R, GAP = 15.0, 44.0, 19.0, 30.0   # GAP: お皿の上で物どうしを離す距離

def make_scene(seed):
    """{"wood", "items": [{color,shape,x,y,a}], "plates": [{color,x,y}]}"""
    r = Rng(seed)
    s = {"wood": r.below(3), "items": [], "plates": []}
    pc0 = r.below(NCOLOR); pc1 = (pc0 + 1 + r.below(NCOLOR - 1)) % NCOLOR
    n = 3 + r.below(2)
    pos = []
    def place(R):
        for _ in range(1000):
            x = R + 6 + r.uni() * (256 - 2 * (R + 6)); y = R + 6 + r.uni() * (256 - 2 * (R + 6))
            if all(math.sqrt((x - px) ** 2 + (y - py) ** 2) >= R + pr + 10 for px, py, pr in pos): break
        pos.append((x, y, R)); return x, y
    for c in (pc0, pc1):
        x, y = place(PLATE_R); s["plates"].append({"color": c, "x": x, "y": y})
    used = []
    for _ in range(n):
        while True:
            k = r.below(NCOLOR * NSHAPE)
            if k not in used: break
        used.append(k)
        a = r.uni() * 2 * PI
        on = False
        if r.uni() < 0.35:            # 35% は皿の上に（1 枚に 2 個のこともある）
            p = s["plates"][r.below(2)]
            for _ in range(50):
                ang = r.uni() * 2 * PI; rad = r.uni() * (PLATE_R - 18)
                x = p["x"] + rad * math.cos(ang); y = p["y"] + rad * math.sin(ang)
                on = all(math.sqrt((x - o["x"]) ** 2 + (y - o["y"]) ** 2) >= GAP for o in s["items"])
                if on: break
            if on: pos.append((x, y, TRI_R))
        if not on: x, y = place(TRI_R)
        s["items"].append({"color": k // NSHAPE, "shape": k % NSHAPE, "x": x, "y": y, "a": a})
    return s

def free_spot(s, idx, x, y):
    """置く点 (x,y) の近く（32 以内）で、ほかの物と重ならない点（中心どうし GAP 以上）。なければ (x,y) のまま"""
    for r in range(0, 33, 4):
        for k in range(16 if r else 1):
            cx = x + r * math.cos(2 * PI * k / 16); cy = y + r * math.sin(2 * PI * k / 16)
            if cx < 16 or cx > 240 or cy < 16 or cy > 240: continue
            if all(math.hypot(o["x"] - cx, o["y"] - cy) >= GAP for i, o in enumerate(s["items"]) if i != idx): return cx, cy
    return x, y

def _poly(sides, r, a, dx, dy):
    """max_k (n_k·d) - r と一番近い辺 k（C++ の poly_ と同じ順で比べる）"""
    best = np.full(dx.shape, -1e9); kk = np.zeros(dx.shape, np.int64)
    for i in range(sides):
        ang = a + (PI / 2 if sides == 3 else 0) + 2 * PI * i / sides
        d = math.cos(ang) * dx + math.sin(ang) * dy - r
        m = d > best; best = np.where(m, d, best); kk = np.where(m, i, kk)
    return best, kk

def _inside_item(it, x, y, sc):
    dx = (x - it["x"]) / sc; dy = (y - it["y"]) / sc
    if it["shape"] == 1: return dx * dx + dy * dy <= ITEM_R * ITEM_R
    if it["shape"] == 0: return _poly(4, ITEM_R, it["a"], dx, dy)[0] <= 0
    return _poly(3, TRI_R / 2, it["a"], dx, dy)[0] <= 0

def _shade_item(it, x, y, sc):
    base = COLORS[it["color"]]
    dx = (x - it["x"]) / sc; dy = (y - it["y"]) / sc
    if it["shape"] == 1:
        nx = dx / ITEM_R; ny = dy / ITEM_R; nz = np.sqrt(np.maximum(0.0, 1 - nx * nx - ny * ny))
        l = np.maximum(0.0, nx * -0.42 + ny * -0.52 + nz * 0.7436)
        f = 0.35 + 0.8 * l; spec = np.power(l, 24) * 120
    else:
        sides = 4 if it["shape"] == 0 else 3; r = ITEM_R if it["shape"] == 0 else TRI_R / 2
        d, k = _poly(sides, r, it["a"], dx, dy)
        ang = it["a"] + (PI / 2 if sides == 3 else 0) + 2 * PI * k / sides
        f = np.where(d > -3.5, 1.0 + 0.35 * (np.cos(ang) * -0.6 + np.sin(ang) * -0.8), 1.0); spec = 0.0
    return base[None, :] * f[:, None] + (spec[:, None] if np.ndim(spec) else spec)

def _plate_d(p, x, y): return np.sqrt((x - p["x"]) * (x - p["x"]) + (y - p["y"]) * (y - p["y"]))

def _shade_plate(p, x, y):
    b = COLORS[p["color"]]; d = _plate_d(p, x, y)
    nx = (x - p["x"]) / np.maximum(d, 1e-9); ny = (y - p["y"]) / np.maximum(d, 1e-9)
    f = 1.0 + 0.3 * (nx * -0.6 + ny * -0.8)
    rim = (0.6 * b[None, :] + 30) * f[:, None]
    inner = np.broadcast_to(0.75 * b + 50, rim.shape)
    return np.where((d > PLATE_R - 7)[:, None], rim, inner)

def color_at(s, held, x, y):
    """x, y: 1 次元の配列 → (N,3) の色。held = (idx, x, y, lift) か None"""
    w = WOODS[s["wood"]]
    g = 0.5 + 0.5 * np.sin(y * 0.35 + 1.7 * np.sin(x * 0.031) + 0.8 * np.sin(y * 0.013))
    c = w[None, :] + g[:, None] * (w * 0.09)[None, :]
    for p in s["plates"]:
        m = _plate_d(p, x - 4, y - 5) <= PLATE_R; c[m] *= 0.65
    for p in s["plates"]:
        m = _plate_d(p, x, y) <= PLATE_R
        if m.any(): c[m] = _shade_plate(p, x[m], y[m])
    n = len(s["items"]); hi = held[0] if held else -1
    def order():
        for j in range(n):
            i = j
            if hi >= 0:
                if j == n - 1: i = hi
                elif j >= hi: i = j + 1
            yield i
    def get(i):
        it = dict(s["items"][i]); sc, ox, oy = 1.0, 4.0, 5.0
        if i == hi:
            _, hx, hy, lift = held; it["x"] = hx; it["y"] = hy
            sc = 1 + 0.12 * lift; ox = 4 + 10 * lift; oy = 5 + 13 * lift
        return it, sc, ox, oy
    for i in order():
        it, sc, ox, oy = get(i)
        m = _inside_item(it, x - ox, y - oy, sc); c[m] *= 0.65
    for i in order():
        it, sc, ox, oy = get(i)
        m = _inside_item(it, x, y, sc)
        if m.any(): c[m] = _shade_item(it, x[m], y[m], sc)
    return c

def render(s, size=256, ss=4, held=None):
    """(size,size,3) uint8"""
    k = 256.0 / size
    py, px, sy, sx = np.meshgrid(np.arange(size), np.arange(size), np.arange(ss), np.arange(ss), indexing="ij")
    x = ((px + (sx + 0.5) / ss) * k).ravel(); y = ((py + (sy + 0.5) / ss) * k).ravel()
    c = color_at(s, held, x, y).reshape(size, size, ss * ss, 3)
    acc = np.zeros((size, size, 3))
    for i in range(ss * ss): acc += c[:, :, i]          # C++ と同じ順に足す
    return np.clip(np.floor(acc / (ss * ss) + 0.5), 0, 255).astype(np.uint8)
