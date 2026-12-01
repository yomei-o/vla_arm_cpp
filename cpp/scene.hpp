// scene.hpp — 机の上の世界：乱数でシーンを作り、上から見たカメラ画像を描く。python/scene.py と同じ計算。
// 座標は「机の単位」= カメラ画像（256×256）の画素。表示用は scale 倍で描く。
#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

namespace vla {

// ------------------------------------------------------------------ 乱数（splitmix64。python と同じ列）
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }   // [0,1)
    int below(int n) { return (int)(uni() * n); }
};

constexpr double PI = 3.14159265358979323846;
constexpr int NCOLOR = 6, NSHAPE = 3;
// 赤・青・緑・黄・紫・オレンジ
static const double COLORS[NCOLOR][3] = {{215, 38, 38}, {35, 85, 215}, {35, 155, 60}, {235, 200, 35}, {135, 55, 180}, {240, 125, 25}};
static const char* COLOR_EN[NCOLOR] = {"red", "blue", "green", "yellow", "purple", "orange"};
static const char* SHAPE_EN[NSHAPE] = {"cube", "ball", "triangle"};
static const double WOODS[3][3] = {{190, 152, 110}, {170, 128, 88}, {205, 180, 140}};
constexpr double ITEM_R = 15, PLATE_R = 44, TRI_R = 19, GAP = 30;   // GAP: お皿の上で物どうしを離す距離

struct Item { int color, shape; double x, y, a; };
struct Plate { int color; double x, y; };
struct Scene { int wood = 0; std::vector<Item> items; std::vector<Plate> plates; };

// 手に持っている物（表示用）: idx 番の物を (x,y) に、lift（0..1）だけ持ち上げて描く
struct Held { int idx = -1; double x = 0, y = 0, lift = 0; };

// ------------------------------------------------------------------ シーンを作る
// 皿 2 枚（色は別々）、物 3〜4 個（色と形の組は重ならない）。重ならないように置く（皿の上に置くものもある）。
inline Scene make_scene(uint64_t seed) {
    Rng r(seed);
    Scene s; s.wood = r.below(3);
    int pc0 = r.below(NCOLOR), pc1 = (pc0 + 1 + r.below(NCOLOR - 1)) % NCOLOR;
    int n = 3 + r.below(2);
    std::vector<std::pair<double, double>> pos; std::vector<double> rad;
    auto place = [&](double R, double& x, double& y) {
        for (int tries = 0; tries < 1000; tries++) {
            x = R + 6 + r.uni() * (256 - 2 * (R + 6)); y = R + 6 + r.uni() * (256 - 2 * (R + 6));
            bool ok = true;
            for (size_t i = 0; i < pos.size(); i++) {
                double dx = x - pos[i].first, dy = y - pos[i].second;
                if (std::sqrt(dx * dx + dy * dy) < R + rad[i] + 10) { ok = false; break; }
            }
            if (ok) break;
        }
        pos.push_back({x, y}); rad.push_back(R);
    };
    for (int c : {pc0, pc1}) { Plate p; p.color = c; place(PLATE_R, p.x, p.y); s.plates.push_back(p); }
    std::vector<int> used;
    for (int i = 0; i < n; i++) {
        int k;
        do { k = r.below(NCOLOR * NSHAPE); } while (std::find(used.begin(), used.end(), k) != used.end());
        used.push_back(k);
        Item it; it.color = k / NSHAPE; it.shape = k % NSHAPE; it.a = r.uni() * 2 * PI;
        // 35% は皿の上に（アームで置いたあとの状態も見せるため。1 枚に 2 個のこともある）
        bool on = false;
        if (r.uni() < 0.35) {
            const Plate& p = s.plates[r.below(2)];
            for (int tries = 0; tries < 50 && !on; tries++) {
                double ang = r.uni() * 2 * PI, rad = r.uni() * (PLATE_R - 18);
                it.x = p.x + rad * std::cos(ang); it.y = p.y + rad * std::sin(ang);
                on = true;
                for (const auto& o : s.items) {
                    double dx = it.x - o.x, dy = it.y - o.y;
                    if (std::sqrt(dx * dx + dy * dy) < GAP) { on = false; break; }
                }
            }
            if (on) { pos.push_back({it.x, it.y}); rad.push_back(TRI_R); }
        }
        if (!on) place(TRI_R, it.x, it.y);
        s.items.push_back(it);
    }
    return s;
}

// 置く点 (x,y) の近く（32 以内）で、ほかの物と重ならない点（中心どうし GAP 以上）。なければ (x,y) のまま
inline void free_spot(const Scene& s, int idx, double& x, double& y) {
    for (int r = 0; r <= 32; r += 4)
        for (int k = 0; k < (r ? 16 : 1); k++) {
            double cx = x + r * std::cos(2 * PI * k / 16), cy = y + r * std::sin(2 * PI * k / 16);
            if (cx < 16 || cx > 240 || cy < 16 || cy > 240) continue;
            bool ok = true;
            for (int i = 0; i < (int)s.items.size(); i++)
                if (i != idx && std::hypot(s.items[i].x - cx, s.items[i].y - cy) < GAP) { ok = false; break; }
            if (ok) { x = cx; y = cy; return; }
        }
}

// ------------------------------------------------------------------ 描く
// 多角形（正方形・正三角形）の「中なら一番近い辺の外向き法線と距離」。中心からの (dx,dy)。
// 戻り値: max_k (n_k·d) - r（≤0 なら中）、k は一番近い辺
inline double poly_(int sides, double r, double a, double dx, double dy, int& k) {
    double best = -1e9; k = 0;
    for (int i = 0; i < sides; i++) {
        double ang = a + (sides == 3 ? PI / 2 : 0) + 2 * PI * i / sides;
        double d = std::cos(ang) * dx + std::sin(ang) * dy - r;
        if (d > best) { best = d; k = i; }
    }
    return best;
}

// 物の形に入るか（影の判定にも使う）。sc は大きさの倍率
inline bool inside_item_(const Item& it, double x, double y, double sc) {
    double dx = (x - it.x) / sc, dy = (y - it.y) / sc; int k;
    if (it.shape == 1) return dx * dx + dy * dy <= ITEM_R * ITEM_R;
    if (it.shape == 0) return poly_(4, ITEM_R, it.a, dx, dy, k) <= 0;
    return poly_(3, TRI_R / 2, it.a, dx, dy, k) <= 0;
}

// 物の色（中のときだけ呼ぶ）。光は左上から
inline void shade_item_(const Item& it, double x, double y, double sc, double* c) {
    const double* base = COLORS[it.color];
    double dx = (x - it.x) / sc, dy = (y - it.y) / sc, f = 1.0, spec = 0;
    if (it.shape == 1) {
        double nx = dx / ITEM_R, ny = dy / ITEM_R, nz = std::sqrt(std::max(0.0, 1 - nx * nx - ny * ny));
        double l = std::max(0.0, nx * -0.42 + ny * -0.52 + nz * 0.7436);
        f = 0.35 + 0.8 * l; spec = std::pow(l, 24) * 120;
    } else {
        int sides = it.shape == 0 ? 4 : 3, k;
        double r = it.shape == 0 ? ITEM_R : TRI_R / 2;
        double d = poly_(sides, r, it.a, dx, dy, k);
        if (d > -3.5) {
            double ang = it.a + (sides == 3 ? PI / 2 : 0) + 2 * PI * k / sides;
            f = 1.0 + 0.35 * (std::cos(ang) * -0.6 + std::sin(ang) * -0.8);
        }
    }
    for (int i = 0; i < 3; i++) c[i] = base[i] * f + spec;
}

inline double plate_d_(const Plate& p, double x, double y) { return std::sqrt((x - p.x) * (x - p.x) + (y - p.y) * (y - p.y)); }

inline void shade_plate_(const Plate& p, double x, double y, double* c) {
    const double* b = COLORS[p.color];
    double d = plate_d_(p, x, y);
    if (d > PLATE_R - 7) {   // 縁: 左上が明るい
        double nx = (x - p.x) / d, ny = (y - p.y) / d;
        double f = 1.0 + 0.3 * (nx * -0.6 + ny * -0.8);
        for (int i = 0; i < 3; i++) c[i] = (0.6 * b[i] + 30) * f;
    } else {
        for (int i = 0; i < 3; i++) c[i] = 0.75 * b[i] + 50;
    }
}

// 机の単位の点 (x,y) の色
inline void color_at(const Scene& s, const Held& h, double x, double y, double* c) {
    const double* w = WOODS[s.wood];
    double g = 0.5 + 0.5 * std::sin(y * 0.35 + 1.7 * std::sin(x * 0.031) + 0.8 * std::sin(y * 0.013));
    for (int i = 0; i < 3; i++) c[i] = w[i] + g * w[i] * 0.09;
    for (const auto& p : s.plates) if (plate_d_(p, x - 4, y - 5) <= PLATE_R) for (int i = 0; i < 3; i++) c[i] *= 0.65;
    for (const auto& p : s.plates) if (plate_d_(p, x, y) <= PLATE_R) shade_plate_(p, x, y, c);
    // 物: 持っている物は最後に、少し大きく、影を遠くに
    int n = (int)s.items.size();
    auto get = [&](int i, Item& it, double& sc, double& ox, double& oy) {
        it = s.items[i]; sc = 1; ox = 4; oy = 5;
        if (i == h.idx) { it.x = h.x; it.y = h.y; sc = 1 + 0.12 * h.lift; ox = 4 + 10 * h.lift; oy = 5 + 13 * h.lift; }
    };
    Item it; double sc, ox, oy;
    for (int j = 0; j < n; j++) {
        int i = j; if (h.idx >= 0) { if (j == n - 1) i = h.idx; else if (j >= h.idx) i = j + 1; }
        get(i, it, sc, ox, oy);
        if (inside_item_(it, x - ox, y - oy, sc)) for (int q = 0; q < 3; q++) c[q] *= 0.65;
    }
    for (int j = 0; j < n; j++) {
        int i = j; if (h.idx >= 0) { if (j == n - 1) i = h.idx; else if (j >= h.idx) i = j + 1; }
        get(i, it, sc, ox, oy);
        if (inside_item_(it, x, y, sc)) shade_item_(it, x, y, sc, c);
    }
}

// size×size の RGB（1 画素を ss×ss に分けて平均）
inline std::vector<uint8_t> render(const Scene& s, int size = 256, int ss = 4, const Held& h = Held()) {
    std::vector<uint8_t> out((size_t)size * size * 3);
    double k = 256.0 / size;
    for (int py = 0; py < size; py++)
        for (int px = 0; px < size; px++) {
            double acc[3] = {0, 0, 0}, c[3];
            for (int sy = 0; sy < ss; sy++)
                for (int sx = 0; sx < ss; sx++) {
                    color_at(s, h, (px + (sx + 0.5) / ss) * k, (py + (sy + 0.5) / ss) * k, c);
                    for (int i = 0; i < 3; i++) acc[i] += c[i];
                }
            for (int i = 0; i < 3; i++) {
                double v = std::floor(acc[i] / (ss * ss) + 0.5);
                out[((size_t)py * size + px) * 3 + i] = (uint8_t)std::min(255.0, std::max(0.0, v));
            }
        }
    return out;
}

}  // namespace vla
