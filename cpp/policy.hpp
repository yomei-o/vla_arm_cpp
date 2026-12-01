// policy.hpp — 小さな「行動の層」。SigLIP 2 のパッチ特徴 (64,768) と指示文のベクトル (768) から、
// 「つかむ場所」と「置く場所」をそれぞれ 8×8 のマスの点数で出す。python/policy.py と同じ計算。
//   点数_i = (p_i U)·v / √r + p_i·a      p_i: 標準化したパッチ特徴、t: 正規化した文のベクトル × √768
//   v = t V（hd=0）か、v = relu(t A + c) V（hd>0: 言葉側に小さな MLP。文のベクトルから「どの色が皿の色か」を取り出すため）
// マスの点数を softmax し、一番高いマスのまわり 3×3 の重心を机の座標にする。
#pragma once
#include "scene.hpp"
#include "json.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vla {

constexpr int G = 8, NP = G * G, D = 768;
constexpr double CELL = 256.0 / G;

// ------------------------------------------------------------------ 指示文
struct Text { std::string text; int c, s, p; std::string split, lang; };

inline std::string fill_(std::string t, const std::string& C, const std::string& S, const std::string& P) {
    auto rep = [&](const std::string& k, const std::string& v) {
        for (size_t i; (i = t.find(k)) != std::string::npos;) t.replace(i, k.size(), v);
    };
    rep("{C}", C); rep("{S}", S); rep("{P}", P);
    return t;
}

// instr.json（雛形）→ 全部の文（並びは python の all_texts と同じ）。
// texts.json（tools/make_texts.py が作る文のリスト。c / s が -1 は「言っていない」）ならそのまま読む
inline std::vector<Text> all_texts(const nlohmann::json& J) {
    std::vector<Text> out;
    if (J.is_array()) {
        for (const auto& t : J) out.push_back({t["text"].get<std::string>(), t["c"].get<int>(), t["s"].get<int>(), t["p"].get<int>(), t["split"].get<std::string>(), t["lang"].get<std::string>()});
        return out;
    }
    for (int c = 0; c < NCOLOR; c++) for (int s = 0; s < NSHAPE; s++) for (int p = 0; p < NCOLOR; p++) {
        for (std::string split : {"train", "test"}) for (std::string lang : {"ja", "en"})
            for (const auto& tp : J[split + "_" + lang])
                for (const auto& syn : J["shape_" + lang][s])
                    out.push_back({fill_(tp.get<std::string>(), J["color_" + lang][c].get<std::string>(), syn.get<std::string>(), J["color_" + lang][p].get<std::string>()), c, s, p, split, lang});
        out.push_back({fill_(J["fixed"].get<std::string>(), J["color_ja"][c].get<std::string>(), J["shape_ja"][s][0].get<std::string>(), J["color_ja"][p].get<std::string>()), c, s, p, "fixed", "ja"});
    }
    return out;
}

inline std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

// ------------------------------------------------------------------ 行動の層
struct Head {
    int r = 64, hd = 0;
    std::vector<double> U, V, a;   // U: [768][r]、V: [in][r]（in は hd>0 なら hd、でなければ 768）、a: [768]
    std::vector<double> A, c;      // hd>0 のとき A: [768][hd]、c: [hd]
    int vin() const { return hd ? hd : D; }
    void init(int rank, int hidden, Rng& g) {
        r = rank; hd = hidden; double b = std::sqrt(3.0 / D);
        U.resize((size_t)D * r); a.assign(D, 0.0);
        for (auto& x : U) x = (g.uni() * 2 - 1) * b;
        if (hd) { A.resize((size_t)D * hd); c.assign(hd, 0.0); double bA = std::sqrt(6.0 / D); for (auto& x : A) x = (g.uni() * 2 - 1) * bA; }
        V.resize((size_t)vin() * r); double bV = std::sqrt(3.0 / vin());
        for (auto& x : V) x = (g.uni() * 2 - 1) * bV;
    }
    // 文 t → v（r）。h には MLP の隠れ層（relu 後）を返す
    void text_vec(const double* t, double* v, double* h = nullptr) const {
        std::vector<double> hh;
        const double* in = t;
        if (hd) {
            hh.assign(c.begin(), c.end());
            for (int d = 0; d < D; d++) { double x = t[d]; const double* row = &A[(size_t)d * hd]; for (int k = 0; k < hd; k++) hh[k] += x * row[k]; }
            for (auto& x : hh) x = std::max(0.0, x);
            if (h) std::copy(hh.begin(), hh.end(), h);
            in = hh.data();
        }
        std::fill(v, v + r, 0.0);
        for (int d = 0; d < vin(); d++) { double x = in[d]; const double* row = &V[(size_t)d * r]; for (int k = 0; k < r; k++) v[k] += x * row[k]; }
    }
    // P: 標準化したパッチ (64,768)、t: 文 (768, ×√768 済み) → 64 の点数
    void scores(const float* P, const double* t, double* s) const {
        std::vector<double> v(r, 0.0), u(r);
        text_vec(t, v.data());
        double inv = 1.0 / std::sqrt((double)r);
        for (int i = 0; i < NP; i++) {
            std::fill(u.begin(), u.end(), 0.0); double lin = 0;
            const float* p = P + (size_t)i * D;
            for (int d = 0; d < D; d++) { double x = p[d]; const double* row = &U[(size_t)d * r]; for (int k = 0; k < r; k++) u[k] += x * row[k]; lin += x * a[d]; }
            double dot = 0; for (int k = 0; k < r; k++) dot += u[k] * v[k];
            s[i] = dot * inv + lin;
        }
    }
};

struct Policy {
    std::vector<double> mu, sd;     // パッチ特徴の標準化
    Head pick, place;
    void standardize(const float* raw, float* out) const {
        for (int i = 0; i < NP; i++) for (int d = 0; d < D; d++) out[(size_t)i * D + d] = (float)((raw[(size_t)i * D + d] - mu[d]) / sd[d]);
    }
};

// 文のベクトルを正規化して ×√768
inline std::vector<double> text_in(const float* f) {
    double n = 0; for (int d = 0; d < D; d++) n += (double)f[d] * f[d];
    double k = std::sqrt((double)D) / std::sqrt(n);
    std::vector<double> t(D); for (int d = 0; d < D; d++) t[d] = f[d] * k;
    return t;
}

inline void softmax_(const double* s, double* p, int n) {
    double m = s[0]; for (int i = 1; i < n; i++) m = std::max(m, s[i]);
    double z = 0; for (int i = 0; i < n; i++) { p[i] = std::exp(s[i] - m); z += p[i]; }
    for (int i = 0; i < n; i++) p[i] /= z;
}

// 点数 → 机の座標（一番高いマスのまわり 3×3 の重心）
inline void decode(const double* s, double& x, double& y) {
    double p[NP]; softmax_(s, p, NP);
    int b = 0; for (int i = 1; i < NP; i++) if (p[i] > p[b]) b = i;
    int bx = b % G, by = b / G; double w = 0, sx = 0, sy = 0;
    for (int yy = std::max(0, by - 1); yy <= std::min(G - 1, by + 1); yy++)
        for (int xx = std::max(0, bx - 1); xx <= std::min(G - 1, bx + 1); xx++) {
            double q = p[yy * G + xx]; w += q; sx += q * (xx + 0.5) * CELL; sy += q * (yy + 0.5) * CELL;
        }
    x = sx / w; y = sy / w;
}

// 机の座標 → マスの目標（まわり 4 マスへ双線形に配る。decode で元に戻る）
inline void target(double x, double y, double* t) {
    std::fill(t, t + NP, 0.0);
    double gx = std::min(G - 1.0, std::max(0.0, x / CELL - 0.5)), gy = std::min(G - 1.0, std::max(0.0, y / CELL - 0.5));
    int x0 = std::min(G - 2, (int)gx), y0 = std::min(G - 2, (int)gy);
    double fx = gx - x0, fy = gy - y0;
    t[y0 * G + x0] += (1 - fx) * (1 - fy); t[y0 * G + x0 + 1] += fx * (1 - fy);
    t[(y0 + 1) * G + x0] += (1 - fx) * fy; t[(y0 + 1) * G + x0 + 1] += fx * fy;
}

// ------------------------------------------------------------------ 保存・読み込み（JSON）
inline nlohmann::json head_json_(const Head& h) {
    nlohmann::json j = {{"r", h.r}, {"U", h.U}, {"V", h.V}, {"a", h.a}};
    if (h.hd) { j["hd"] = h.hd; j["A"] = h.A; j["c"] = h.c; }
    return j;
}
inline void head_from_(const nlohmann::json& j, Head& h) {
    h.r = j["r"]; h.U = j["U"].get<std::vector<double>>(); h.V = j["V"].get<std::vector<double>>(); h.a = j["a"].get<std::vector<double>>();
    h.hd = j.value("hd", 0);
    if (h.hd) { h.A = j["A"].get<std::vector<double>>(); h.c = j["c"].get<std::vector<double>>(); }
}
inline void save_policy(const Policy& P, const std::string& path, const nlohmann::json& info = {}) {
    nlohmann::json j = {{"mu", P.mu}, {"sd", P.sd}, {"pick", head_json_(P.pick)}, {"place", head_json_(P.place)}, {"info", info}};
    std::ofstream(path, std::ios::binary) << j.dump();
}
inline Policy load_policy_str(const std::string& s) {
    auto j = nlohmann::json::parse(s); Policy P;
    P.mu = j["mu"].get<std::vector<double>>(); P.sd = j["sd"].get<std::vector<double>>();
    head_from_(j["pick"], P.pick); head_from_(j["place"], P.place);
    return P;
}

// ------------------------------------------------------------------ 学習データ
// feats: "VLAF" n、続いてシーンごとに seed(u64) とパッチ特徴 64×768 float
struct Feats { std::vector<uint64_t> seeds; std::vector<float> tok; };
inline Feats load_feats(const std::string& path) {
    std::string b = read_file(path); Feats F;
    if (b.size() < 8 || b.compare(0, 4, "VLAF") != 0) throw std::runtime_error("bad feats " + path);
    uint32_t n; std::memcpy(&n, &b[4], 4); size_t o = 8;
    F.seeds.resize(n); F.tok.resize((size_t)n * NP * D);
    for (uint32_t i = 0; i < n; i++) {
        std::memcpy(&F.seeds[i], &b[o], 8); o += 8;
        std::memcpy(&F.tok[(size_t)i * NP * D], &b[o], (size_t)NP * D * 4); o += (size_t)NP * D * 4;
    }
    return F;
}
// texts の埋め込み: "VLAT" n、続いて n×768 float（正規化前）
inline std::vector<float> load_temb(const std::string& path, uint32_t& n) {
    std::string b = read_file(path);
    if (b.size() < 8 || b.compare(0, 4, "VLAT") != 0) throw std::runtime_error("bad temb " + path);
    std::memcpy(&n, &b[4], 4); std::vector<float> e((size_t)n * D); std::memcpy(e.data(), &b[8], e.size() * 4);
    return e;
}

// 1 つの学習例: シーン k の物 i を皿 j へ、文 t で
struct Sample { int scene, item, plate, text; };

// シーンごと・(物, 皿) の組ごとに、split の日本語と英語の文を 1 つずつ選ぶ（python の make_samples と同じ）。
// 物の言い方は「色と形」のほか、机の上でその色（形）の物が 1 つだけなら「色だけ」「形だけ」も使う
inline std::vector<Sample> make_samples(const std::vector<uint64_t>& seeds, const std::vector<Text>& texts, const std::string& split) {
    // (c+1, s+1, p, lang) → その split の文の番号
    auto key = [](int c, int s, int p, int l) { return (((c + 1) * (NSHAPE + 1) + (s + 1)) * NCOLOR + p) * 2 + l; };
    std::vector<std::vector<int>> idx((size_t)(NCOLOR + 1) * (NSHAPE + 1) * NCOLOR * 2);
    for (int i = 0; i < (int)texts.size(); i++) {
        const auto& t = texts[i]; if (t.split != split) continue;
        idx[key(t.c, t.s, t.p, t.lang == "en")].push_back(i);
    }
    std::vector<Sample> out;
    for (int k = 0; k < (int)seeds.size(); k++) {
        Scene sc = make_scene(seeds[k]); Rng r(seeds[k] * 1000003ULL + 7);
        int n = (int)sc.items.size();
        for (int i = 0; i < n; i++) {
            int nc = 0, ns = 0;
            for (const auto& o : sc.items) { nc += o.color == sc.items[i].color; ns += o.shape == sc.items[i].shape; }
            int refs[3][2] = {{sc.items[i].color, sc.items[i].shape}, {sc.items[i].color, -1}, {-1, sc.items[i].shape}};
            for (int j = 0; j < (int)sc.plates.size(); j++)
                for (int q = 0; q < 3; q++) {
                    if ((q == 1 && nc != 1) || (q == 2 && ns != 1)) continue;
                    for (int l = 0; l < 2; l++) {
                        const auto& v = idx[key(refs[q][0], refs[q][1], sc.plates[j].color, l)];
                        if (v.empty()) continue;
                        out.push_back({k, i, j, v[r.below((int)v.size())]});
                    }
                }
        }
    }
    return out;
}

// ------------------------------------------------------------------ 実行（つかむ物と置く点）
constexpr double GRASP_R = 22;   // つかむ点からこの距離までの一番近い物をつかむ
struct Act { double px, py, qx, qy; int item; };   // item: つかんだ物（-1 は空振り）
inline Act act(const Policy& P, const Scene& sc, const float* Pstd, const double* t) {
    double s[NP]; Act A;
    P.pick.scores(Pstd, t, s); decode(s, A.px, A.py);
    P.place.scores(Pstd, t, s); decode(s, A.qx, A.qy);
    A.item = -1; double best = GRASP_R;
    for (int i = 0; i < (int)sc.items.size(); i++) {
        double d = std::hypot(sc.items[i].x - A.px, sc.items[i].y - A.py);
        if (d <= best) { best = d; A.item = i; }
    }
    return A;
}
// 置いた点が皿の内側（縁から 10 内）か
inline bool place_ok(const Plate& p, double x, double y) { return std::hypot(p.x - x, p.y - y) < PLATE_R - 10; }

// ------------------------------------------------------------------ 学習（全例で Adam。python の train と同じ式）
struct Adam {
    std::vector<double> m, v; int t = 0;
    void step(std::vector<double>& w, const std::vector<double>& g, double lr) {
        if (m.empty()) { m.assign(w.size(), 0); v.assign(w.size(), 0); }
        t++; double c1 = 1 - std::pow(0.9, t), c2 = 1 - std::pow(0.999, t);
        for (size_t i = 0; i < w.size(); i++) {
            m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
            w[i] -= lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + 1e-8);
        }
    }
};

// 標準化の平均・標準偏差
inline void fit_norm(Policy& P, const Feats& F) {
    size_t n = F.seeds.size() * NP; P.mu.assign(D, 0); P.sd.assign(D, 0);
    for (size_t i = 0; i < n; i++) for (int d = 0; d < D; d++) P.mu[d] += F.tok[i * D + d];
    for (int d = 0; d < D; d++) P.mu[d] /= n;
    for (size_t i = 0; i < n; i++) for (int d = 0; d < D; d++) { double x = F.tok[i * D + d] - P.mu[d]; P.sd[d] += x * x; }
    for (int d = 0; d < D; d++) P.sd[d] = std::sqrt(P.sd[d] / n) + 1e-6;
}

// 1 つの頭の損失と勾配。Ps: 標準化したパッチ（全シーン）、TT: 文（×√768）、Y: 例ごとの目標 64
// 例はシーンの順に並んでいる前提。シーンを 64 個の塊に分けて並列に計算し、塊の順に足す（スレッド数で結果が変わらない）
inline double head_grad(const Head& h, const std::vector<float>& Ps, int nscene, const std::vector<double>& TT, int ntext,
                        const std::vector<Sample>& S, const std::vector<double>& Y, std::vector<double>& gU, std::vector<double>& gV, std::vector<double>& ga,
                        std::vector<double>& gA, std::vector<double>& gc) {
    const int r = h.r, hd = h.hd; const double inv = 1.0 / std::sqrt((double)r), M = (double)S.size();
    std::vector<double> Vt((size_t)ntext * r, 0.0), Ht((size_t)ntext * std::max(hd, 1));   // 文ごとの v と MLP の隠れ層
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < ntext; t++) h.text_vec(&TT[(size_t)t * D], &Vt[(size_t)t * r], hd ? &Ht[(size_t)t * hd] : nullptr);
    std::vector<int> beg(nscene + 1, 0);              // シーンごとの例の範囲
    for (const auto& s : S) beg[s.scene + 1]++;
    for (int k = 0; k < nscene; k++) beg[k + 1] += beg[k];
    const int NCH = 64;
    std::vector<std::vector<double>> cU(NCH), ca(NCH); std::vector<double> closs(NCH, 0.0);
    std::vector<double> Wm(S.size() * r);              // 例ごとの u^T g
    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < NCH; c++) {
        cU[c].assign((size_t)D * r, 0.0); ca[c].assign(D, 0.0);
        int k0 = (int)((long long)nscene * c / NCH), k1 = (int)((long long)nscene * (c + 1) / NCH);
        std::vector<double> u((size_t)NP * r), lin(NP), Gs((size_t)NP * r), gs(NP), sc(NP), pr(NP);
        for (int k = k0; k < k1; k++) {
            if (beg[k] == beg[k + 1]) continue;
            const float* P = &Ps[(size_t)k * NP * D];
            std::fill(u.begin(), u.end(), 0.0); std::fill(lin.begin(), lin.end(), 0.0);
            for (int i = 0; i < NP; i++) for (int d = 0; d < D; d++) {
                double x = P[(size_t)i * D + d]; const double* row = &h.U[(size_t)d * r]; double* ui = &u[(size_t)i * r];
                for (int q = 0; q < r; q++) ui[q] += x * row[q];
                lin[i] += x * h.a[d];
            }
            std::fill(Gs.begin(), Gs.end(), 0.0); std::fill(gs.begin(), gs.end(), 0.0);
            for (int m = beg[k]; m < beg[k + 1]; m++) {
                const double* v = &Vt[(size_t)S[m].text * r];
                for (int i = 0; i < NP; i++) { double dot = 0; for (int q = 0; q < r; q++) dot += u[(size_t)i * r + q] * v[q]; sc[i] = dot * inv + lin[i]; }
                softmax_(sc.data(), pr.data(), NP);
                const double* y = &Y[(size_t)m * NP];
                double* w = &Wm[(size_t)m * r]; std::fill(w, w + r, 0.0);
                for (int i = 0; i < NP; i++) {
                    if (y[i] > 0) closs[c] -= y[i] * std::log(std::max(pr[i], 1e-300)) / M;
                    double g = (pr[i] - y[i]) / M;
                    gs[i] += g;
                    for (int q = 0; q < r; q++) { Gs[(size_t)i * r + q] += g * v[q] * inv; w[q] += g * u[(size_t)i * r + q] * inv; }
                }
            }
            for (int i = 0; i < NP; i++) for (int d = 0; d < D; d++) {
                double x = P[(size_t)i * D + d]; double* row = &cU[c][(size_t)d * r]; const double* gi = &Gs[(size_t)i * r];
                for (int q = 0; q < r; q++) row[q] += x * gi[q];
                ca[c][d] += x * gs[i];
            }
        }
    }
    gU.assign((size_t)D * r, 0.0); ga.assign(D, 0.0); double loss = 0;
    for (int c = 0; c < NCH; c++) {
        for (size_t i = 0; i < gU.size(); i++) gU[i] += cU[c][i];
        for (int d = 0; d < D; d++) ga[d] += ca[c][d];
        loss += closs[c];
    }
    // gV = Σ_m in_m ⊗ w_m（in は文か MLP の隠れ層。先に文ごとに w をまとめる）
    std::vector<double> Wt((size_t)ntext * r, 0.0);
    for (size_t m = 0; m < S.size(); m++) for (int q = 0; q < r; q++) Wt[(size_t)S[m].text * r + q] += Wm[m * r + q];
    const int vin = h.vin(); const std::vector<double>& IN = hd ? Ht : TT;
    gV.assign((size_t)vin * r, 0.0);
    #pragma omp parallel for schedule(static)
    for (int d = 0; d < vin; d++) for (int t = 0; t < ntext; t++) {
        double x = IN[(size_t)t * vin + d]; for (int q = 0; q < r; q++) gV[(size_t)d * r + q] += x * Wt[(size_t)t * r + q];
    }
    if (hd) {   // MLP へ逆伝播: gz = (Wt V^T) * (h>0)、gA = Σ_t t ⊗ gz、gc = Σ_t gz
        std::vector<double> Gz((size_t)ntext * hd, 0.0);
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < ntext; t++) for (int k = 0; k < hd; k++) {
            if (Ht[(size_t)t * hd + k] <= 0) continue;
            double s = 0; for (int q = 0; q < r; q++) s += Wt[(size_t)t * r + q] * h.V[(size_t)k * r + q];
            Gz[(size_t)t * hd + k] = s;
        }
        gA.assign((size_t)D * hd, 0.0); gc.assign(hd, 0.0);
        #pragma omp parallel for schedule(static)
        for (int d = 0; d < D; d++) for (int t = 0; t < ntext; t++) {
            double x = TT[(size_t)t * D + d]; for (int k = 0; k < hd; k++) gA[(size_t)d * hd + k] += x * Gz[(size_t)t * hd + k];
        }
        for (int t = 0; t < ntext; t++) for (int k = 0; k < hd; k++) gc[k] += Gz[(size_t)t * hd + k];
    }
    return loss;
}

// 学習データ（シーンの特徴・文の埋め込み）を標準化して持つ
struct TrainData {
    std::vector<float> Ps; std::vector<double> TT; int ns = 0, ntext = 0;
    std::vector<double> Ypick, Yplace;
};
inline TrainData prepare(Policy& P, const Feats& F, const std::vector<float>& temb, int ntext, const std::vector<Sample>& S, bool fit) {
    TrainData T; if (fit) fit_norm(P, F);
    T.ns = (int)F.seeds.size(); T.ntext = ntext;
    T.Ps.resize(F.tok.size());
    for (int k = 0; k < T.ns; k++) P.standardize(&F.tok[(size_t)k * NP * D], &T.Ps[(size_t)k * NP * D]);
    T.TT.resize((size_t)ntext * D);
    for (int t = 0; t < ntext; t++) { auto v = text_in(&temb[(size_t)t * D]); std::copy(v.begin(), v.end(), T.TT.begin() + (size_t)t * D); }
    T.Ypick.resize(S.size() * NP); T.Yplace.resize(S.size() * NP);
    for (size_t m = 0; m < S.size(); m++) {
        Scene sc = make_scene(F.seeds[S[m].scene]);
        target(sc.items[S[m].item].x, sc.items[S[m].item].y, &T.Ypick[m * NP]);
        target(sc.plates[S[m].plate].x, sc.plates[S[m].plate].y, &T.Yplace[m * NP]);
    }
    return T;
}

inline Policy train(const Feats& F, const std::vector<float>& temb, int ntext, const std::vector<Sample>& S,
                    int rank, int steps, double lr, double lam, FILE* log, int hidden = 0) {
    Policy P; TrainData T = prepare(P, F, temb, ntext, S, true);
    Rng g(12345); P.pick.init(rank, hidden, g); P.place.init(rank, hidden, g);
    Adam aU[2], aV[2], aa[2], aA[2], ac[2];
    std::vector<double> gU, gV, ga, gA, gc;
    for (int it = 1; it <= steps; it++) {
        double L[2];
        for (int hh = 0; hh < 2; hh++) {
            Head& h = hh ? P.place : P.pick;
            L[hh] = head_grad(h, T.Ps, T.ns, T.TT, ntext, S, hh ? T.Yplace : T.Ypick, gU, gV, ga, gA, gc);
            for (size_t i = 0; i < gU.size(); i++) gU[i] += lam * h.U[i];
            for (size_t i = 0; i < gV.size(); i++) gV[i] += lam * h.V[i];
            aU[hh].step(h.U, gU, lr); aV[hh].step(h.V, gV, lr); aa[hh].step(h.a, ga, lr);
            if (h.hd) { for (size_t i = 0; i < gA.size(); i++) gA[i] += lam * h.A[i]; aA[hh].step(h.A, gA, lr); ac[hh].step(h.c, gc, lr); }
        }
        if (log && (it == 1 || it % 25 == 0 || it == steps)) { std::fprintf(log, "step %d loss pick %.6f place %.6f\n", it, L[0], L[1]); std::fflush(log); }
    }
    return P;
}

// 評価: 例ごとに「正しい物をつかんだ」「正しい皿に置いた」。戻り値 {つかむ, 置く, 両方} の割合
inline std::vector<double> evaluate(const Policy& P, const Feats& F, const std::vector<float>& temb, int ntext, const std::vector<Sample>& S) {
    Policy Q = P; TrainData T = prepare(Q, F, temb, ntext, S, false);
    double a = 0, b = 0, c = 0;
    for (size_t m = 0; m < S.size(); m++) {
        Scene sc = make_scene(F.seeds[S[m].scene]);
        Act A = act(P, sc, &T.Ps[(size_t)S[m].scene * NP * D], &T.TT[(size_t)S[m].text * D]);
        bool ok1 = A.item == S[m].item, ok2 = place_ok(sc.plates[S[m].plate], A.qx, A.qy);
        a += ok1; b += ok2; c += ok1 && ok2;
    }
    double n = (double)S.size();
    return {a / n, b / n, c / n};
}

}  // namespace vla
