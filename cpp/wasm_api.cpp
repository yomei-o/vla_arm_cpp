// ブラウザ用の入口。ページ（描画とシーン）と worker（SigLIP 2 と行動の層）の両方が同じ wasm を使う。
#include "clipvit.hpp"
#include "siglip_text.hpp"
#include "policy.hpp"
#include <emscripten/emscripten.h>
#include <string>

using namespace vla;

static Scene g_scene;
static std::vector<uint8_t> g_rgba;
static std::string g_json;
static clipvit::Weights g_w, g_tw;
static Policy g_pol; static bool g_has_pol = false;
static std::vector<float> g_tok;        // 標準化したパッチ特徴（最後に見た画像）
static std::vector<float> g_text;       // 最後に作った文のベクトル（生）
static clipvit::SigTokenizer g_tk;

static std::string scene_json() {
    char b[160]; std::string s = "{\"items\":[";
    for (size_t i = 0; i < g_scene.items.size(); i++) {
        const auto& it = g_scene.items[i];
        std::snprintf(b, sizeof b, "%s{\"color\":%d,\"shape\":%d,\"x\":%.3f,\"y\":%.3f,\"a\":%.4f}", i ? "," : "", it.color, it.shape, it.x, it.y, it.a); s += b;
    }
    s += "],\"plates\":[";
    for (size_t i = 0; i < g_scene.plates.size(); i++) {
        const auto& p = g_scene.plates[i];
        std::snprintf(b, sizeof b, "%s{\"color\":%d,\"x\":%.3f,\"y\":%.3f}", i ? "," : "", p.color, p.x, p.y); s += b;
    }
    std::snprintf(b, sizeof b, "],\"wood\":%d}", g_scene.wood); s += b;
    return s;
}

extern "C" {
// ---------------------------------------------------------------- ページ側：シーンと描画
EMSCRIPTEN_KEEPALIVE const char* vla_new_scene(double seed) { g_scene = make_scene((uint64_t)seed); g_json = scene_json(); return g_json.c_str(); }
EMSCRIPTEN_KEEPALIVE const char* vla_scene() { g_json = scene_json(); return g_json.c_str(); }
EMSCRIPTEN_KEEPALIVE void vla_set_item(int i, double x, double y) {
    if (i >= 0 && i < (int)g_scene.items.size()) { g_scene.items[i].x = x; g_scene.items[i].y = y; }
}
// つかむ点 (x,y) から GRASP_R 以内の一番近い物（なければ -1）
EMSCRIPTEN_KEEPALIVE int vla_grasp(double x, double y) {
    int item = -1; double best = GRASP_R;
    for (int i = 0; i < (int)g_scene.items.size(); i++) {
        double d = std::hypot(g_scene.items[i].x - x, g_scene.items[i].y - y);
        if (d <= best) { best = d; item = i; }
    }
    return item;
}
// 物 i を (x,y) に置く。近くの空いた所にずらして、置いた位置を [x,y] で返す
EMSCRIPTEN_KEEPALIVE const char* vla_put(int i, double x, double y) {
    free_spot(g_scene, i, x, y); vla_set_item(i, x, y);
    char b[64]; std::snprintf(b, sizeof b, "[%.3f,%.3f]", x, y); g_json = b; return g_json.c_str();
}
// size×size の RGBA。held >= 0 なら、その物を (hx,hy) に lift だけ持ち上げて描く
EMSCRIPTEN_KEEPALIVE const uint8_t* vla_render(int size, int ss, int held, double hx, double hy, double lift) {
    Held h; h.idx = held; h.x = hx; h.y = hy; h.lift = lift;
    auto rgb = render(g_scene, size, ss, h);
    g_rgba.resize((size_t)size * size * 4);
    for (size_t i = 0; i < (size_t)size * size; i++) { for (int c = 0; c < 3; c++) g_rgba[i * 4 + c] = rgb[i * 3 + c]; g_rgba[i * 4 + 3] = 255; }
    return g_rgba.data();
}

// ---------------------------------------------------------------- worker 側：AI
EMSCRIPTEN_KEEPALIVE int vla_load_weights(const uint8_t* p, int n) {
    try { g_w = clipvit::Weights(); g_w.load(p, (size_t)n); return 1; } catch (...) { return 0; }
}
EMSCRIPTEN_KEEPALIVE int vla_load_policy(const char* p, int n) {
    try { g_pol = load_policy_str(std::string(p, (size_t)n)); g_has_pol = true; return 1; } catch (...) { return 0; }
}
// rgb: 256×256×3（カメラ画像）→ パッチ特徴を覚える
EMSCRIPTEN_KEEPALIVE int vla_observe(const uint8_t* rgb) {
    clipvit::Image im; im.w = im.h = 256; im.px.assign(rgb, rgb + 256 * 256 * 3);
    std::vector<float> raw; clipvit::encode_siglip(g_w, clipvit::preprocess_for(g_w, im, true), &raw);
    g_tok.resize(raw.size()); g_pol.standardize(raw.data(), g_tok.data());
    return 1;
}
// ---------------------------------------------------------------- worker 側：言葉（自由な文）
// 言葉側の重み（token_embedding なし）
EMSCRIPTEN_KEEPALIVE int vla_load_text_weights(const uint8_t* p, int n) {
    try { g_tw = clipvit::Weights(); g_tw.load(p, (size_t)n); return 1; } catch (...) { return 0; }
}
EMSCRIPTEN_KEEPALIVE int vla_load_tokenizer(const char* j, int nj, const char* e, int ne) {
    try { g_tk.load(std::string(j, (size_t)nj), std::string(e, (size_t)ne)); return 1; } catch (...) { return 0; }
}
// 文 → 64 個の ID の JSON（ページはこれを見て埋め込みの塊を取ってくる）
EMSCRIPTEN_KEEPALIVE const char* vla_tokenize(const char* text) {
    auto ids = g_tk.encode(text); g_json = "[";
    for (size_t i = 0; i < ids.size(); i++) g_json += (i ? "," : "") + std::to_string(ids[i]);
    g_json += "]"; return g_json.c_str();
}
static std::vector<float> g_rows;
// 埋め込みの行 (64,768) を置く場所
EMSCRIPTEN_KEEPALIVE float* vla_rows_buf() { g_rows.assign((size_t)clipvit::SIG_CONTEXT * D, 0.0f); return g_rows.data(); }
// 行から文のベクトルを作って g_text に置く
EMSCRIPTEN_KEEPALIVE int vla_encode_rows() {
    try { g_text = clipvit::encode_siglip_text_rows(g_tw, g_rows); return 1; } catch (...) { return 0; }
}
// 文のベクトルを置く場所（768 float）
EMSCRIPTEN_KEEPALIVE float* vla_text_buf() { g_text.resize(D); return g_text.data(); }
// 覚えた画像と g_text の文で行動を出す → JSON {pick:[x,y], place:[x,y], hp:[64], hq:[64]}
EMSCRIPTEN_KEEPALIVE const char* vla_act() {
    auto t = text_in(g_text.data());
    double s1[NP], s2[NP], p1[NP], p2[NP], px, py, qx, qy;
    g_pol.pick.scores(g_tok.data(), t.data(), s1); decode(s1, px, py); softmax_(s1, p1, NP);
    g_pol.place.scores(g_tok.data(), t.data(), s2); decode(s2, qx, qy); softmax_(s2, p2, NP);
    char b[64]; std::snprintf(b, sizeof b, "{\"pick\":[%.3f,%.3f],\"place\":[%.3f,%.3f],\"hp\":[", px, py, qx, qy);
    g_json = b;
    for (int i = 0; i < NP; i++) { std::snprintf(b, sizeof b, "%s%.5f", i ? "," : "", p1[i]); g_json += b; }
    g_json += "],\"hq\":[";
    for (int i = 0; i < NP; i++) { std::snprintf(b, sizeof b, "%s%.5f", i ? "," : "", p2[i]); g_json += b; }
    g_json += "]}";
    return g_json.c_str();
}
}
