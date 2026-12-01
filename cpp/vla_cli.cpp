// vla_cli — 言葉で動くロボットアーム（SigLIP 2 ＋ 小さな行動の層）の道具箱。python/vla.py と同じことができる。
//   vla_cli render seed out.ppm [size] [ss]                                   シーンを描く
//   vla_cli feats image_weights.bin seed0 n out.bin                           シーン seed0..seed0+n-1 のパッチ特徴
//   vla_cli texts text_weights.bin tokenizer.json html5_entities.txt instr.json out   文の埋め込み（out.bin と out.json）
//   vla_cli train feats.bin temb.bin instr.json out_policy.json [rank steps lr lam hidden]   hidden>0 で言葉側に MLP
//   vla_cli eval policy.json feats.bin temb.bin instr.json split              split: train / test / fixed
//   vla_cli act image_weights.bin policy.json temb.bin instr.json seed text_no 1 つのシーンで 1 つの指示を実行
//   vla_cli textweb web_dir html5_entities.txt full_text_weights.bin 文...      ブラウザ用の小分けの言葉側で文をベクトルにし、元の重みと比べる
#include "clipvit.hpp"
#include "siglip_text.hpp"
#include "policy.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>

using namespace vla;

static void write_ppm(const std::string& path, const std::vector<uint8_t>& rgb, int w, int h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); std::exit(1); }
    std::fprintf(f, "P6\n%d %d\n255\n", w, h); std::fwrite(rgb.data(), 1, rgb.size(), f); std::fclose(f);
}

static clipvit::Weights load_w(const std::string& path) {
    std::string b = read_file(path); clipvit::Weights w; w.load((const uint8_t*)b.data(), b.size()); return w;
}

// シーンのカメラ画像 → パッチ特徴 (64,768)
static std::vector<float> scene_tokens(const clipvit::Weights& w, const Scene& s) {
    clipvit::Image im; im.w = im.h = 256; im.px = render(s, 256, 4);
    std::vector<float> tok; clipvit::encode_siglip(w, clipvit::preprocess_for(w, im, true), &tok);
    return tok;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: see vla_cli.cpp\n"); return 1; }
    std::string cmd = argv[1];
    try {
        if (cmd == "render" && argc >= 4) {
            int size = argc > 4 ? std::atoi(argv[4]) : 256, ss = argc > 5 ? std::atoi(argv[5]) : 4;
            auto s = make_scene(std::strtoull(argv[2], nullptr, 10));
            write_ppm(argv[3], render(s, size, ss), size, size);
            return 0;
        }
        if (cmd == "feats" && argc >= 6) {
            auto w = load_w(argv[2]);
            uint64_t s0 = std::strtoull(argv[3], nullptr, 10); int n = std::atoi(argv[4]);
            std::vector<float> all((size_t)n * NP * D); double t0 = now();
            int done = 0;
            #pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < n; i++) {
                auto tok = scene_tokens(w, make_scene(s0 + i));
                std::copy(tok.begin(), tok.end(), all.begin() + (size_t)i * NP * D);
                #pragma omp critical
                { if (++done % 200 == 0) { std::fprintf(stderr, "%d / %d (%.0f s)\n", done, n, now() - t0); } }
            }
            FILE* f = std::fopen(argv[5], "wb"); uint32_t un = n;
            std::fwrite("VLAF", 1, 4, f); std::fwrite(&un, 4, 1, f);
            for (int i = 0; i < n; i++) { uint64_t sd = s0 + i; std::fwrite(&sd, 8, 1, f); std::fwrite(&all[(size_t)i * NP * D], 4, (size_t)NP * D, f); }
            std::fclose(f);
            std::printf("%d scenes -> %s (%.0f s)\n", n, argv[5], now() - t0);
            return 0;
        }
        if (cmd == "texts" && argc >= 7) {
            auto w = load_w(argv[2]);
            clipvit::SigTokenizer tk; tk.load(read_file(argv[3]), read_file(argv[4]));
            auto texts = all_texts(nlohmann::json::parse(read_file(argv[5])));
            int n = (int)texts.size();
            std::vector<std::vector<int>> ids(n);
            for (int i = 0; i < n; i++) ids[i] = tk.encode(texts[i].text);     // トークナイザは 1 本で
            std::vector<float> E((size_t)n * D); double t0 = now();
            #pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < n; i++) {
                auto f = clipvit::encode_siglip_text(w, ids[i]);
                std::copy(f.begin(), f.end(), E.begin() + (size_t)i * D);
            }
            std::string out = argv[6];
            FILE* f = std::fopen((out + ".bin").c_str(), "wb"); uint32_t un = n;
            std::fwrite("VLAT", 1, 4, f); std::fwrite(&un, 4, 1, f); std::fwrite(E.data(), 4, E.size(), f); std::fclose(f);
            nlohmann::json j = nlohmann::json::array();
            for (int i = 0; i < n; i++) j.push_back({{"text", texts[i].text}, {"c", texts[i].c}, {"s", texts[i].s}, {"p", texts[i].p}, {"split", texts[i].split}, {"lang", texts[i].lang}, {"ids", ids[i]}});
            std::ofstream(out + ".json", std::ios::binary) << j.dump(1);
            std::printf("%d texts -> %s.bin (%.0f s)\n", n, out.c_str(), now() - t0);
            return 0;
        }
        if (cmd == "train" && argc >= 6) {
            auto F = load_feats(argv[2]); uint32_t nt; auto temb = load_temb(argv[3], nt);
            auto texts = all_texts(nlohmann::json::parse(read_file(argv[4])));
            int rank = argc > 6 ? std::atoi(argv[6]) : 64, steps = argc > 7 ? std::atoi(argv[7]) : 300;
            double lr = argc > 8 ? std::atof(argv[8]) : 3e-3, lam = argc > 9 ? std::atof(argv[9]) : 1e-4;
            int hidden = argc > 10 ? std::atoi(argv[10]) : 0;
            auto S = make_samples(F.seeds, texts, "train");
            std::printf("scenes %zu, samples %zu, rank %d, steps %d, lr %g, lam %g, hidden %d\n", F.seeds.size(), S.size(), rank, steps, lr, lam, hidden);
            double t0 = now();
            auto P = train(F, temb, (int)nt, S, rank, steps, lr, lam, stdout, hidden);
            save_policy(P, argv[5], {{"scenes", F.seeds.size()}, {"samples", S.size()}, {"rank", rank}, {"steps", steps}, {"lr", lr}, {"lam", lam}, {"hidden", hidden}});
            std::printf("trained by C++ -> %s (%.0f s)\n", argv[5], now() - t0);
            return 0;
        }
        if (cmd == "eval" && argc >= 7) {
            auto P = load_policy_str(read_file(argv[2]));
            auto F = load_feats(argv[3]); uint32_t nt; auto temb = load_temb(argv[4], nt);
            auto texts = all_texts(nlohmann::json::parse(read_file(argv[5])));
            for (int i = 6; i < argc; i++) {
                auto S = make_samples(F.seeds, texts, argv[i]);
                std::vector<Sample> ja, en;
                for (auto& s : S) (texts[s.text].lang == "ja" ? ja : en).push_back(s);
                for (auto* v : {&S, &ja, &en}) {
                    if (v->empty()) continue;
                    auto r = evaluate(P, F, temb, (int)nt, *v);
                    std::printf("%s %s: n=%zu  pick %.4f  place %.4f  both %.4f\n", argv[i], v == &S ? "all" : v == &ja ? "ja" : "en", v->size(), r[0], r[1], r[2]);
                }
            }
            return 0;
        }
        if (cmd == "act" && argc >= 8) {
            auto w = load_w(argv[2]); auto P = load_policy_str(read_file(argv[3]));
            uint32_t nt; auto temb = load_temb(argv[4], nt);
            auto texts = all_texts(nlohmann::json::parse(read_file(argv[5])));
            auto sc = make_scene(std::strtoull(argv[6], nullptr, 10)); int ti = std::atoi(argv[7]);
            auto raw = scene_tokens(w, sc); std::vector<float> Ps(raw.size()); P.standardize(raw.data(), Ps.data());
            auto t = text_in(&temb[(size_t)ti * D]);
            Act A = act(P, sc, Ps.data(), t.data());
            std::printf("%s\npick (%.2f, %.2f) -> item %d, place (%.2f, %.2f)\n", texts[ti].text.c_str(), A.px, A.py, A.item, A.qx, A.qy);
            return 0;
        }
        if (cmd == "textweb" && argc >= 6) {
            std::string dir = argv[2];
            std::string wb = read_file(dir + "/tw0.bin") + read_file(dir + "/tw1.bin");
            clipvit::Weights tw; tw.load((const uint8_t*)wb.data(), wb.size());
            clipvit::SigTokenizer tk; tk.load(read_file(dir + "/tok.json"), read_file(argv[3]));
            auto full = load_w(argv[4]);
            for (int a = 5; a < argc; a++) {
                auto ids = tk.encode(argv[a]);
                std::vector<float> rows((size_t)ids.size() * D);
                for (size_t i = 0; i < ids.size(); i++) {      // 1024 行ずつの塊から 1 行（scale + 768 int8）
                    char nm[32]; std::snprintf(nm, sizeof nm, "/emb/e%03d.bin", ids[i] / 1024);
                    std::string ch = read_file(dir + nm); size_t o = (size_t)(ids[i] % 1024) * (4 + D);
                    float sc; std::memcpy(&sc, &ch[o], 4);
                    for (int d = 0; d < D; d++) rows[i * D + d] = (int8_t)ch[o + 4 + d] * sc;
                }
                auto f = clipvit::encode_siglip_text_rows(tw, rows), g = clipvit::encode_siglip_text(full, ids);
                double ab = 0, aa = 0, bb = 0, mx = 0;
                for (int d = 0; d < D; d++) { ab += (double)f[d] * g[d]; aa += (double)f[d] * f[d]; bb += (double)g[d] * g[d]; mx = std::max(mx, (double)std::fabs(f[d] - g[d])); }
                int nt = 0; for (int x : ids) nt += x != 0;
                std::printf("%s: トークン %d、cos %.8f、最大差 %.2e\n", argv[a], nt, ab / std::sqrt(aa * bb), mx);
            }
            return 0;
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
    std::fprintf(stderr, "unknown command or missing arguments\n"); return 1;
}
