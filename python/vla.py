"""vla.py — 言葉で動くロボットアーム（SigLIP 2 ＋ 小さな行動の層）の Python 版。C++ の vla_cli と同じコマンド。
  python vla.py render seed out.png [size] [ss]
  python vla.py feats image_weights.bin seed0 n out.bin
  python vla.py texts text_weights.bin tokenizer.json instr.json out [最初の n 文だけ]
  python vla.py train feats.bin temb.bin instr.json out_policy.json [rank steps lr lam hidden]
  python vla.py eval policy.json feats.bin temb.bin instr.json split...
  python vla.py act image_weights.bin policy.json temb.bin instr.json seed text_no
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene, policy, clipvit

def scene_tokens(w, sc):
    x = clipvit.preprocess_for(w, scene.render(sc, 256, 4), "pad")
    return clipvit.encode_siglip(w, x, tokens=True)[1]

def main(a):
    cmd = a[0]
    if cmd == "render":
        from PIL import Image
        size = int(a[3]) if len(a) > 3 else 256; ss = int(a[4]) if len(a) > 4 else 4
        Image.fromarray(scene.render(scene.make_scene(int(a[1])), size, ss)).save(a[2])
    elif cmd == "feats":
        w = clipvit.load_weights(a[1]); s0, n = int(a[2]), int(a[3])
        seeds = list(range(s0, s0 + n)); tok = np.stack([scene_tokens(w, scene.make_scene(s)) for s in seeds])
        policy.save_feats(a[4], seeds, tok); print("%d scenes -> %s" % (n, a[4]))
    elif cmd == "texts":
        import siglip_text
        w = clipvit.load_weights(a[1]); tk = siglip_text.Tokenizer(a[2])
        texts = policy.all_texts(json.load(open(a[3], encoding="utf-8")))
        if len(a) > 5: texts = texts[:int(a[5])]
        E = []; J = []
        for t in texts:
            ids = tk.encode(t["text"]); E.append(siglip_text.encode_text(w, ids)); J.append(dict(t, ids=ids))
        policy.save_temb(a[4] + ".bin", np.stack(E))
        json.dump(J, open(a[4] + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("%d texts -> %s.bin" % (len(texts), a[4]))
    elif cmd == "train":
        seeds, tok = policy.load_feats(a[1]); temb = policy.load_temb(a[2])
        texts = policy.all_texts(json.load(open(a[3], encoding="utf-8")))
        rank = int(a[5]) if len(a) > 5 else 64; steps = int(a[6]) if len(a) > 6 else 300
        lr = float(a[7]) if len(a) > 7 else 3e-3; lam = float(a[8]) if len(a) > 8 else 1e-4
        hidden = int(a[9]) if len(a) > 9 else 0
        S = policy.make_samples(seeds, texts, "train")
        print("scenes %d, samples %d, rank %d, steps %d, lr %g, lam %g, hidden %d" % (len(seeds), len(S), rank, steps, lr, lam, hidden))
        t0 = time.time()
        P = policy.train(seeds, tok, temb, S, rank, steps, lr, lam, log=lambda s: print(s, flush=True), hidden=hidden)
        policy.save_policy(P, a[4], {"scenes": len(seeds), "samples": len(S), "rank": rank, "steps": steps, "lr": lr, "lam": lam, "hidden": hidden})
        print("trained by Python -> %s (%.0f s)" % (a[4], time.time() - t0))
    elif cmd == "eval":
        P = policy.load_policy(a[1]); seeds, tok = policy.load_feats(a[2]); temb = policy.load_temb(a[3])
        texts = policy.all_texts(json.load(open(a[4], encoding="utf-8")))
        for split in a[5:]:
            S = policy.make_samples(seeds, texts, split)
            for name, v in (("all", S), ("ja", [s for s in S if texts[s[3]]["lang"] == "ja"]), ("en", [s for s in S if texts[s[3]]["lang"] == "en"])):
                if not v: continue
                r = policy.evaluate(P, seeds, tok, temb, v)
                print("%s %s: n=%d  pick %.4f  place %.4f  both %.4f" % (split, name, len(v), *r))
    elif cmd == "act":
        w = clipvit.load_weights(a[1]); P = policy.load_policy(a[2]); temb = policy.load_temb(a[3])
        texts = policy.all_texts(json.load(open(a[4], encoding="utf-8")))
        sc = scene.make_scene(int(a[5])); ti = int(a[6])
        Ps = policy.standardize(P, scene_tokens(w, sc))
        px, py, qx, qy, item = policy.act(P, sc, Ps, policy.text_in(temb[ti]))
        print(texts[ti]["text"]); print("pick (%.2f, %.2f) -> item %d, place (%.2f, %.2f)" % (px, py, item, qx, qy))
    else:
        print(__doc__); sys.exit(1)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    main(sys.argv[1:])
