# デモ用のファイルを作る: docs/model/policy.json（桁を詰める）、fixed.bin / fixed.json（決まった文のベクトル）
# usage: python export_web.py policy.json temb_prefix out_dir
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import policy
pol, pre, out = sys.argv[1:4]
j = json.load(open(pol))
r6 = lambda v: [float("%.6g" % x) for x in v]
j["mu"] = r6(j["mu"]); j["sd"] = r6(j["sd"])
for h in ("pick", "place"):
    for k in ("U", "V", "a", "A", "c"):
        if k in j[h]: j[h][k] = r6(j[h][k])
open(os.path.join(out, "policy.json"), "w").write(json.dumps(j, separators=(",", ":")))
E = policy.load_temb(pre + ".bin"); T = json.load(open(pre + ".json", encoding="utf-8"))
idx = [i for i, t in enumerate(T) if t["split"] == "fixed"]
E[idx].astype(np.float32).tofile(os.path.join(out, "fixed.bin"))
json.dump([{k: T[i][k] for k in ("text", "c", "s", "p")} for i in idx], open(os.path.join(out, "fixed.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("fixed %d texts, policy -> %s" % (len(idx), out))
