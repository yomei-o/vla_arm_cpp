# C++ と python で学習した行動の層を比べる。usage: python parity_train.py a.json b.json
import sys, json, numpy as np
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
for k in ("mu", "sd"): print("%s: 最大差 %.2e" % (k, np.abs(np.array(a[k]) - np.array(b[k])).max()))
for h in ("pick", "place"):
    for k in ("U", "V", "a", "A", "c"):
        if k not in a[h]: continue
        x = np.array(a[h][k]); y = np.array(b[h][k])
        print("%s.%s: 最大差 %.2e（値の大きさ %.3f）" % (h, k, np.abs(x - y).max(), np.abs(x).max()))
