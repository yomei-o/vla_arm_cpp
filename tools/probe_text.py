# 文のベクトルだけから「物の色」「形」「皿の色」を当てる線形の試し（文のベクトルに役割がどれだけ入っているか）。
# usage: python probe_text.py temb2.bin texts.json [temb_free.bin free_test.json]
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import policy
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
E = policy.load_temb(sys.argv[1]).astype(np.float64); T = json.load(open(sys.argv[2], encoding="utf-8"))
E /= np.linalg.norm(E, axis=1, keepdims=True)
sets = [("test", E, T)]
if len(sys.argv) > 4:
    F = policy.load_temb(sys.argv[3]).astype(np.float64); F /= np.linalg.norm(F, axis=1, keepdims=True)
    sets.append(("free", F, json.load(open(sys.argv[4], encoding="utf-8"))))
tr = [i for i, t in enumerate(T) if t["split"] == "train"]
def fit(X, y, k, steps=500, lr=0.5, lam=1e-4):
    W = np.zeros((X.shape[1], k)); b = np.zeros(k); Y = np.eye(k)[y]
    for _ in range(steps):
        z = X @ W + b; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(y); W -= lr * (X.T @ g + lam * W); b -= lr * g.sum(0)
    return W, b
for key, k in (("c", 6), ("s", 3), ("p", 6)):
    idx = [i for i in tr if T[i][key] >= 0]
    W, b = fit(E[idx] * 28, np.array([T[i][key] for i in idx]), k)
    acc = lambda X, ts, ii: np.mean([np.argmax(X[i] * 28 @ W + b) == ts[i][key] for i in ii])
    out = "%s: 学習 %.3f" % (key, acc(E, T, idx))
    for name, X, ts in sets:
        ii = [i for i, t in enumerate(ts) if t["split"] == name and t[key] >= 0]
        out += "  %s %.3f" % (name, acc(X, ts, ii))
    print(out)
