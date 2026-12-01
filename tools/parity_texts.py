# C++ の vla_cli texts と python の vla.py texts の結果を比べる。usage: python parity_texts.py cpp_prefix py_prefix
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "python"))
import policy
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
A = policy.load_temb(sys.argv[1] + ".bin"); B = policy.load_temb(sys.argv[2] + ".bin")
ja = json.load(open(sys.argv[1] + ".json", encoding="utf-8")); jb = json.load(open(sys.argv[2] + ".json", encoding="utf-8"))
n = len(B); same = sum(ja[i]["ids"] == jb[i]["ids"] and ja[i]["text"] == jb[i]["text"] for i in range(n))
cos = [float(A[i] @ B[i] / np.linalg.norm(A[i]) / np.linalg.norm(B[i])) for i in range(n)]
print("文 %d: トークン一致 %d、cos 最小 %.8f、最大差 %.2e" % (n, same, min(cos), np.abs(A[:n] - B).max()))
for i in (0, n - 1): print(" ", jb[i]["text"])
