# C++ と python のパッチ特徴（feats）を、先頭のシーンで比べる。usage: python parity_feats.py cpp.feats py.feats
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import policy
sa, A = policy.load_feats(sys.argv[1]); sb, B = policy.load_feats(sys.argv[2])
n = len(sb); assert sa[:n] == sb
a = A[:n].reshape(-1, 768).astype(np.float64); b = B.reshape(-1, 768).astype(np.float64)
cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
print("シーン %d × 64 パッチ: cos 最小 %.8f、最大差 %.2e（値の大きさ %.2f）" % (n, cos.min(), np.abs(a - b).max(), np.abs(a).max()))
