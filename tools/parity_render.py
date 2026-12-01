# C++ の vla_cli render と python の scene.render が同じ画素になるか。usage: python parity_render.py vla_cli.exe outdir seeds...
import sys, os, subprocess, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import scene
from PIL import Image
exe, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
tiles = []
for sd in sys.argv[3:]:
    p = os.path.join(out, "s%s.ppm" % sd)
    subprocess.check_call([exe, "render", sd, p])
    a = np.asarray(Image.open(p)); b = scene.render(scene.make_scene(int(sd)))
    d = np.abs(a.astype(int) - b)
    print("seed %s: 違う画素 %d、最大差 %d" % (sd, (d > 0).sum(), d.max()))
    tiles.append(a)
sheet = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles) - len(tiles) % 4, 4)], 0)
Image.fromarray(sheet).save(os.path.join(out, "sheet.png"))
