"""canvas px -> VTS screen px for a capture: match the rest face (eyes..mouth, opaque) into the front capture by NCC over
scales. usage: python match_vts.py <rest_full.png> <rest box json> <front capture> -> prints scale, offset (screen = s*canvas + t)"""
import json, sys
import numpy as np
from PIL import Image

def gray(im): return np.asarray(im.convert("L"), np.float64)

def ncc(img, tpl):
    th, tw = tpl.shape; t = tpl - tpl.mean(); tn = np.sqrt((t ** 2).sum())
    H, W = img.shape
    F = np.fft.rfft2(img, (H + th, W + tw)); T = np.fft.rfft2(t[::-1, ::-1], (H + th, W + tw))
    corr = np.fft.irfft2(F * T)[th - 1:H, tw - 1:W]
    S = np.pad(img, ((1, 0), (1, 0))).cumsum(0).cumsum(1); S2 = np.pad(img ** 2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    win = lambda A: A[th:, tw:] - A[:-th, tw:] - A[th:, :-tw] + A[:-th, :-tw]
    n = th * tw; var = win(S2) - win(S) ** 2 / n
    return corr / (np.sqrt(np.maximum(var, 1e-9)) * tn)

rest, box, cap = Image.open(sys.argv[1]).convert("RGBA"), json.loads(open(sys.argv[2]).read())["box"], Image.open(sys.argv[3]).convert("RGB")
FACE = (820, 680, 1340, 1120)   # canvas: eyes to mouth, all opaque
bg = Image.new("RGBA", rest.size, (255, 255, 255, 255)); bg.alpha_composite(rest)
tpl_full = bg.convert("RGB").crop((FACE[0] - box[0], FACE[1] - box[1], FACE[2] - box[0], FACE[3] - box[1]))
D = 2
img = gray(cap.resize((cap.width // D, cap.height // D)))
best = None
for s in np.arange(0.50, 0.90, 0.01):
    tw, th = int(tpl_full.width * s / D), int(tpl_full.height * s / D)
    m = ncc(img, gray(tpl_full.resize((tw, th))))
    i = np.unravel_index(np.argmax(m), m.shape)
    if best is None or m[i] > best[0]:
        best = (m[i], s, i)
v, s, (y, x) = best
tx, ty = x * D - FACE[0] * s, y * D - FACE[1] * s
print(json.dumps({"score": round(float(v), 3), "s": round(float(s), 3), "tx": round(float(tx), 1), "ty": round(float(ty), 1)}))
