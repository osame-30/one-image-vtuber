"""部位さがし、描画の範囲、正面が変わっていないかの判定。MCP を使わない計算だけ。"""
from types import SimpleNamespace

import numpy as np


def cx(layer):
    b = layer["bounds"]
    return (b[0] + b[2]) / 2


def area(layer):
    b = layer["bounds"]
    return (b[2] - b[0]) * (b[3] - b[1])


def find_parts(layers):
    """face: the face fill (the layer named "face", else the biggest face-role layer).
    ears: two ear layers, viewer left first, or [] (with a note). lines: the contour beside each ear when it is
    already its own layer ("…line…ear…", face role), keyed "L"/"R" by which side of the face it sits on."""
    faces = [l for l in layers if l.get("role") == "face"]
    face = next((l for l in faces if l["name"] == "face"), None) or max(faces, key=area, default=None)
    ears = sorted((l for l in layers if l.get("role") == "ears"), key=cx)
    notes = []
    if not ears:
        notes.append("耳のレイヤーが無い（髪の中など）ので、耳と輪郭線は飛ばします")
    elif len(ears) == 1:
        notes.append("耳が左右で 1 枚にまとまっているので、耳と輪郭線は飛ばします（PSD で左右に分けると直せます）")
        ears = []
    elif len(ears) > 2:
        notes.append(f"耳のレイヤーが {len(ears)} 枚あるので、耳と輪郭線は飛ばします")
        ears = []
    lines = {}
    if face is not None:
        for l in faces:
            n = l["name"].lower()
            if l is not face and "line" in n and "ear" in n:
                lines["L" if cx(l) < cx(face) else "R"] = l
    return SimpleNamespace(face=face, ears=ears, lines=lines, notes=notes)


def rect_of(layers, pad=0.35):
    """Canvas rect (left, top, width, height), whole pixels, around the layers' bounds, grown by `pad` of their size."""
    b = np.array([l["bounds"] for l in layers], float)
    x0, y0 = b[:, :2].min(0)
    x1, y1 = b[:, 2:].max(0)
    px, py = (x1 - x0) * pad / 2, (y1 - y0) * pad / 2
    return int(x0 - px), int(y0 - py), int(x1 - x0 + 2 * px) + 1, int(y1 - y0 + 2 * py) + 1


SPECKS = 4   # seam pixels allowed past `tol`: a corner of the line layer's box can flip a pixel or two (2 on the
             # pipeline model, 2026-12-06)


def rest_change(a, b, seams=(), tol=64, noise=0):
    """'' when the front view did not change. Pixels inside a seam box (x0, y0, x1, y1 in image px: where a split line
    layer meets the face, grown by 1 px) may differ by up to `tol` (texture filtering at the seam), a few specks more; elsewhere by up to
    `noise` (1 after the glasses are regenerated: their mesh is rebuilt and resampled)."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1)
    seam = np.zeros(d.shape, bool)
    for x0, y0, x1, y1 in seams:
        seam[max(int(y0) - 1, 0):int(y1) + 1, max(int(x0) - 1, 0):int(x1) + 1] = True
    n = int((d[~seam] > noise).sum())
    if n:
        return f"正面の見た目が変わりました（{n} 画素）"
    if int((d > tol).sum()) > SPECKS:
        return f"線の境目の差が大きすぎます（最大 {int(d.max())}）"
    return ""
