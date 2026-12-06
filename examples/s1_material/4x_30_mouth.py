"""M-3: smooth the existing open-mouth lines; retain the closed mouth byte-for-byte.
Usage (PowerShell, repo root):
  python -B examples/s1_material/4x_30_mouth.py
Inputs are the immutable mouth_redraw_input snapshot made by 4x_31 --snapshot.
Visible line RGB is copied from original pixai_mouth_01_cc pixels, never painted.
"""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
from scipy.interpolate import CubicSpline

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
K = importlib.import_module('4x_00_common')
Q = importlib.import_module('4x_31_mouth_check')
BOX = Q.BOX
CORNERS = np.array([(995., 1050.), (1176., 1032.)])  # PSD / base_2x coordinates
INNER_COL = (153, 70, 55)
SS = 8
DY = 12


def polygon(points):
    """Coverage at pixel centres, with 8x area sampling and no ringing."""
    w, h = BOX[2] - BOX[0], BOX[3] - BOX[1]
    im = Image.new('L', (w * SS, h * SS))
    p = (np.asarray(points) - BOX[:2] + .5) * SS
    ImageDraw.Draw(im).polygon([tuple(v) for v in p], fill=255)
    return np.array(im.resize((w, h), Image.Resampling.BOX))


def line(name, source):
    old = Q.read(name, Q.SNAP)
    a = old[..., 3].astype(float) / 255
    yy = np.arange(a.shape[0])[:, None]
    # Only the main ridge contributes: detached hooks and faint fringes do not.
    ridge = a * (np.abs(yy - a.argmax(0)[None, :]) <= 2)
    centre = (ridge * yy).sum(0) / np.maximum(ridge.sum(0), 1e-9) + BOX[1]
    xs = np.arange(BOX[0], BOX[2])
    valid = a.max(0) > 0
    centre = ni.gaussian_filter1d(np.interp(xs, xs[valid], centre[valid]), 2)
    # Endpoints belong to BOTH lines. Only the last few pixels are redirected.
    anchor_x = np.r_[CORNERS[0, 0], np.arange(1004, 1173, 8), 1173., CORNERS[1, 0]]
    anchor_y = np.interp(anchor_x, xs, centre)
    anchor_y[[0, -1]] = CORNERS[:, 1]
    curve = CubicSpline(anchor_x, anchor_y)
    x = np.linspace(*CORNERS[:, 0], 1449)
    y, slope = curve(x), curve(x, 1)
    points = np.c_[x, y]
    points[[0, -1]] = CORNERS  # Remove spline floating-point endpoint roundoff.
    normal = np.c_[-slope, np.ones_like(slope)] / np.sqrt(1 + slope**2)[:, None]
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    original_width = ni.gaussian_filter1d(a.sum(0), 4)
    width = np.clip(np.interp(x, xs, original_width) / np.sqrt(1 + slope**2), 1.8, 3.4)
    # A continuous taper over 8px of arc length: no hooked or round cap.
    taper = np.sin(np.minimum(np.minimum(length, length[-1] - length) / 8, 1) * np.pi / 2)
    radius = width * taper / 2
    plus, minus = points + normal * radius[:, None], points - normal * radius[:, None]
    alpha = polygon(np.r_[plus, minus[::-1]])
    alpha[:, xs < CORNERS[0, 0]] = 0
    alpha[:, xs > CORNERS[1, 0]] = 0
    # Retain the steep lower approach in the rightmost column; trimming that
    # column would disconnect the tip. Both geometric endpoints are exact.
    for cx, cy in CORNERS.astype(int):
        value = max(int(alpha[cy - BOX[1], cx - BOX[0]]), 1)
        alpha[cy - BOX[1], cx - BOX[0]] = value
    # Copy the nearest actual source-line pixel. Weak central source pixels
    # use their closest solid neighbour so the lower line has a continuous core.
    donors = (a >= .75) & (np.abs(yy + BOX[1] - centre[None, :]) <= 2)
    idx = ni.distance_transform_edt(~donors, return_distances=False, return_indices=True)
    rgb = source[idx[0], idx[1]]
    inner_edge = plus if name.endswith('upper') else minus
    return rgb, alpha, points, inner_edge, idx


def save(name, rgb, alpha):
    # Reuse the established crop / metadata writer, including its zero-alpha cleanup.
    full_rgb = np.zeros((K.H, K.W, 3), np.uint8)
    full_alpha = np.zeros((K.H, K.W), np.float32)
    sl = np.s_[BOX[1]:BOX[3], BOX[0]:BOX[2]]
    full_rgb[sl], full_alpha[sl] = rgb, alpha.astype(np.float32) / 255
    K.save(name, full_rgb, full_alpha)


def main():
    if not Q.SNAP.exists():
        Q.snapshot()
    closed_hash = Q.digest(Q.OUT / 'mouth_close.png')
    source = np.array(Image.open(Q.OUT / '_work/pixai_mouth_01_cc.png').convert('RGB').crop(
        (BOX[0], BOX[1] - DY, BOX[2], BOX[3] - DY)))
    upper = line('mouth_open_line_upper', source)
    lower = line('mouth_open_line_lower', source)
    # Binary opaque interior. Its boundary follows the INNER sides of both strokes.
    inner = polygon(np.r_[upper[3], lower[3][::-1]]) >= 128
    base = ni.distance_transform_edt(~inner) <= 10
    flat = np.broadcast_to(np.array(INNER_COL, np.uint8), source.shape)
    save('mouth_inner', flat, inner.astype(np.uint8) * 255)
    save('mouth_inner_base', flat, base.astype(np.uint8) * 255)
    for name in ('tongue', 'teeth_upper'):
        old = Q.read(name, Q.SNAP)
        save(name, old[..., :3], np.where(inner, old[..., 3], 0))
    for name, data in [('mouth_open_line_upper', upper), ('mouth_open_line_lower', lower)]:
        save(name, data[0], data[1])
    np.savez(Q.OUT / '_work/m3_geometry.npz', corners=CORNERS, upper=upper[2], lower=lower[2],
             upper_inner=upper[3], lower_inner=lower[3], upper_donors=upper[4], lower_donors=lower[4])
    assert Q.digest(Q.OUT / 'mouth_close.png') == closed_hash
    (Q.REVIEW / 'm3_geometry.json').write_text(json.dumps({
        'coordinates': '2048x3072 PSD / base_2x; x right, y down',
        'corners': CORNERS.astype(int).tolist(), 'interior_rgb': INNER_COL,
        'base_dilation_px': 10, 'taper_arc_px': 8,
        'visible_line_rgb': 'exact nearest solid original pixai_mouth_01_cc pixel; alpha reshaped',
        'input_snapshot': str(Q.SNAP.relative_to(Q.ROOT)),
        'psd_writer_clipping': 'not encoded by existing harness writer; preview clips base to mouth_inner'
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Shared corners:', CORNERS.astype(int).tolist())


if __name__ == '__main__':
    main()
