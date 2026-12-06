"""Vowel mouths shaped after drawn references (S3, 2026-11-26).

The owner found psd2live's い/う/え/お "気持ち悪い" (あ is fine): its mouth.vowel blend shapes only push the drawn open
mouth around (う came out as a tall diamond, 115 x 88 px at open .3; お/え/い as boats). PixAI repainted the mouth of the
original picture as each vowel (work/s1/pixai_vowels, same settings as pixai_mouth_01); their outlines are the targets.
The drawn art stays the one the owner likes; only its shape changes per vowel.

How: the parent of every mouth mesh (lines, inside, teeth, tongue, closed line) is psd2live's "Mouth Deformer", a 2x2
warp. It is resampled to N x N (exact, 0.0007 parent units) and gets one additive (blend-shape) form per vowel, fitted
in closed loop at OPEN_REF with the vowel at 1: render the mouth (上唇线 + 下唇线 + 口腔), take its outline (top and bottom
edge per column, corner to corner), compare it with the reference outline scaled to the vowel's SIZE and placed on the
closed line, and solve the lattice moves by least squares (bilinear weights; smoothness and a pull to zero keep the
lattice calm). Measured: the warp's space maps to canvas affinely (residual 0.00 px, from the moc3), its points are
row-major ((N+1) per row), and author_axis moves them in that space (a row moved 10 px moved the lower lip 6 of the
predicted 6.7 px); the additive forms reach the VTube Studio moc3. Editing psd2live's own vowel shapes per vertex had
failed its geometry gate (2026-11-25); the warp forms pass ("safe": true).
Each pass runs in its own server (mouth_seam_fit.session: the heap never comes back). The lattice moves made so far are
kept beside dst (<dst>.vowels.json, written after each saved pass) to place the outline points in the warp; a dst newer
than its side file (a rebuild) starts fresh. It stops when no vowel can move without folding a vowel mix in the lattice
(the gate checks every mix, e.g. I+O+U at head Y 30): う and お keep a small point at the bottom (2026-11-26: い 196 x 50,
う 87 x 72, え 192 x 63, お 115 x 108 px at open .15; targets 196 x 52, 80 x 70, 192 x 64, 114 x 110).
usage (from the repo root, python):
  python harness/tools/vowel_fit.py <src.psd2live> <dst.psd2live>              # fit (4-5 min per pass, 3-4 passes)
  python harness/tools/vowel_fit.py <dst> <dst> --seed <other>.vowels.json      # same rig, other variant: replay, then check
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import mouth_seam_fit as msf
from p2l_mcp import ROOT
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MD = "warp:modifier:m1:" + "shared/deformer:DeformMouthShapeBoth".encode().hex()
N = 16                       # lattice divisions (cell ~21 x 12 px)
BOX = (860, 930, 480, 280)   # canvas px rendered
REST = {"ParamMouthPuckerWiden": 0.0, "ParamMouthForm": 0.0}   # VTS rest (no resting pucker since 11-27)
OPEN_REF = 0.15              # psd2live's vowels open the mouth themselves (う at .3: 88 px tall); fitted at .3 the
                             # forms had to squeeze it back 20-26 px each, and I+U+E then folded the lattice (the gate
                             # refused I+O+U at head Y 30). At .15 they squeeze half as much; more opening adds on top.
LAYERS = ("上唇线", "下唇线", "口腔")
REF = ROOT / "work/s1/pixai_vowels"
ORIG = ROOT / "input/original.webp"
# vowel: (reference, width, height) in canvas px at OPEN_REF. Ratios height/width after the mouth study (README §3):
# い 0.27, う 0.94, え 0.33, お 1.02 (あ is 167 x 105 there and stays). え's drawing (105 x 47) was taller than あ: squashed.
# う/お: rounder first, size second - at 66 x 62 / 112 x 114 the vowel mixes folded before the pointed bottom went round.
SIZE = {"ParamI": ("pixai_i_01.webp", 196, 52), "ParamU": ("pixai_u_02.webp", 80, 70),
        "ParamE": ("pixai_e_02.webp", 192, 64), "ParamO": ("pixai_o_02.webp", 114, 110)}
S = 33                       # outline samples per edge
LAM_S, LAM_0 = 0.6, 0.02     # smoothness (Laplacian of the whole move), pull to zero (weak: regions move together)
DAMP, TOL, PASSES = 0.85, 2.0, 5
FOLD = 0.2                   # smallest lattice cell area kept in any vowel mix (head angles squash the lattice further)


def outline(m):
    """Top and bottom edge of a mask per column, corner to corner, as S samples: (x, top, bottom) in mask px."""
    ys, xs = np.nonzero(m)
    cols = np.arange(xs.min(), xs.max() + 1)
    up = np.array([ys[xs == x].min() if (xs == x).any() else np.nan for x in cols], float)
    lo = np.array([ys[xs == x].max() if (xs == x).any() else np.nan for x in cols], float)
    ok = ~np.isnan(up)
    up, lo = (np.interp(cols, cols[ok], a[ok]) for a in (up, lo))
    t = np.linspace(0, len(cols) - 1, S)
    return cols[0] + t, np.interp(t, np.arange(len(cols)), up), np.interp(t, np.arange(len(cols)), lo)


def drawn(path):
    """The mouth of a repaint (or the closed line of the original): mask of what is not skin around the mouth."""
    im = np.asarray(Image.open(path).convert("RGB"), float)
    x0, y0, x1, y1 = 452, 470, 632, 610
    c = im[y0:y1, x0:x1]
    ring = np.concatenate([c[:4].reshape(-1, 3), c[-4:].reshape(-1, 3), c[:, :4].reshape(-1, 3), c[:, -4:].reshape(-1, 3)])
    m = np.sqrt(((c - np.median(ring, 0)) ** 2).sum(-1)) > 40
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m &= ((xx - 542) / 75) ** 2 + ((yy - 538) / 48) ** 2 <= 1   # the repaint mask, a little larger
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    lab, n = ndi.label(m)
    m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    x, up, lo = outline(m)
    up = ndi.uniform_filter1d(ndi.minimum_filter1d(up, 3), 3)   # teeth touching the outline nick its top
    return x + x0, up + y0, lo + y0


def targets():
    """Reference outlines normalized to their own box, and how much of each sits above the original closed line."""
    _, cu, cl = drawn(ORIG)
    closed = float(np.median((cu + cl) / 2))
    out = {}
    for v, (f, w, h) in SIZE.items():
        x, up, lo = drawn(REF / f)
        up, lo = (up + up[::-1]) / 2, (lo + lo[::-1]) / 2   # symmetric: the drawings lean (い's right corner 10 px up)
        top, hh = up.min(), lo.max() - up.min()
        out[v] = {"up": (up - top) / hh, "lo": (lo - top) / hh, "w": w, "h": h, "above": float(np.clip((closed - top) / hh, 0, 0.5))}
    return out


def alpha(lid, vals):
    """One layer's alpha over BOX (mouth_seam_fit.alpha, wider box)."""
    import base64, io
    req = {"viewport": {"mode": "canvas_rect", "left": BOX[0], "top": BOX[1], "width": BOX[2], "height": BOX[3]},
           "columns": 1, "target_long_edge": BOX[2], "include_layer_ids": [lid]}
    res = msf.g.c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [vals]}}})
    im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image").convert("RGBA")
    head = im.height - round(im.width * BOX[3] / BOX[2])
    return np.asarray(im.crop((0, head, im.width, im.height)))[..., 3].astype(float) / 255


def req():
    import uuid
    ov = msf.g.c.call("workspace_overview", {"request": {}})["data"]
    return {"state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id")}


def render(vals):
    a = np.maximum.reduce([alpha(lid, vals) for lid in LIDS])
    return outline(ndi.binary_fill_holes(a > 0.5))


class Lattice:
    """Canvas <-> warp space (affine, from the moc3) and the bilinear weights of the (N+1)^2 points."""

    def __init__(self, A, B):
        self.A, self.B = np.asarray(A), np.asarray(B)
        g = np.linspace(0, 1, N + 1)
        self.grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)   # row-major: index i*(N+1)+j -> (u=j/N, v=i/N)
        lap = np.zeros(((N + 1) ** 2,) * 2)
        for i in range(N + 1):
            for j in range(N + 1):
                k = i * (N + 1) + j
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a <= N and 0 <= b <= N:
                        lap[k, k] += 1; lap[k, a * (N + 1) + b] -= 1
        self.lap = lap

    def weights(self, uv):
        W = np.zeros((len(uv), (N + 1) ** 2))
        for r, (u, v) in enumerate(uv):
            fx, fy = np.clip(u * N, 0, N - 1e-6), np.clip(v * N, 0, N - 1e-6)
            j, i = int(fx), int(fy)
            a, b = fx - j, fy - i
            for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (0, 1, a * (1 - b)), (1, 0, (1 - a) * b), (1, 1, a * b)):
                W[r, (i + di) * (N + 1) + j + dj] = w
        return W

    def uv(self, P, C):
        """Warp-space position of canvas points under the moves C ((N+1)^2 x 2 px) made so far."""
        uv = np.linalg.solve(self.A, (P - self.B).T).T
        for _ in range(6):
            uv = np.linalg.solve(self.A, (P - self.B - self.weights(uv) @ C).T).T
        return uv

    def solve(self, P, D, C):
        """Lattice step so the points P move by D, keeping C + step smooth and small."""
        W = self.weights(self.uv(P, C))
        K = (N + 1) ** 2
        M = np.vstack([W, LAM_S * self.lap, LAM_0 * np.eye(K)])
        step = np.zeros((K, 2))
        for ax in (0, 1):
            rhs = np.concatenate([D[:, ax], -LAM_S * self.lap @ C[:, ax], -LAM_0 * C[:, ax]])
            step[:, ax] = np.linalg.lstsq(M, rhs, rcond=None)[0]
        return step

    def folds(self, C):
        """Smallest cell area ratio after the moves (1 = unchanged, <= 0 = folded)."""
        P = (self.A @ self.grid.T).T + self.B + C
        P = P.reshape(N + 1, N + 1, 2)
        e1, e2 = P[:-1, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, :-1]
        area = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
        return float(area.min() / (np.linalg.det(self.A) / N / N))


def affine(src):
    """Warp space -> canvas: the closed line's points (no open axis) from psd2live vs the same points in a moc3 export."""
    from cubism_eval import Moc
    from p2l_review import p2l
    out = ROOT / "work/s3/vowel_export"
    out.mkdir(parents=True, exist_ok=True)
    p2l(["export", str(Path(src).resolve()), "--target", "vtube-studio", "--name", "vowel", "--output", str(out)], out / "export.log")
    m = Moc(out / "vowel.moc3")
    m.set()
    return m


LIDS = []


def author(v, C, idx=None):
    """Add the lattice moves C (px) to vowel v's additive form."""
    lat = Lattice(*SEED["AB"])
    idx = np.nonzero(np.hypot(*C.T) > 0.05)[0] if idx is None else idx
    msf.g.job(msf.g.c.call("author_axis", {"request": {"state": msf.g.state(), "summary": f"vowel shape {v}", "parameter": {"id": v},
        "shapes": [{"target": MD, "value": 1.0, "operations": binary_ops(np.linalg.solve(lat.A, C.T).T, idx)}]}})["data"])


SEED = {}


def measure(r):
    """First session: lattice resolution, the closed line, the topology for the affine map (and a seed's moves)."""
    LIDS[:] = [r.L[n] for n in LAYERS]
    msf.g.job(msf.g.c.call("workspace_call", {"operation": "warp_set_topology", "request": {
        "target": MD, "rows": N, "columns": N, **req()}})["data"])
    for v, C in SEED.get("C", {}).items():
        author(v, C)
    a = alpha(r.L[msf.CLOSED], {**REST, "ParamMouthOpenY": 0.0})
    ys, xs = np.nonzero(a > 0.4)
    topo = msf.g.c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": r.closed, "limit": 4096}})["data"]["items"]
    return {"cx": BOX[0] + (xs.min() + xs.max()) / 2, "cy": BOX[1] + float(ys.mean()), "topo": topo, "closed": r.closed}


def binary_ops(dn, idx, bits=7):
    """Per-point moves as at most 16 translates (the schema's limit per shape): per axis one move of all points to the
    smallest value, then bit b of each point's level (0..2^bits-1) adds 2^b steps. Error <= half a step (~0.2 px)."""
    ops = []
    for ax in (0, 1) if len(idx) else ():
        v = dn[idx, ax]
        lo, q = v.min(), (v.max() - v.min()) / (2 ** bits - 1)
        unit = lambda d: [d, 0.0] if ax == 0 else [0.0, d]
        ops.append({"type": "translate", "delta": unit(float(lo)), "selection": {"indices": idx.tolist()}})
        if q <= 0:
            continue
        n = np.round((v - lo) / q).astype(int)
        for b in range(bits):
            sel = idx[(n >> b) & 1 == 1]
            if len(sel):
                ops.append({"type": "translate", "delta": unit(float(q * 2 ** b)), "selection": {"indices": sel.tolist()}})
    return ops


def fit(r, lat, tgt, mouth, C):
    """One pass: measure every vowel, move its additive lattice form. Returns the largest error before the pass (px)."""
    LIDS[:] = [r.L[n] for n in LAYERS]
    worst, moved = 0.0, 0
    for v, t in tgt.items():
        x, up, lo = render({**REST, "ParamMouthOpenY": OPEN_REF, v: 1.0})
        x, up, lo = x + BOX[0], up + BOX[1], lo + BOX[1]
        top = mouth["cy"] - t["above"] * t["h"]
        xt = mouth["cx"] + (np.linspace(0, 1, S) - 0.5) * t["w"]
        P = np.r_[np.c_[x, up], np.c_[x, lo]]
        T = np.r_[np.c_[xt, top + t["up"] * t["h"]], np.c_[xt, top + t["lo"] * t["h"]]]
        D = T - P
        err = float(np.abs(D).max())
        worst = max(worst, err)
        print(f"  {v}: {x[-1] - x[0]:5.1f} x {(lo - up).max():5.1f} px (target {t['w']} x {t['h']}), max err {err:5.1f} px", flush=True)
        if err < TOL:
            continue
        step = DAMP * lat.solve(P, D, C[v])
        others = [w for w in C if w != v]   # the gate also checks every vowel mix (I+O+U at head Y 30 squashed a cell)
        mixes = [sum((C[w] for j, w in enumerate(others) if m >> j & 1), np.zeros_like(step)) for m in range(2 ** len(others))]
        for _ in range(6):
            if min(lat.folds(C[v] + step + x) for x in mixes) >= FOLD:
                break
            step *= 0.5
        else:
            print(f"    {v}: any step folds a vowel mix, none this pass", flush=True)
            continue
        C[v] += step
        dn = np.linalg.solve(lat.A, step.T).T   # px -> warp space (= rig_deform's normalized units here)
        ops = binary_ops(dn, np.nonzero(np.hypot(*step.T) > 0.05)[0])
        if not ops:   # every point moves < 0.05 px: as good as it gets
            C[v] -= step
            continue
        for tries in range(4):   # the geometry gate refuses a step that folds a mesh in some blend combination: halve it
            d = msf.g.c.call("author_axis", {"request": {"state": msf.g.state(), "summary": f"vowel shape {v}", "parameter": {"id": v},
                                                         "shapes": [{"target": MD, "value": 1.0, "operations": ops}]}})["data"]
            while d.get("terminal") is False:
                d = msf.g.c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
            if d.get("status") == "completed":
                moved += 1
                break
            diag = d.get("error", {}).get("diagnostics", {})
            print(f"    refused ({d.get('status')}): " + json.dumps({k: diag[k] for k in diag if k != "affectedTargets"}, ensure_ascii=False)[:1500], flush=True)
            C[v] -= step / 2; step /= 2
            ops = binary_ops(np.linalg.solve(lat.A, step.T).T, np.nonzero(np.hypot(*step.T) > 0.05)[0])
        else:
            C[v] -= step
            print(f"    {v}: no step this pass", flush=True)
    return worst, moved


def main():
    src, dst = sys.argv[1:3]
    side = Path(dst + ".vowels.json")
    if "--seed" in sys.argv:   # same rig, other variant (model_fang): start from the moves fitted on model
        st = json.loads(Path(sys.argv[sys.argv.index("--seed") + 1]).read_text())
        SEED.update(C={v: np.array(st["C"][v]) for v in SIZE}, AB=(st["A"], st["B"]))
    tgt = targets()
    # carry on only where the side file is newer than dst (a rebuild rewrites dst with no vowel forms: start fresh)
    if Path(src).resolve() == Path(dst).resolve() and side.exists() and side.stat().st_mtime >= Path(dst).stat().st_mtime:
        st = json.loads(side.read_text())
        C = {v: np.array(st["C"][v]) for v in SIZE}
        mouth, lat = st["mouth"], Lattice(st["A"], st["B"])
    else:
        mouth = msf.session(src, dst, measure)
        m = affine(dst)
        it = np.array(mouth.pop("topo"), float)
        X = m.verts(mouth.pop("closed").split(":", 1)[1])[it[:, 0].astype(int)]
        coef = np.linalg.lstsq(np.c_[it[:, 1:3], np.ones(len(it))], X, rcond=None)[0]
        lat = Lattice(coef[:2].T, coef[2])
        C = {v: SEED["C"][v].copy() if SEED else np.zeros(((N + 1) ** 2, 2)) for v in SIZE}
        print("warp -> canvas", coef.round(2).tolist(), "closed line centre", round(mouth["cx"], 1), round(mouth["cy"], 1))
    for p in range(PASSES):
        print(f"vowel pass {p}", flush=True)
        err, moved = msf.session(dst, dst, lambda r: fit(r, lat, tgt, mouth, C))
        side.write_text(json.dumps({"A": lat.A.tolist(), "B": lat.B.tolist(), "mouth": mouth, "C": {v: C[v].tolist() for v in C}}))
        if err < TOL or not moved:   # う/お keep a pointed bottom the lattice cannot round without folding a vowel mix
            print(f"vowel shapes: max error {err:.1f} px, {'within ' + str(TOL) if err < TOL else 'no step left that keeps every vowel mix unfolded'}")
            return
    print(f"vowel shapes: stopped after {PASSES} passes, last max error {err:.1f} px")


if __name__ == "__main__":
    main()
