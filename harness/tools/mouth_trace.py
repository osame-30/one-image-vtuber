"""Open the drawn mouth without squashing its lines (S3, 2026-11-27).

The mouth parts are now the PixAI open mouth itself (examples/s1_material/4x_33_mouth_from_pixai.py). psd2live closes the open
mouth by squashing it toward its middle, so the thin PixAI lines collapsed to nothing at open .05-.1 (the closed line
had already faded out there: the mouth vanished). This rewrites the opening keys of the lip lines and the inside so that
at each opening the drawing is the open drawing (open 1, at that MouthForm) brought toward the closed line:
  s = opening (the key's ParamMouthOpenY), x scaled about the centre from the closed line's width (s 0) to the drawn
  width (s 1), the centre line of each lip line at (1-s) * closed line + s * drawn centre line, every vertex keeping its
  offset from its line's centre line (the stroke keeps its drawn thickness and hooks); the inside is plain blended.
Exact, no loop: the mouth warp maps to canvas affinely (residual 0.00 px, measured on the closed line from a moc3 export),
so each vertex target converts to the mesh's own normalized units at its key. Only PressLipOpen 0 keys are written
(nothing drives Press). Teeth/tongue/inside colour stay psd2live's: they are clipped by the inside (口腔).
usage (from the repo root, python): python harness/tools/mouth_trace.py <baked.psd2live>   (in place)
"""
import itertools, sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import mouth_seam_fit as msf
import vowel_fit as vf
from p2l_mcp import ROOT
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

F, O, P = msf.F, msf.O, msf.P
PRESS = {}   # {P: 0.0} while the mesh has a PressLipOpen axis (mouth.capture on); set in measure
LINES = {"mesh:ArtMeshMouth": "上唇线", "mesh:ArtMeshMouth2": "下唇线"}
INSIDE = "mesh:ArtMeshMouth4"   # 口腔
OPENINGS = (0.01, 0.05, 0.25, 0.5, 1.0)
HALF = 4.0                      # px of a lip line kept around its centre when shut; the corners' hooks and the inside-wall
                                # strokes fold onto the line (kept whole they stood out as a bow tie at open .01-.1)
PER_SESSION = 18                # single-change calls per server (the heap: see mouth_seam_fit)


def centre(v, deg=4):
    """Smooth centre line y(x) of a stroke mesh: a polynomial through its points, refitted without the points that sit
    far off it (the lower line also carries the inside-wall strokes at both ends). A per-x mean jumped between those
    and tore the line into zigzags (first try, 11-27)."""
    x, y = v[:, 0], v[:, 1]
    keep = np.ones(len(x), bool)
    for _ in range(4):
        c = np.polyfit(x[keep], y[keep], deg)
        r = y - np.polyval(c, x)
        keep = np.abs(r) <= max(2.5 * r[keep].std(), 2.0)
    lo, hi = x.min(), x.max()
    return lambda q: np.polyval(c, np.clip(q, lo, hi))


def targets(m, A, B, rest):
    """{(mesh, form, opening): (uv now, uv wanted)} from a moc3 of the baked model (blend shapes at 0, MD at rest).
    The full opening is the drawing as placed (rest points), bent by psd2live's own MouthForm change at open 1 (its open-1
    key itself had pushed the drawing into a deep triangle)."""
    out = {}
    to_uv = lambda X: np.linalg.solve(A, (X - B).T).T
    forms = (-1.0, -0.5, 0.0, 0.5, 1.0)
    for f in forms:
        m.set(**{F: f})
        cl = m.verts("ArtMeshMouthClose").copy()
        seam, (xc0, xc1) = centre(cl), (cl[:, 0].min(), cl[:, 0].max())
        m.set(**{F: f, O: 1.0})
        bent = {t: m.verts(t.split(":", 1)[1]).copy() for t in (*LINES, INSIDE)}
        m.set(**{O: 1.0})
        full = {t: rest[t] + bent[t] - m.verts(t.split(":", 1)[1]) for t in bent}
        allx = np.concatenate([full[t][:, 0] for t in LINES])
        x10, x11 = allx.min(), allx.max()
        cx1, cxc, k0 = (x10 + x11) / 2, (xc0 + xc1) / 2, (xc1 - xc0) / (x11 - x10)
        for s in OPENINGS:
            m.set(**{F: f, O: s})
            for t, G in full.items():
                now = m.verts(t.split(":", 1)[1]).copy()
                x = cxc * (1 - s) + cx1 * s + (G[:, 0] - cx1) * (k0 * (1 - s) + s)
                if t in LINES:
                    c = centre(G)
                    n = G[:, 1] - c(G[:, 0])   # offset from the stroke's centre: keep the stroke, fold the rest in
                    y = (1 - s) * seam(x) + s * c(G[:, 0]) + s * n + (1 - s) * np.clip(n, -HALF, HALF)
                else:
                    y = (1 - s) * seam(x) + s * G[:, 1]
                out[(t, f, s)] = (to_uv(now), to_uv(np.c_[x, y]))
    return out


def apply(r, changes):
    for t, f, s, ops in changes:
        msf.g.deform([{"target": t, "key": {F: f, O: s, **PRESS}, "operations": ops}])
    return len(changes)


def main():
    baked = sys.argv[1]
    st = {}

    def measure(r):
        if msf.KEY_IN not in r.info[r.lip]["axes"][O]:
            msf.apply("keyform_apply", [{"op": "seed", "target": t, "key": k} for t in r.open for k in r.keys(msf.KEY_IN)])
        topo = lambda t: msf.g.c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": t, "limit": 4096}})["data"]["items"]
        st["topo"] = topo(r.closed)
        st["closed"] = r.closed
        PRESS.update({P: 0.0} if r.press else {})
        st["rest"] = {t: topo(t) for t in (*LINES, INSIDE)}

    msf.session(baked, baked, measure)
    m = vf.affine(baked)   # moc3 export, parameters at default
    it = np.array(st["topo"], float)
    X = m.verts(st["closed"].split(":", 1)[1])[it[:, 0].astype(int)]
    coef = np.linalg.lstsq(np.c_[it[:, 1:3], np.ones(len(it))], X, rcond=None)[0]
    A, B = coef[:2].T, coef[2]
    print("warp -> canvas", coef.round(2).tolist(), flush=True)
    rest = {}
    for t, items in st["rest"].items():
        it = np.array(items, float)
        uv = np.zeros((len(it), 2)); uv[it[:, 0].astype(int)] = it[:, 1:3]
        rest[t] = uv @ A.T + B
    changes = []
    for (t, f, s), (now, want) in targets(m, A, B, rest).items():
        lo, hi = now.min(0), now.max(0)
        size = np.maximum(hi - lo, 1e-6)   # rig_deform: normalized to the target's bounds at that key
        dn = (want - now) / size
        idx = np.nonzero(np.abs(want - now).max(1) * np.array(A).diagonal().max() > 0.05)[0]
        ops = vf.binary_ops(dn, idx)
        if ops:
            changes.append((t, f, s, ops))
            print(f"  {t.split(':')[1]:14s} form {f:+.1f} open {s:.2f}: moves up to {np.abs((want - now) @ A.T).max():5.1f} px, "
                  f"bounds {size[0] * A[0, 0]:.0f} x {size[1] * A[1, 1]:.1f} px", flush=True)
    for i in range(0, len(changes), PER_SESSION):
        msf.session(baked, baked, lambda r, part=changes[i:i + PER_SESSION]: apply(r, part))
        print(f"applied {min(i + PER_SESSION, len(changes))}/{len(changes)}", flush=True)

    def shut(r):   # as mouth_seam_fit ends: up to open 0.01 the closed line alone, the open set from there
        r.opacity(r.faded, r.keys(msf.KEY_IN), 0.0)
        r.opacity([r.closed], [{**k, O: msf.KEY_IN} for k in msf.closed_keys(r.info[r.closed])], 1.0)
    msf.session(baked, baked, shut)
    print("opacity: closed line alone up to open", msf.KEY_IN)


if __name__ == "__main__":
    main()
