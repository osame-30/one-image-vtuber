"""A mouth driven by the voice alone (S3, 2026-11-29; owner: "トラッキングなしで音声だけで違和感のない口").

VTube Studio gives VoiceVolume and the vowels VoiceA/I/U/E/O. The opening follows the volume (ParamMouthOpenY, the PixAI
mouth traced by mouth_trace); each of い/う/え/お gets its own warp between psd2live's "Mouth Deformer" and the mouth meshes
(lip lines, inside, closed line), with one normal parameter (ParamVowelI/U/E/O, 0 = no change, 1 = the vowel). Warps nest,
so vowels compose instead of adding: two narrowing vowels at once can not fold the mouth, which is what made psd2live's
gate refuse every additive vowel shape (11-27: I+U, A+O+U mixes collapsed triangles). あ is the plain opening.
Each warp is resampled to N x N; its space is the Mouth Deformer's (fit_local off), which maps to canvas affinely (measured
on the closed line from a moc3 export). Each vowel is fitted in closed loop at open REF: render the mouth, take its outline,
compare with the PixAI vowel's outline (as drawn, symmetric, sized below), solve the lattice moves (vowel_fit.Lattice).
Teeth/tongue/inside colour sit under their own turn warps (not movable into the chain); they are clipped by the inside.
usage (from the repo root, python): python harness/tools/voice_mouth.py <src.psd2live> <dst.psd2live>
"""
import json, sys, uuid
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import mouth_seam_fit as msf
import vowel_fit as vf
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

N = 32                        # lattice divisions over the Mouth Deformer (cell ~12 x 7 px)
vf.N = N
MESHES = ["mesh:ArtMeshMouth", "mesh:ArtMeshMouth2", "mesh:ArtMeshMouth4", "mesh:ArtMeshMouthClose"]
REF = 0.6                     # opening the vowels are fitted at (normal speech; VoiceVolume maps to it in p2l_vts_fix)
# vowel parameter: (PixAI drawing, width, height) in canvas px at REF. Drawn sizes x2; う enlarged 1.3x (25 px in the
# picture), え squashed (drawn taller than あ).
VOWELS = {"ParamVowelI": ("pixai_i_01.webp", 204, 54), "ParamVowelU": ("pixai_u_02.webp", 66, 62),
          "ParamVowelE": ("pixai_e_02.webp", 196, 70), "ParamVowelO": ("pixai_o_02.webp", 116, 118)}
NAMES = {"ParamVowelI": "Vowel I", "ParamVowelU": "Vowel U", "ParamVowelE": "Vowel E", "ParamVowelO": "Vowel O"}
TOL, PASSES, DAMP, FOLD = 2.0, 6, 0.85, 0.06   # nested warps only fold at 0; う squeezes cells to ~1/3 width (0.2 stalled う/お)
# Each vowel warp also keys on the opening (11-29: one shape fitted at .6 bent the shut line into a "W" for う/お and
# stretched お into a vase at full volume): shut 0 (the closed line stays straight, narrowed by CLOSED_X), then .3/.6/1
# with the vowel sized from the plain mouth's height there (square root, clipped: louder = a bit bigger, not 2x).
OPENS = (0.0, 0.3, 0.6, 1.0)
CLOSED_X = {"ParamVowelI": 1.05, "ParamVowelU": 0.45, "ParamVowelE": 1.0, "ParamVowelO": 0.62}


class Lattice(vf.Lattice):
    """vowel_fit.Lattice with an inverse that holds for strong stretches: its fixed-point iteration diverges once the
    lattice stretches more than 2x (お, 2.7x tall: the fit moved the wrong rows and drifted away, 11-29). Here: forward-map
    a fine uv grid, take the nearest sample, then a few Newton steps on the bilinear map."""

    def forward(self, uv, C):
        nodes = ((self.A @ self.grid.T).T + self.B + C).reshape(N + 1, N + 1, 2)
        f = np.clip(uv * N, 0, N - 1e-6)
        j, i = f[:, 0].astype(int), f[:, 1].astype(int)
        a, b = (f[:, 0] - j)[:, None], (f[:, 1] - i)[:, None]
        return ((1 - a) * (1 - b) * nodes[i, j] + a * (1 - b) * nodes[i, j + 1]
                + (1 - a) * b * nodes[i + 1, j] + a * b * nodes[i + 1, j + 1])

    def uv(self, P, C):
        from scipy.spatial import cKDTree
        g = np.linspace(0, 1, 8 * N + 1)
        U = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        uv = U[cKDTree(self.forward(U, C)).query(P)[1]].copy()
        h = 1e-4
        for _ in range(8):
            F = self.forward(uv, C) - P
            Jx = (self.forward(uv + [h, 0], C) - self.forward(uv - [h, 0], C)) / (2 * h)
            Jy = (self.forward(uv + [0, h], C) - self.forward(uv - [0, h], C)) / (2 * h)
            J = np.stack([Jx, Jy], -1)   # d position / d (u, v)
            uv = np.clip(uv - np.linalg.solve(J, F[..., None])[..., 0], 0, 1)
        return uv


def req():
    o = msf.g.c.call("workspace_overview", {"request": {}})["data"]
    return {"state": o["state"], "request_id": str(uuid.uuid4()), "project_id": o.get("project_id")}


def targets():
    _, cu, cl = vf.drawn(vf.ORIG)
    closed = float(np.median((cu + cl) / 2))
    out = {}
    for v, (f, w, h) in VOWELS.items():
        x, up, lo = vf.drawn(vf.REF / f)
        up, lo = (up + up[::-1]) / 2, (lo + lo[::-1]) / 2
        top, hh = up.min(), lo.max() - up.min()
        out[v] = {"up": (up - top) / hh, "lo": (lo - top) / hh, "w": w, "h": h, "above": float(np.clip((closed - top) / hh, 0, 0.5))}
    return out


def setup(r):
    """The warps (outermost first), their resolution and parameter; the closed line for the affine map."""
    st = {"warps": {}}
    for v in VOWELS:
        res = msf.g.job(msf.g.c.call("workspace_call", {"operation": "rig_create_warp", "request": {
            "name": NAMES[v], "targets": MESHES, "rows": N, "columns": N, "fit_local": False, **req()}})["data"])
        w = res["result"]["target"]
        msf.g.job(msf.g.c.call("workspace_call", {"operation": "warp_set_topology", "request": {"target": w, "rows": N, "columns": N, **req()}})["data"])
        msf.g.job(msf.g.c.call("author_axis", {"request": {"state": msf.g.state(), "summary": NAMES[v],
            "parameter": {"id": v, "name": NAMES[v], "kind": "normal", "min": 0, "max": 1, "default": 0},
            "shapes": [{"target": w, "value": 1.0, "operations": [{"type": "translate", "delta": [0.0, 0.0]}]}]}})["data"])
        st["warps"][v] = w
        print("warp", NAMES[v], w, flush=True)
    st["topo"] = msf.g.c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": r.closed, "limit": 4096}})["data"]["items"]
    st["closed"] = r.closed
    a = vf.alpha(r.L[msf.CLOSED], {"ParamMouthOpenY": 0.0})
    ys, xs = np.nonzero(a > 0.4)
    st["mouth"] = {"cx": float(vf.BOX[0] + (xs.min() + xs.max()) / 2), "cy": float(vf.BOX[1] + ys.mean())}
    return st


def add_open(r, st):
    """Key every vowel warp on the opening too (keys seeded from the current shapes)."""
    for v, w in st["warps"].items():
        msf.g.job(msf.g.c.call("author_axis", {"request": {"state": msf.g.state(), "summary": f"{NAMES[v]} by opening",
            "parameter": {"id": "ParamMouthOpenY"},
            "shapes": [{"target": w, "value": o, "key": {v: k}, "operations": [{"type": "translate", "delta": [0.0, 0.0]}]}
                       for o in OPENS[1:] for k in (0.0, 1.0)]}})["data"])
        print("opening keys on", NAMES[v], flush=True)


def outline_of(lids, vals):
    vf.LIDS[:] = lids
    x, up, lo = vf.render(vals)
    return x + vf.BOX[0], up + vf.BOX[1], lo + vf.BOX[1]


def fit(r, st, lat, tgt, C):
    lines = [r.L[n] for n in vf.LAYERS]
    base_h = {o: (lambda x, up, lo: (lo - up).max())(*outline_of(lines, {"ParamMouthOpenY": o})) for o in OPENS[1:]}
    cx0, cu0, cl0 = outline_of([r.L[msf.CLOSED]], {"ParamMouthOpenY": 0.0})
    worst, moved = 0.0, 0
    for v, t in tgt.items():
        for o in OPENS:
            k = f"{v}|{o}"
            if o == 0.0:   # the closed line, straight, narrower for う/お
                x, up, lo = outline_of([r.L[msf.CLOSED]], {"ParamMouthOpenY": 0.0, v: 1.0})
                cx = (cx0[0] + cx0[-1]) / 2
                T = np.r_[np.c_[cx + (cx0 - cx) * CLOSED_X[v], cu0], np.c_[cx + (cx0 - cx) * CLOSED_X[v], cl0]]
                label = f"shut x{CLOSED_X[v]}"
            else:
                rr = base_h[o] / base_h[REF]
                h = t["h"] * float(np.clip(rr ** 0.5, 0.5, 1.25))
                w = t["w"] * float(np.clip(rr ** 0.2, 0.85, 1.06))
                x, up, lo = outline_of(lines, {"ParamMouthOpenY": o, v: 1.0})
                top = st["mouth"]["cy"] - t["above"] * h
                xt = st["mouth"]["cx"] + (np.linspace(0, 1, vf.S) - 0.5) * w
                T = np.r_[np.c_[xt, top + t["up"] * h], np.c_[xt, top + t["lo"] * h]]
                label = f"{w:.0f} x {h:.0f}"
            P = np.r_[np.c_[x, up], np.c_[x, lo]]
            D = T - P
            err = float(np.abs(D).max())
            worst = max(worst, err)
            print(f"  {v} open {o}: {x[-1] - x[0]:5.1f} x {(lo - up).max():5.1f} px (target {label}), max err {err:5.1f} px", flush=True)
            if err < TOL:
                continue
            step = DAMP * lat.solve(P, D, C[k])
            while lat.folds(C[k] + step) < FOLD:
                step *= 0.5
            idx = np.nonzero(np.hypot(*step.T) > 0.05)[0]
            ops = vf.binary_ops(np.linalg.solve(lat.A, step.T).T, idx)
            if not ops:
                continue
            msf.g.deform([{"target": st["warps"][v], "key": {v: 1.0, "ParamMouthOpenY": o}, "operations": ops}])
            C[k] += step
            moved += 1
    return worst, moved


def main():
    src, dst = sys.argv[1:3]
    side = Path(dst + ".voice.json")
    tgt = targets()
    if Path(src).resolve() == Path(dst).resolve() and side.exists() and side.stat().st_mtime >= Path(dst).stat().st_mtime:
        st = json.loads(side.read_text())
        C = {k: np.array(c) for k, c in st["C"].items()}
    else:
        st = msf.session(src, dst, setup)
        m = vf.affine(dst)
        it = np.array(st.pop("topo"), float)
        X = m.verts(st["closed"].split(":", 1)[1])[it[:, 0].astype(int)]
        coef = np.linalg.lstsq(np.c_[it[:, 1:3], np.ones(len(it))], X, rcond=None)[0]
        st["A"], st["B"] = coef[:2].T.tolist(), coef[2].tolist()
        C = {v: np.zeros(((N + 1) ** 2, 2)) for v in VOWELS}
        print("warp -> canvas", coef.round(2).tolist(), "mouth", st["mouth"], flush=True)
    lat = Lattice(st["A"], st["B"])
    if not st.get("open_axis"):   # the shapes so far hold at every opening: each opening key starts from them
        msf.session(dst, dst, lambda r: add_open(r, st))
        C = {f"{v}|{o}": C[v].copy() for v in VOWELS for o in OPENS}
        st["open_axis"] = True
        side.write_text(json.dumps({**st, "C": {k: c.tolist() for k, c in C.items()}}))
    if "--reset" in sys.argv:   # start a vowel over from no change (お drifted while the old inverse misplaced its moves)
        v = sys.argv[sys.argv.index("--reset") + 1]
        msf.session(dst, dst, lambda r: msf.apply("keyform_apply", [{"op": "reset", "target": st["warps"][v], "key": {v: 1.0, "ParamMouthOpenY": o}, "to": "default"} for o in OPENS]))
        for o in OPENS:
            C[f"{v}|{o}"] = np.zeros(((N + 1) ** 2, 2))
        side.write_text(json.dumps({**st, "C": {k: c.tolist() for k, c in C.items()}}))
        print("reset", v, flush=True)
    if "--only" in sys.argv:
        keep = sys.argv[sys.argv.index("--only") + 1].split(",")
        tgt = {k: t for k, t in tgt.items() if k in keep}
    for p in range(PASSES):
        print(f"voice mouth pass {p}", flush=True)
        err, moved = msf.session(dst, dst, lambda r: fit(r, st, lat, tgt, C))
        side.write_text(json.dumps({**st, "C": {k: c.tolist() for k, c in C.items()}}))
        if err < TOL or not moved:
            print(f"vowels: max error {err:.1f} px")
            return


if __name__ == "__main__":
    main()
