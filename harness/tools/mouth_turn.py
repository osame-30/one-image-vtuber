"""A 3D look for the mouth on head turns (S3, 2026-11-29; owner: 横を向いた時の口の見え方が不自然で気持ち悪い).

psd2live's "Mouth Deformer" (parent of the vowel warps, so of every mouth mesh) keys ParamAngleX x ParamAngleY x
ParamBodyLean and moves the mouth like a decal: at X+-45 it shrinks evenly and stays symmetric. Here its head-angle keys
are refitted so the mouth lands where a mouth on a 3D head would (skill live2d-3d-reference). Each point sits on the
dental arch, in front of the pupil plane by
  z = Z_C - CORNER * u^2      (u = -1..1 from corner to corner of the closed line; mm scaled by the pupil spacing / 63)
and is turned by the rig's own yaw (pupil spacing) then pitch (pupil rise over EYE_DEPTH), hung from the rig's pupils:
the near half stays wide, the far half foreshortens, looking up/down bends the line.
The deformer is resampled to G x G. Everything is measured on a moc3 export with the Cubism Core (exact vertices, at
the default ParamAngleZ), solved on canvas with vowel_fit.Lattice and written with rig_deform, in closed loop: a move's px per
deformer unit at a key (the parent face warp stretches it) is regressed from the previous pass's response.
The vowel warps sit inside the deformer, so every vowel and opening turns as one finished shape.
usage (from the repo root, python; no MCP server needed): python harness/tools/mouth_turn.py <src> <dst> [--dry]
"""
import json, math, sys, uuid
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import mouth_seam_fit as msf
import vowel_fit as vf
from cubism_eval import Moc
from p2l_review import p2l
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/s3/mouth3d"
G = 8                         # deformer divisions (cell ~48 x 28 px; the 3D map is smooth)
vf.N = G
MD = vf.MD                    # "Mouth Deformer"
XS = (-45.0, -33.75, -22.5, -11.25, 0.0, 11.25, 22.5, 33.75, 45.0)   # the deformer's own keys
YS = (-30.0, -15.0, 0.0, 15.0, 30.0)
LEANS = (-10.0, 0.0, 10.0)
KEYS = [(x, y) for x in XS for y in YS if x or y]
EYE_DEPTH = 300.0             # px from the pitch axis to the pupils (glasses_fit)
Z_C_MM = 10.0                 # lip midline in front of the pupils (face centre line ~8 mm there, the lips a bit ahead)
CORNER_MM = 6.0               # mouth corners behind the midline (real 12-18 mm; anime heads are flatter, cf. the proxy's 2)
SHARE = 1.0                   # share of the 3D shape change kept (position is always the 3D one)
BASE = {}                     # defaults: ParamAngleZ 6 is the upright head (mouth level, deformer axis-aligned); 0 tilts it 6 deg
SAMPLES = ({"ParamMouthOpenY": 0.0}, {"ParamMouthOpenY": 1.0}, {"ParamMouthOpenY": 1.0, "ParamVowelO": 1.0},
           {"ParamMouthOpenY": 1.0, "ParamVowelI": 1.0})
MESHES = ("ArtMeshMouth", "ArtMeshMouth2", "ArtMeshMouth4", "ArtMeshMouthClose")
ITERS, TOL = 4, 1.0


def req():
    o = msf.g.c.call("workspace_overview", {"request": {}})["data"]
    return {"state": o["state"], "request_id": str(uuid.uuid4()), "project_id": o.get("project_id")}


def setup(r):
    res = msf.g.job(msf.g.c.call("workspace_call", {"operation": "warp_set_topology", "request": {
        "target": MD, "rows": G, "columns": G, **req()}})["data"])
    print("Mouth Deformer ->", G, "x", G, json.dumps(res.get("result"), ensure_ascii=False)[:300], flush=True)
    M = msf.g.mesh_ids()
    topo = msf.g.c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": r.closed, "limit": 4096}})["data"]["items"]
    return {"iris": [M[f"iris_{s}"].split(":", 1)[1] for s in "rl"], "closed": r.closed.split(":", 1)[1], "topo": topo}


def measure(path, st):
    """Vertices of the mouth meshes (every sample pose, concatenated) and the pupils, at rest and at every key."""
    ex = OUT / "export"
    ex.mkdir(parents=True, exist_ok=True)
    p2l(["export", str(Path(path).resolve()), "--target", "vtube-studio", "--name", "mouth3d", "--output", str(ex)], ex / "export.log")
    m = Moc(ex / "mouth3d.moc3")
    X, eyes = {}, {}
    for k in [(0.0, 0.0)] + KEYS:
        pts = []
        for s in SAMPLES:
            m.set(**BASE, ParamAngleX=k[0], ParamAngleY=k[1], **s)
            pts += [m.verts(d) for d in MESHES]
        X[k] = np.concatenate(pts)
        m.set(**BASE, ParamAngleX=k[0], ParamAngleY=k[1])
        eyes[k] = [m.verts(d).mean(0) for d in st["iris"]]
    m.set(**BASE)
    closed = m.verts(st["closed"])
    return X, eyes, closed


def angles(eyes):
    sp = lambda k: eyes[k][1][0] - eyes[k][0][0]
    mid = lambda k: (eyes[k][0] + eyes[k][1]) / 2
    yaw = {x: math.copysign(math.acos(min(1.0, sp((x, 0.0)) / sp((0.0, 0.0)))), x) if x else 0.0 for x in XS}
    pitch = {y: math.asin(max(-1.0, min(1.0, -(mid((0.0, y))[1] - mid((0.0, 0.0))[1]) / EYE_DEPTH))) if y else 0.0 for y in YS}
    return yaw, pitch, mid, sp((0.0, 0.0)) / 63.0


def targets(X0, closed0, eyes, k, corner=None, share=None):
    """Where each rest point goes on the 3D head at key k, hung from the rig's pupils there. corner: CORNER_MM (the
    far/near asymmetry and the nod bend); share: how much of the 3D shape change is kept around the mouth's own 3D
    centre (1 = all, 0 = the rest shape just moved there)."""
    corner, share = CORNER_MM if corner is None else corner, SHARE if share is None else share
    yaw, pitch, mid, px_mm = angles(eyes)
    xc, hw = (closed0[:, 0].min() + closed0[:, 0].max()) / 2, (closed0[:, 0].max() - closed0[:, 0].min()) / 2
    c0 = np.array([xc, closed0[:, 1].mean()])
    P = np.vstack([X0, c0])
    u = np.clip((P[:, 0] - xc) / hw, -1.3, 1.3)
    z = (Z_C_MM - corner * u ** 2) * px_mm
    rx, ry = (P - mid((0.0, 0.0))).T
    t, p = yaw[k[0]], pitch[k[1]]
    x1, z1 = rx * math.cos(t) + z * math.sin(t), -rx * math.sin(t) + z * math.cos(t)   # yaw: X+ turns to screen right
    y2 = ry * math.cos(p) - z1 * math.sin(p)                                            # pitch: Y+ looks up
    T = mid(k) + np.c_[x1, y2]
    T, ck = T[:-1], T[-1]
    return ck + share * (T - ck) + (1 - share) * (X0 - c0)


def main():
    src, dst = sys.argv[1:3]
    OUT.mkdir(parents=True, exist_ok=True)
    side = OUT / "state.json"
    st = msf.session(src, dst, setup)
    X, eyes, closed0 = measure(dst, st)
    it = np.array(st["topo"], float)
    coef = np.linalg.lstsq(np.c_[it[:, 1:3], np.ones(len(it))], closed0[it[:, 0].astype(int)], rcond=None)[0]
    A, B = coef[:2].T, coef[2]
    res = np.abs(np.c_[it[:, 1:3], np.ones(len(it))] @ coef - closed0[it[:, 0].astype(int)]).max()
    print("deformer -> canvas at rest", A.round(1).tolist(), B.round(1).tolist(), f"(affine residual {res:.2f} px)", flush=True)
    yaw, pitch, _, px_mm = angles(eyes)
    print("yaw deg", {k: round(math.degrees(v), 1) for k, v in yaw.items()}, "pitch deg", {k: round(math.degrees(v), 1) for k, v in pitch.items()},
          f"{px_mm:.2f} px/mm", flush=True)
    lat = vf.Lattice(A, B)
    X0 = X[(0.0, 0.0)]
    uv = np.clip(np.linalg.solve(A, (X0 - B).T).T, 0, 1)
    W = lat.weights(uv)
    J = {k: A.copy() for k in KEYS}
    log = []
    for p in range(ITERS + 1):
        D = {k: targets(X0, closed0, eyes, k) - X[k] for k in KEYS}
        e = np.array([np.hypot(*D[k].T).max() for k in KEYS])
        worst = KEYS[int(e.argmax())]
        print(f"pass {p}: error mean {np.mean([np.hypot(*D[k].T).mean() for k in KEYS]):.1f} px, max {e.max():.1f} px at {worst}", flush=True)
        log.append({"pass": p, "max": float(e.max()), "per_key": {f"{k[0]},{k[1]}": float(v) for k, v in zip(KEYS, e)}})
        side.write_text(json.dumps({"log": log, "A": A.tolist(), "B": B.tolist()}, indent=1))
        if p == ITERS or e.max() < TOL or "--dry" in sys.argv:
            return
        asked, changes = {}, []
        for k in KEYS:
            dP = lat.solve(X0, D[k], np.zeros(((G + 1) ** 2, 2)))   # canvas px of each deformer point at this key
            asked[k] = W @ dP
            dn = np.linalg.solve(J[k], dP.T).T
            idx = np.nonzero(np.hypot(*dn.T) > 1e-6)[0]
            ops = vf.binary_ops(dn, idx, bits=7)
            changes += [{"target": MD, "key": {"ParamAngleX": k[0], "ParamAngleY": k[1], "ParamBodyLean": l}, "operations": ops}
                        for l in LEANS if ops]
        msf.session(dst, dst, lambda r: msf.g.deform(changes))
        Xn, eyes_n, _ = measure(dst, st)
        for k in KEYS:   # px per unit there: actual move = S @ asked; next pass divides by S @ J
            a, got = asked[k], Xn[k] - X[k]
            if np.abs(a).max() < 1.0:
                continue
            S = np.linalg.lstsq(a, got, rcond=None)[0].T
            U_, s_, Vt = np.linalg.svd(S)
            J[k] = (U_ @ np.diag(np.clip(s_, 0.3, 3.0)) @ Vt) @ J[k]
        X, eyes = Xn, eyes_n


if __name__ == "__main__":
    main()
