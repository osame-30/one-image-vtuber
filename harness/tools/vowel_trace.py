"""Vowel mouths traced onto the PixAI vowel drawings, vertex by vertex (S3, 2026-11-27).

The mouth parts are the PixAI open mouth (あ) copied as drawn; its opening is traced by mouth_trace. psd2live's vowel
shapes (ParamA..O, blend shapes on the lip lines and the inside) were made for the old parts and tear the new lines. Each
vowel's blend shape has keys at open 0 and 1 (an edit at .25 moved .1/.25/.5/1 by 28/23/16/9 px: linear between them), so
the vowel is set from two targets: the PixAI drawing at TALK (as drawn, symmetric, SCALE'd about its top centre) and a
taller copy at open 1. Every vertex of a lip line keeps its offset from its line (the drawn stroke and hooks); the inside
maps by its place between the lines. Teeth, tongue and the inside colour are clipped by the inside and stay.
usage (from the repo root, python): python harness/tools/vowel_trace.py <baked.psd2live> ParamU [ParamI ...]
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import mouth_seam_fit as msf
import mouth_trace as mt
import vowel_fit as vf
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

F, O, P = msf.F, msf.O, msf.P
PRESS = {}   # {P: 0.0} while the mesh has a PressLipOpen axis (mouth.capture on); set in measure
UP, LO, IN = "mesh:ArtMeshMouth", "mesh:ArtMeshMouth2", "mesh:ArtMeshMouth4"
TALK = 0.3                       # iPhone talking median -> open .36
REF = vf.REF
# vowel: (drawing, scale at TALK, (x, y) growth at open 1)
VOWELS = {"ParamA": (str(vf.ROOT / "pixai_mouth_01.webp"), 1.0, (1.05, 1.35)),
          "ParamI": ("pixai_i_01.webp", 1.0, (1.05, 1.5)), "ParamU": ("pixai_u_02.webp", 1.3, (1.1, 1.35)),
          "ParamE": ("pixai_e_02.webp", 0.95, (1.05, 1.4)), "ParamO": ("pixai_o_02.webp", 1.0, (1.08, 1.3))}
HALF_LINE = 3.0                  # px from a drawing's outer edge to its line's centre


def outline(v):
    """The PixAI vowel's outer edge on the canvas (x2 of the picture), symmetric about its middle: x, top, bottom."""
    f, k, _ = VOWELS[v]
    x, up, lo = vf.drawn(REF / f)
    up, lo = (up + up[::-1]) / 2, (lo + lo[::-1]) / 2
    x, up, lo = 2 * x, 2 * up, 2 * lo
    cx, top = (x[0] + x[-1]) / 2, up.min()
    return cx + (x - cx) * k, top + (up - top) * k, top + (lo - top) * k


def shape(rest, v, grow=(1.0, 1.0), centre_x=None):
    """Targets for the three meshes: the drawn あ (rest) mapped onto vowel v's outline."""
    x, up, lo = outline(v)
    cx, top = (x[0] + x[-1]) / 2, up.min()
    x = (centre_x if centre_x is not None else cx) + (x - cx) * grow[0]
    up, lo = top + (up - top) * grow[1], top + (lo - top) * grow[1]
    t = np.linspace(0, 1, len(x))
    cu_v = lambda q: np.interp(q, t, up) + HALF_LINE
    cl_v = lambda q: np.interp(q, t, lo) - HALF_LINE
    cu_a, cl_a = mt.centre(rest[UP]), mt.centre(rest[LO])
    xs = np.concatenate([rest[UP][:, 0], rest[LO][:, 0]])
    x0, x1 = xs.min(), xs.max()
    h_a = (cl_a(np.linspace(x0, x1, 50)) - cu_a(np.linspace(x0, x1, 50))).max()
    ky = float(np.clip((lo - up).max() / max(h_a, 1), 0.6, 1.0))
    kx = float(min(1.0, (x[-1] - x[0]) / (x1 - x0)))
    out = {}
    for m, G in rest.items():
        tt = np.clip((G[:, 0] - x0) / (x1 - x0), 0, 1)
        X = x[0] + tt * (x[-1] - x[0])
        if m in (UP, LO):
            c_a = cu_a if m == UP else cl_a
            c_v = cu_v if m == UP else cl_v
            n = G[:, 1] - c_a(G[:, 0])   # the stroke keeps its thickness; hooks and inside-wall strokes shrink with the width
            n = np.clip(n, -HALF_LINE, HALF_LINE) + (n - np.clip(n, -HALF_LINE, HALF_LINE)) * min(ky, kx)
            Y = c_v(tt) + n
        else:
            a, b = cu_a(G[:, 0]), cl_a(G[:, 0])
            s = np.clip((G[:, 1] - a) / np.maximum(b - a, 1.0), -0.3, 1.3)
            Y = cu_v(tt) + s * (cl_v(tt) - cu_v(tt))
        out[m] = np.c_[X, Y]
    return out


def main():
    baked, vowels = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]
    st = {}

    def measure(r):
        topo = lambda t: msf.g.c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": t, "limit": 4096}})["data"]["items"]
        st["topo"], st["closed"] = topo(r.closed), r.closed
        st["rest"] = {t: topo(t) for t in (UP, LO, IN)}
        st["forms"] = r.forms
        PRESS.update({P: 0.0} if r.press else {})

    msf.session(baked, baked, measure)
    m = vf.affine(baked)
    it = np.array(st["topo"], float)
    X = m.verts(st["closed"].split(":", 1)[1])[it[:, 0].astype(int)]
    coef = np.linalg.lstsq(np.c_[it[:, 1:3], np.ones(len(it))], X, rcond=None)[0]
    A, B = coef[:2].T, coef[2]
    to_uv = lambda P_: np.linalg.solve(A, (P_ - B).T).T
    rest = {}
    for t, items in st["rest"].items():
        it = np.array(items, float)
        uv = np.zeros((len(it), 2)); uv[it[:, 0].astype(int)] = it[:, 1:3]
        rest[t] = uv @ A.T + B
    mx = np.concatenate([rest[UP][:, 0], rest[LO][:, 0]])
    centre_x = (mx.min() + mx.max()) / 2
    verts = lambda **p: (m.set(**p), {t: m.verts(t.split(":", 1)[1]).copy() for t in rest})[1]
    changes, zero = [], []
    for v in vowels:
        T03 = shape(rest, v, centre_x=centre_x)
        T1 = shape(rest, v, VOWELS[v][2], centre_x=centre_x)
        for f in st["forms"]:
            b0, b03, b1 = verts(**{F: f, O: 0.0}), verts(**{F: f, O: TALK}), verts(**{F: f, O: 1.0})
            c0, c1 = verts(**{F: f, O: 0.0, v: 1.0}), verts(**{F: f, O: 1.0, v: 1.0})
            bend03 = {t: b03[t] - verts(**{O: TALK})[t] for t in rest}   # psd2live's MouthForm bend, kept
            bend1 = {t: b1[t] - verts(**{O: 1.0})[t] for t in rest}
            for t in rest:
                d1 = T1[t] + bend1[t] - b1[t]
                d0 = (T03[t] + bend03[t] - b03[t] - TALK * d1) / (1 - TALK)
                # two steps: every vowel first to no change (old psd2live shapes mixed with a traced one collapsed a
                # triangle: I 1 + U 1 at open .55), then each to its drawing
                for key_o, want, cur in ((0.0, b0[t], c0[t]), (1.0, b1[t], c1[t]),
                                         (0.0, b0[t] + d0, b0[t]), (1.0, b1[t] + d1, b1[t])):
                    now = to_uv(cur)
                    size = np.maximum(now.max(0) - now.min(0), 1e-6)
                    dn = (to_uv(want) - now) / size
                    idx = np.nonzero(np.abs(want - cur).max(1) > 0.05)[0]
                    ops = vf.binary_ops(dn, idx)
                    if ops:
                        (zero if want is b0[t] or want is b1[t] else changes).append(
                            {"target": t, "key": {v: 1.0, F: f, O: key_o, **PRESS}, "operations": ops})
                        if f == 0.0:
                            print(f"  {v} {t.split(':')[1]:14s} open {key_o}: moves up to {np.abs(want - cur).max():5.1f} px", flush=True)
    changes = zero + changes
    if "--dry" in sys.argv:   # try the first change only and print why the gate refuses it
        def probe(r):
            import uuid, collections
            for n, ch in enumerate(changes):
                o = msf.g.c.call("workspace_overview", {"request": {}})["data"]
                res = msf.g.c.rpc("tools/call", {"name": "workspace_call", "arguments": {"operation": "rig_deform", "request": {
                    "state": o["state"], "request_id": str(uuid.uuid4()), "project_id": o.get("project_id"), "changes": [ch]}}})
                err = json.loads(res["content"][0]["text"]).get("error", {}).get("diagnostics", {})
                v = err.get("violations", [])
                print(n, ch["target"], ch["key"], "violations", len(v), flush=True)
                if v:
                    break
                d = json.loads(res["content"][0]["text"]).get("data") or {}
                if d.get("terminal") is False: msf.g.job(d)
            print("violations", len(v), collections.Counter((x["reason"], x["target"]) for x in v))
            for x in v[:8]:
                print(" ", x["reason"], {k: c for k, c in x["coordinate"].items() if c}, "tris", x.get("triangleIds", [])[:6])
            raise SystemExit(0)
        msf.session(baked, baked + ".probe.psd2live", probe)
        return
    def run(part):
        import uuid
        for ch in part:
            o = msf.g.c.call("workspace_overview", {"request": {}})["data"]
            res = msf.g.c.rpc("tools/call", {"name": "workspace_call", "arguments": {"operation": "rig_deform", "request": {
                "state": o["state"], "request_id": str(uuid.uuid4()), "project_id": o.get("project_id"), "changes": [ch]}}})
            body = json.loads(res["content"][0]["text"])
            v = body.get("error", {}).get("diagnostics", {}).get("violations", [])
            if v or body.get("ok") is False:
                print("refused", ch["target"], ch["key"], [(x["reason"], {k: c for k, c in x["coordinate"].items() if c}) for x in v[:4]]
                      or str(body)[:400], flush=True)
                raise RuntimeError("gate")   # this session is not saved; earlier sessions are
            d = body.get("data") or body
            if d.get("terminal") is False:
                msf.g.job(d)
    for i in range(0, len(changes), mt.PER_SESSION):
        msf.session(baked, baked, lambda r, part=changes[i:i + mt.PER_SESSION]: run(part))
        print(f"applied {min(i + mt.PER_SESSION, len(changes))}/{len(changes)}", flush=True)


if __name__ == "__main__":
    main()
