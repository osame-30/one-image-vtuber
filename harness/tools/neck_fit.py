"""Let the upper neck follow the chin on head turns / nods (S3, owner 2026-11-20: the neck stood like a post while the head
turned, so the neck read as flat).

psd2live keys the neck only for its own ParamAngleZ bend; on ParamAngleX/Y the neck and its outline stay put while the jaw
swings over them. Here the neck meshes ("neck", "neck line": same parent, the body warp, so one displacement field keeps the
outline on the skin) get keys on the same 5x5 X x Y grid as glasses_fit, and each key shears them: vertices at or above the
rest chin row move by FOLLOW x the chin's own move at that key, vertices at or below the choker top stay, linear between.
Sideways only the skin INSIDE the outline moves (weight sin(pi * position across the row)): a turning cylinder keeps its
silhouette, only its surface (shading, throat line) slides. Moving the edges too (first version) slanted the near-side
contour into an odd line under the ear (owner 11-22). Up/down both meshes stretch together.
Vertex positions come from mesh_get_topology (parent-normalized), mapped to canvas with the neck's rest bbox.

usage (from the repo root, project loaded on 23999): python harness/tools/neck_fit.py [--save <psd2live>]
"""
import io, base64, math, sys, uuid
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import glasses_fit as g
from p2l_neckfix import HEAD_Z_REST

FOLLOW = (0.45, 0.30)   # share of the chin's x / y move the upper neck takes
NECK_TOP_ROW, NECK_FIXED_ROW = 1050.0, 1239.0   # rest chin row (full follow) and choker top (no follow), canvas px
MESHES = ("neck", "neck line")
BANDS = 8
NECK_BOX = (600, 600, 1000, 1000)   # the neck reaches y~1381: glasses_fit's default box stops at 1300 and clipped it


def z_default(v):
    ov = g.c.call("workspace_overview", {"request": {}})["data"]
    g.c.call("workspace_call", {"operation": "parameter_update", "request": {"state": ov["state"], "request_id": str(uuid.uuid4()),
             "project_id": ov.get("project_id"), "parameter_id": "ParamAngleZ", "default": v}})


def unbent(fn, *a):
    """psd2live bends the neck for ParamAngleZ at run time, and an edit at a key stores the shape evaluated at the
    defaults: with the upright-head default (Z 6) every edit baked one more bend into the neck, so the top sagged out a
    little more with each edit (found 11-22; at the turn keys it read as a slanted panel). Edits run at Z 0."""
    z_default(0.0)
    try:
        return fn(*a)
    finally:
        z_default(HEAD_Z_REST)


def chin(L, vals):
    """Lowest point of the face layer (the chin tip) at a pose."""
    box = (700, 800, 800, 500)
    req = {"viewport": {"mode": "canvas_rect", "left": box[0], "top": box[1], "width": box[2], "height": box[3]},
           "columns": 1, "target_long_edge": box[2], "include_layer_ids": [L["face"]]}
    res = g.c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [vals]}}})
    im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image").convert("RGBA")
    head = im.height - round(im.width * box[3] / box[2])
    a = np.asarray(im.crop((0, head, im.width, im.height)))[..., 3] > 128
    ys, xs = np.nonzero(a); y = ys.max(); xr = xs[ys >= y - 2]
    return box[0] + xr.mean(), box[1] + y


def vertices(target):
    d = g.c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": target, "limit": 4096}})["data"]
    return d["items"], d["bounds"]


def main():
    L, M = g.layer_ids(), g.mesh_ids()
    grid = [(x, y) for x in (0.0,) + g.XS for y in (0.0,) + g.YS if x or y]
    c0 = chin(L, {})
    move = {k: tuple(FOLLOW[i] * (chin(L, g.pose(*k))[i] - c0[i]) for i in (0, 1)) for k in grid}
    # parent-normalized -> canvas, from the neck's rest bbox and its topology bounds (both meshes share the parent)
    r = g.bbox(L["neck"], {}, BOX=NECK_BOX); _, (u0, v0, u1, v1) = vertices(M["neck"])
    W, H = r["w"] / (u1 - u0), r["h"] / (v1 - v0)
    Y0 = r["y0"] - v0 * H
    unbent(g.create_keys, [M[n] for n in MESHES])
    sk, _ = vertices(M["neck"])
    X0s = r["x0"] - u0 * W
    skx = np.array([X0s + u * W for _, u, _ in sk]); sky = np.array([Y0 + v * H for _, _, v in sk])
    changes = []
    for n in MESHES:
        verts, _ = vertices(M[n])
        X0 = r["x0"] - u0 * W
        cx = np.array([X0 + u * W for _, u, _ in verts]); cy = np.array([Y0 + v * H for _, _, v in verts])
        wv = np.clip((NECK_FIXED_ROW - cy) / (NECK_FIXED_ROW - NECK_TOP_ROW), 0.0, 1.0)   # height: chin row 1 .. choker 0
        # across: 0 on this row's outline, 1 mid-neck (rows from the skin mesh, so the outline mesh gets 0 sideways)
        wx = np.zeros(len(verts))
        if n == "neck":
            for i in range(len(verts)):
                row = np.abs(sky - cy[i]) < 15
                xl, xr = skx[row].min(), skx[row].max()
                wx[i] = math.sin(math.pi * min(1.0, max(0.0, (cx[i] - xl) / max(1.0, xr - xl))))
        extra = g.other_keys(M[n])
        bx = np.minimum(BANDS, np.round(wv * wx * BANDS)).astype(int)   # quantized weights per vertex
        by = np.minimum(BANDS, np.round(wv * BANDS)).astype(int)
        for k in grid:
            dx, dy = move[k]
            ops = []
            for bxi in range(BANDS + 1):
                for byi in range(BANDS + 1):
                    idx = np.nonzero((bx == bxi) & (by == byi))[0]
                    if len(idx) and (bxi or byi):
                        ops.append({"type": "translate", "delta": [dx * bxi / BANDS / W, dy * byi / BANDS / H],
                                    "selection": {"indices": [int(verts[i][0]) for i in idx]}})
            for i in range(0, len(ops), 16):   # rig_deform caps operations per change; the same key may repeat
                changes += [{"target": M[n], "key": {**g.pose(*k), **e}, "operations": ops[i:i + 16]} for e in extra]
    unbent(g.deform, changes)
    print("neck follow:", {f"X{k[0]:+}Y{k[1]:+}": (round(v[0]), round(v[1])) for k, v in move.items() if k[1] == 0 or k[0] == 0})
    trim(L, M, W)
    neck_roll(L, M)
    choker_hug(L, M)   # after the roll: the band follows the bent neck


PIVOT = (1073.0, 1059.0)   # canvas point the head turns about for ParamAngleZ
ROLL = 30.0


def neck_roll(L, M):
    """The neck's share of the head tilt as ordinary ParamAngleZ keys (p2l_build switches face.neck off; see there why).
    psd2live's own NeckAlgorithm formula with the sign corrected (3.8.0 turns it the wrong way): every point turns
    about the head's pivot by the tilt, weighted smoothstep((bottom - y) / height) over the two neck meshes together,
    all of it at the top, none at the base. Keys at Z -30 / +30 at every X x Y key, the same displacement on each."""
    r = g.bbox(L["neck"], {}, BOX=NECK_BOX); _, (u0, v0, u1, v1) = vertices(M["neck"])
    W, H = r["w"] / (u1 - u0), r["h"] / (v1 - v0)
    X0, Y0 = r["x0"] - u0 * W, r["y0"] - v0 * H
    verts = {m: vertices(M[m])[0] for m in MESHES}
    ys = [Y0 + v * H for m in MESHES for _, _, v in verts[m]]
    top, bot = min(ys), max(ys)
    xy = [(x, y) for x in (0.0,) + g.XS for y in (0.0,) + g.YS]
    noop = [{"type": "translate", "delta": [0.0, 0.0]}]
    if "ParamAngleZ" not in g.c.call("workspace_inspect", {"request": {"scope": "objects", "target": M["neck"]}})["data"]["axes"]:
        shapes = [{"target": M[m], "value": z, "operations": noop, "key": g.pose(x, y)} for m in MESHES for z in (-ROLL, ROLL) for x, y in xy]
        for i in range(0, len(shapes), 50):   # author_axis caps the shapes per request
            unbent(lambda s=shapes[i:i + 50]: g.job(g.c.call("author_axis", {"request": {
                "state": g.state(), "summary": "neck roll keys", "parameter": {"id": "ParamAngleZ"}, "shapes": s}})["data"]))
    changes = []
    for m in MESHES:
        vs = verts[m]
        cx = np.array([X0 + u * W for _, u, _ in vs]); cy = np.array([Y0 + v * H for _, _, v in vs])
        w = np.clip((bot - cy) / max(1.0, bot - top), 0, 1); w = w * w * (3 - 2 * w)
        dx, dy = cx - PIVOT[0], cy - PIVOT[1]
        extra = [e for e in g.other_keys(M[m]) if "ParamAngleZ" in e]
        for z in (-ROLL, ROLL):
            a = math.radians(z)
            mx = np.round((dx * math.cos(a) - dy * math.sin(a) - dx) * w).astype(int)
            my = np.round((dx * math.sin(a) + dy * math.cos(a) - dy) * w).astype(int)
            groups = {}
            for i, k in enumerate(zip(mx, my)):
                if k != (0, 0):
                    groups.setdefault(k, []).append(int(vs[i][0]))
            ops = [{"type": "translate", "delta": [kx / W, ky / H], "selection": {"indices": idx}} for (kx, ky), idx in groups.items()]
            keys = [{**g.pose(x, y), **e} for x, y in xy for e in extra if e["ParamAngleZ"] == z]
            for j in range(0, len(ops), 16):
                changes += [{"target": M[m], "key": k, "operations": ops[j:j + 16]} for k in keys]
    unbent(g.deform, changes)
    print(f"neck roll: +-{ROLL:g} keys on {len(MESHES)} meshes, rows {top:.0f}-{bot:.0f}")


BODY_X = (-10.0, 10.0)   # VTube Studio drives ParamBodyAngleX with a third of the face turn
CHOKER_BOX = (780, 1180, 640, 280)




def band_ends(L, vals):
    """(neck left, neck right, choker left, choker right) in the choker's middle row at a pose; the neck there is the upper
    neck and the neck base below the cut together."""
    ch, b = alpha_rows(L, ["neckwear choker"], vals, box=CHOKER_BOX)
    ys = np.nonzero(ch.any(1))[0]; r = (ys.min() + ys.max()) // 2
    nk, _ = alpha_rows(L, ["neck", "neckwear neck base"], vals, box=CHOKER_BOX)
    n, c = np.nonzero(nk[r])[0], np.nonzero(ch[r])[0]
    return b[0] + n.min(), b[0] + n.max(), b[0] + c.min(), b[0] + c.max()


def choker_hug(L, M):
    """Zoomed in, the choker stood off the neck (owner, S3 iPhone test 11-22: "チョーカーも首から浮いちゃってます"). It keys
    only the head tilt, and the body turn and the tilt carry it sideways further than the neck under it: at rest its left
    end passes the neck's side by ~34 px in its middle row, more at body X -10 and at Z+30. A band round a neck keeps its
    ends on the neck's sides, so at every head-tilt x body-turn key it is moved and stretched until its ends pass the sides
    by as much as in the drawing. Body-turn keys are added for this (the tilt keys come from p2l_neckfix).
    The overhang is the drawing's own (measured at Z 0, body X 0, before any change): it was a fixed 8/4 px, which
    squeezed the band 20/7 px at rest too - its cut ends and the gray collar back showed beside the neck, and the neck
    line seemed to break where the band no longer covered it (owner 11-24: "チョーカーが浮いてる", "首の線が筋が通ってない").
    As drawn, the ends tuck into the collar's shadow ~34 px past the neck's side."""
    ch = M["neckwear choker"]
    axes = g.c.call("workspace_inspect", {"request": {"scope": "objects", "target": ch}})["data"]["axes"]
    zs = axes["ParamAngleZ"]
    if "ParamBodyAngleX" not in axes:
        noop = [{"type": "translate", "delta": [0.0, 0.0]}]
        g.job(g.c.call("author_axis", {"request": {"state": g.state(), "summary": "choker body turn keys", "parameter": {"id": "ParamBodyAngleX"},
                                                  "shapes": [{"target": ch, "value": bx, "operations": noop, "key": {"ParamAngleZ": z}} for z in zs for bx in BODY_X]}})["data"])
    nl, nr, cl, cr = band_ends(L, {"ParamAngleZ": 0.0, "ParamBodyAngleX": 0.0})
    over = (nl - cl, cr - nr)   # the drawing's overhang, kept at every key (the rest key then needs no change)
    rest = g.bbox(L["neckwear choker"], {}, BOX=CHOKER_BOX)
    ux = g.px_per_unit(ch, rest)[0]
    keys = [{"ParamAngleZ": z, "ParamBodyAngleX": bx} for z in zs for bx in (0.0,) + BODY_X]
    gain = {}
    for it in range(4):
        changes, worst = [], 0.0
        for k in keys:
            nl, nr, cl, cr = band_ends(L, k)
            tl, tr = nl - over[0], nr + over[1]
            worst = max(worst, abs(cl - tl), abs(cr - tr))
            if max(abs(cl - tl), abs(cr - tr)) <= 1.5:
                continue
            sx = (tr - tl) / max(1.0, cr - cl)
            dx = (tl + tr) / 2 - (cl + cr) / 2
            gk = gain.setdefault(tuple(k.values()), [1.0, None])
            if gk[1] is not None and abs(gk[1][0]) > 3:
                gk[0] = min(5.0, max(0.2, gk[0] * ((cl + cr) / 2 - gk[1][1]) / gk[1][0]))
            gk[1] = (dx, (cl + cr) / 2)
            changes.append({"target": ch, "key": k, "operations": [{"type": "scale", "factors": [sx, 1.0], "pivot": [0.5, 0.5]},
                                                                   {"type": "translate", "delta": [dx / (ux * gk[0]), 0.0]}]})
        print(f"choker hug pass {it}: worst end off by {worst:.1f} px (drawn overhang L {over[0]:.0f} R {over[1]:.0f})")
        if not changes:
            break
        unbent(g.deform, changes)


def alpha_rows(L, names, vals, box=(700, 700, 900, 700)):
    req = {"viewport": {"mode": "canvas_rect", "left": box[0], "top": box[1], "width": box[2], "height": box[3]}, "columns": 1,
           "target_long_edge": box[2], "include_layer_ids": [L[n] for n in names]}
    res = g.c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [vals]}}})
    im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image").convert("RGBA")
    head = im.height - round(im.width * box[3] / box[2])
    return np.asarray(im.crop((0, head, im.width, im.height)))[..., 3] > 100, box


Y_COL, LEAN, PROBE = 1170.0, 0.12, 30.0   # canvas row where the column's straight side ends, its outward lean above, probe px
TRIM_BOX = (800, 800, 700, 650)


def right_edge(L):
    a, box = alpha_rows(L, ["neck"], {}, box=TRIM_BOX)
    return {box[1] + y: box[0] + np.nonzero(a[y])[0].max() for y in range(a.shape[0]) if a[y].any()}


def trim(L, M, W):
    """Above the jaw the neck's screen-right side flared out along the inside of the jaw line (x 1262 -> 1380), hidden at
    rest; on a turn to screen-left the jaw swung off it and it stood out over the background as a pale slanted panel (owner
    11-22). A neck is a column: its side goes on up behind the jaw, so that side is pulled in to the column's line
    (x at Y_COL, leaning out by LEAN above it), the same at every key, the skin between squeezed proportionally.
    The parent warp bends the mesh, so where each right-edge vertex lands is found by probing it (nudge it out at the rest
    key, see which rendered row bulges, undo). The tuck per key tried before (moving the panel behind the ear at each
    turn) kinked the contour; reshaping the hidden part once does not."""
    verts = {n: vertices(M[n])[0] for n in MESHES}
    idx = np.array([i for i, _, _ in verts["neck"]]); u = np.array([x for _, x, _ in verts["neck"]]); v = np.array([y for _, _, y in verts["neck"]])
    near = np.abs(v[:, None] - v[None, :]) < 0.008
    rmax = np.where(near, u[None, :], -1).max(1); rmin = np.where(near, u[None, :], 9).min(1)
    chain = sorted(np.nonzero(u >= rmax - 0.004)[0], key=lambda i: v[i]); left = sorted(np.nonzero(u <= rmin + 0.004)[0], key=lambda i: v[i])
    rest = {**g.pose(0.0, 0.0)}
    keys = [{**g.pose(x, y), **e} for x in (0.0,) + g.XS for y in (0.0,) + g.YS for e in g.other_keys(M["neck"])]
    def nudge(ids, du, key_list):
        unbent(g.deform, [{"target": M["neck"], "key": k, "operations": [{"type": "translate", "delta": [du, 0.0], "selection": {"indices": ids}}]} for k in key_list])
    base = right_edge(L)
    hit = {}   # chain vertex -> (rendered row, rendered px per px of u*W)
    for i in chain:
        nudge([int(idx[i])], PROBE / W, [rest])
        moved = right_edge(L)
        nudge([int(idx[i])], -PROBE / W, [rest])
        d = {y: moved.get(y, 0) - x for y, x in base.items()}
        y = max(d, key=d.get)
        if d[y] > 3 and y < Y_COL:   # below Y_COL the column stays as drawn
            hit[i] = (y, d[y] / PROBE)
    xcol = base[int(Y_COL)]
    target = lambda y: xcol + LEAN * max(0.0, Y_COL - y)
    cv = np.array([v[i] for i in chain])
    for it in range(3):
        cur = right_edge(L) if it else base
        du_c = np.array([min(0.0, target(hit[i][0]) - cur[hit[i][0]]) / hit[i][1] / W if i in hit else 0.0 for i in chain])
        worst = max(cur[hit[i][0]] - target(hit[i][0]) for i in hit)
        print(f"neck trim pass {it}: worst overshoot {worst:.0f} px")
        if worst <= 2:
            break
        changes = []
        for n, vs in verts.items():
            vu = np.array([x for _, x, _ in vs]); vv = np.array([y for _, _, y in vs])
            E = np.interp(vv, cv, u[chain]); Lf = np.interp(vv, v[left], u[left]); mid = (E + Lf) / 2
            du = np.clip((vu - mid) / np.maximum(1e-6, E - mid), 0.0, 1.0) * np.interp(vv, cv, du_c)
            q = np.round(du * W).astype(int)   # 1 px buckets
            ops = [{"type": "translate", "delta": [b / W, 0.0], "selection": {"indices": [int(vs[j][0]) for j in np.nonzero(q == b)[0]]}}
                   for b in sorted(set(q.tolist())) if b]
            for j in range(0, len(ops), 16):
                changes += [{"target": M[n], "key": k, "operations": ops[j:j + 16]} for k in keys]
        unbent(g.deform, changes)


if __name__ == "__main__":
    main()
    if "--save" in sys.argv:
        g.save(sys.argv[sys.argv.index("--save") + 1])
