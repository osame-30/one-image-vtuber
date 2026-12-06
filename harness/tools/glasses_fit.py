"""Fit rigid-3D glasses keyforms on the psd2live project loaded in the MCP server (S3, owner request 2026-11-19).

psd2live parents every glasses mesh to warps under the Face Warp Deformer with no keys of their own, so the glasses
move like a decal on the skin: at X+45 the lenses lag the eyes by ~130 px and the near lens widens. Here each side's
lens group (frame, frame 2, hinge, pad, lens) gets keys on the ParamAngleX x ParamAngleY grid
{-45,-22.5,0,22.5,45} x {-30,-15,0,15,30}, solved in a loop so its frame lands where a rigid frame would:
  center = own pupil + (rest lens-center offset from the pupil) * (cos yaw, cos pitch) + depth * (sin yaw, -sin pitch)
  width  = rest width * cos(yaw -+ WRAP) / cos(WRAP)   (near lens -WRAP, far lens +WRAP)
  height = rest height * cos(pitch)
yaw comes from the pupil spacing at Y0 (cos = spacing / rest spacing), pitch from the pupil rise at X0 over EYE_DEPTH.

usage (from the repo root, python, project loaded on 23999):
  python harness/tools/glasses_fit.py solve work/s3/glasses/keys.jsonl [--iters 3] [--unit glasses|nose|ears] [--save <psd2live>]
  python harness/tools/glasses_fit.py apply work/s3/glasses/keys.json                # replays saved keys (post-bake)
"""
import base64, io, json, math, sys, uuid
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from p2l_mcp import Client

DEPTH = 60.0      # px the lens plane sits in front of the pupils (~11 mm at 5.6 px/mm)
WRAP = 6.0        # deg each lens plane turns outward
EYE_DEPTH = 300.0  # px from the pitch axis to the pupils (yaw fits gave 266-325)
NOSE_DEPTH = 100.0  # px the nose tip sits in front of the pupils (~18 mm)
EAR_DEPTH = -250.0  # px the ears sit BEHIND the pupils (near the yaw/pitch axes): they lag a turn and drop on looking up
EAR_DEPTH_FAR = -90.0  # on the far side only: hiding the ear fully left a background hole (no far-side hair is drawn)
XS, YS = (-45.0, -22.5, 22.5, 45.0), (-30.0, -15.0, 15.0, 30.0)
PARTS = ("frame", "frame 2", "hinge", "pad", "lens")
SIDES = {"r": "screen-left", "l": "screen-right"}   # psd2live names are the character's sides
BOX = (300, 300, 1500, 1000)
c = Client()


def layer_ids():
    out, n = {}, 0
    while n is not None:
        d = c.call("workspace_inspect", {"request": {"scope": "layers", "offset": n}})["data"]
        out.update({L["name"]: L["id"] for L in d["items"]}); n = d.get("next")
    return out


def mesh_ids():
    out, n = {}, 0
    while n is not None:
        d = c.call("workspace_inspect", {"request": {"scope": "objects", "offset": n}})["data"]
        out.update({o["name"]: o["target"] for o in d["items"] if o["target"].startswith("mesh:")}); n = d.get("next")
    return out


def bbox(lid, vals, BOX=BOX):
    req = {"viewport": {"mode": "canvas_rect", "left": BOX[0], "top": BOX[1], "width": BOX[2], "height": BOX[3]},
           "columns": 1, "target_long_edge": BOX[2], "include_layer_ids": [lid]}
    res = c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [vals]}}})
    im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image").convert("RGBA")
    head = im.height - round(im.width * BOX[3] / BOX[2])
    a = np.asarray(im.crop((0, head, im.width, im.height)))[..., 3] > 8   # lenses are faint
    ys, xs = np.nonzero(a); s = a.shape[1] / BOX[2]
    x0, x1, y0, y1 = BOX[0] + xs.min() / s, BOX[0] + xs.max() / s, BOX[1] + ys.min() / s, BOX[1] + ys.max() / s
    return dict(cx=BOX[0] + xs.mean() / s, cy=BOX[1] + ys.mean() / s, x0=x0, y0=y0, w=x1 - x0, h=y1 - y0)


def pose(x, y):
    return {"ParamAngleX": x, "ParamAngleY": y}


def job(d):
    while d.get("terminal") is False:
        d = c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
    assert d.get("status", "completed") == "completed", str(d)[:500]
    return d


def state():
    return c.call("workspace_overview", {"request": {}})["data"]["state"]


def px_per_unit(target, rest):
    """rig_deform moves are in the PARENT's normalized space (mesh_get_topology gives the mesh's vertices there); the rest
    bbox over the vertex bounds converts px to it. (A per-mesh guess was ~17x off for the small hinge and diverged.)"""
    d = c.call("workspace_call", {"operation": "mesh_get_topology", "request": {"target": target, "limit": 1}})["data"]
    u0, v0, u1, v1 = d["bounds"]
    return rest["w"] / max(1e-6, u1 - u0), rest["h"] / max(1e-6, v1 - v0)


def probe_units(target, lid, extra, key=(45.0, 0.0), step=0.02):
    """px per rig_deform unit, measured: move the mesh by `step` at one key (x then y), read its bbox, move it back."""
    move = lambda d: deform([{"target": target, "key": {**pose(*key), **e}, "operations": [{"type": "translate", "delta": d}]}
                             for e in extra])
    out = []
    for i in range(2):
        d = [0.0, 0.0]; d[i] = step
        b0 = bbox(lid, pose(*key))
        move(d)
        try:
            b1 = bbox(lid, pose(*key))
        finally:   # never leave the probe step in the rig
            move([-v for v in d])
        v = abs((b1["cx"], b1["cy"])[i] - (b0["cx"], b0["cy"])[i]) / step
        if v < 1.0:   # it did not move: any guessed unit would fling or freeze the mesh in the fit loop
            raise SystemExit(f"probe_units: {target} did not move along {'xy'[i]} ({v:.2f} px/unit)")
        out.append(v)
    return tuple(out)


def other_keys(target):
    """Every combination of the target's directly bound axes other than angle X/Y (rig_deform needs full keys)."""
    import itertools
    axes = c.call("workspace_inspect", {"request": {"scope": "objects", "target": target}})["data"]["axes"]
    other = {k: v for k, v in axes.items() if k not in ("ParamAngleX", "ParamAngleY")}
    return [dict(zip(other, vals)) for vals in itertools.product(*other.values())] or [{}]


def create_keys(meshes):
    """ParamAngleY keys at X 0, then ParamAngleX keys at every Y (no-op shapes): a full 5x5 grid on each glasses mesh."""
    noop = [{"type": "translate", "delta": [0.0, 0.0]}]
    job(c.call("author_axis", {"request": {"state": state(), "summary": "glasses Y keys", "parameter": {"id": "ParamAngleY"},
                                           "shapes": [{"target": m, "value": y, "operations": noop} for m in meshes for y in YS]}})["data"])
    for y in (0.0,) + YS:
        key = {"key": {"ParamAngleY": y}} if y else {}
        job(c.call("author_axis", {"request": {"state": state(), "summary": f"glasses X keys at Y{y:+}", "parameter": {"id": "ParamAngleX"},
                                               "shapes": [{"target": m, "value": x, "operations": noop, **key} for m in meshes for x in XS]}})["data"])


def deform(changes):
    for i in range(0, len(changes), 40):
        ov = c.call("workspace_overview", {"request": {}})["data"]
        job(c.call("workspace_call", {"operation": "rig_deform", "request": {   # a document op: no wait_ms
            "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"), "changes": changes[i:i + 40]}})["data"])


def units(kind, eyes, eye0):
    """Rigid groups to fit. Each: meshes moved together, the proxy layer measured, its anchor (a pupil or the pupils'
    midpoint), depth in front of the pupils, whether its size foreshortens, and its side for the near/far wrap."""
    mid = lambda e: ((e["r"]["cx"] + e["l"]["cx"]) / 2, (e["r"]["cy"] + e["l"]["cy"]) / 2)
    if kind == "glasses":
        return [dict(name=f"glasses_{s}", meshes=[f"glasses {p}_{s}" for p in PARTS], proxy=f"glasses frame_{s}",
                     anchor=lambda e, s=s: (e[s]["cx"], e[s]["cy"]), depth=DEPTH, size=True, side=s) for s in SIDES]
    if kind == "nose":   # the tip sits ~18 mm ahead of the pupils; psd2live moved it toward the NEAR eye on a turn
        return [dict(name="nose", meshes=["nose line", "nose shadow", "nose highlight"], proxy="nose line",
                     anchor=mid, depth=NOSE_DEPTH, size=False, side=None)]
    if kind == "ears":   # targets: ear_targets (near ear on the contour, far ear hidden per the 3D head proxy)
        return [dict(name=f"ear_{s}", meshes=[f"ear_{s}"], proxy=f"ear_{s}", anchor=lambda e, s=s: (e[s]["cx"], e[s]["cy"]),
                     depth=EAR_DEPTH, depth_far=EAR_DEPTH_FAR, size=True, side=s) for s in SIDES]
    raise SystemExit(f"unknown unit {kind}")


EAR_HIDE = 4.0   # px the far ear ends inside the cheek once the 3D head hides it
EAR_TUCK = 3.0   # px the near ear's front edge stays under the face on its least-covered row (no sliver of hair between)
EAR_WIDEN = 0.35   # share of the 3D proxy's near-ear widening kept (3D 1.2-1.3x; riggers widen "a little": ~1.07 / 1.10)
EAR_NOD = 0.25     # share of the 3D proxy's up/down slide against the pupils kept (3D: ears drop ~130 px looking up, rise ~190
                   # looking down). In full it slid the ear along contour rows of another slant and sank it into the face
                   # (0.41x visible at X45 Y-30); a quarter keeps it near its rest width, a little parallax, on the contour
EAR3D = Path(__file__).resolve().parents[2] / "work/s3/ear3d/targets.json"   # made by work/s3/ear3d/head3d.py + measure3d.py


def edges(lid, vals, side):
    """Per canvas row of BOX, the outermost pixel x of a layer on the screen-left ("r") or screen-right ("l") side (nan: empty)."""
    req = {"viewport": {"mode": "canvas_rect", "left": BOX[0], "top": BOX[1], "width": BOX[2], "height": BOX[3]},
           "columns": 1, "target_long_edge": BOX[2], "include_layer_ids": [lid]}
    res = c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [vals]}}})
    im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image").convert("RGBA")
    a = np.asarray(im)[im.height - round(im.width * BOX[3] / BOX[2]):, :, 3] > 128
    out = np.full(a.shape[0], np.nan)
    for row in np.nonzero(a.any(1))[0]:
        xs = np.nonzero(a[row])[0]; out[row] = BOX[0] + (xs.min() if side == "r" else xs.max())
    return out


def ear_targets(L, U, rest, target, grid, yaw, eyes, eye0):
    """Ears from a 3D head (owner, S3 11-23: "そのやり方で耳も調整してほしい" - the glasses' 3D method, checked on a real head).
    work/s3/ear3d/head3d.py builds a head whose front view is this art (depths from standard proportions scaled by the
    pupil spacing; the ear art on boards hinged at the head's side, flared 39-41 deg so their front view is the drawing)
    and renders it at this rig's measured yaw/pitch; measure3d.py reads per key, for each ear: hidden or not, how far its
    inner edge stands off the face art's edge (gap, vs rest), its width/height (foreshortening) and its height below the
    pupils (dcy, vs rest). psd2live's contour moves its own way, so the sideways target is set against the rig's own
    contour row by row (over the rows the ear overlaps); heights hang from the rig's pupils.
    Near ear on a turn: the 3D head puts it ~60/100 px off the cheek at X 22.5/45 (side-of-head skin between), ~1.2x
    wider - physically right, but in 2D it read as a face mask stuck on a head (owner 11-24 "耳変だね"). Riggers keep it on
    the contour and erase the contour line beside it instead (p2l_export.ear_junction, temple_fit), so here it hangs on
    the rig's contour, tucked EAR_TUCK px, widened a little (EAR_WIDEN).
    Far ear: hidden from X 22.5 on -> EAR_HIDE px in behind the cheek. Up/down: the ears sit ~70 mm
    behind the eyes, so they drop ~130 px (Y+30) / rise ~190 px (Y-30) against the pupils.
    History: 11-22 contour-relative near/far ears; 11-23 morning the near ear was glued to the cheek row by row (dark back
    hair had shown in the gap); 11-23/24 3D placement + skin strip (failed with the owner); 11-24 back on the contour
    with the line beside it erased."""
    T = json.loads(EAR3D.read_text())
    F0 = {s: edges(L["face"], {}, s) for s in SIDES}
    mid = lambda e: ((e["r"]["cx"] + e["l"]["cx"]) / 2, (e["r"]["cy"] + e["l"]["cy"]) / 2)
    pm0 = mid(eye0)
    for u in U:
        s, r0 = u["side"], rest[u["proxy"]]
        o = -1 if s == "r" else 1   # outward on screen
        inner = edges(L[u["proxy"]], {}, "l" if s == "r" else "r")   # the ear's edge that faces the cheek
        rows = np.nonzero(~np.isnan(inner) & ~np.isnan(F0[s]))[0]
        outer = r0["x0"] if s == "r" else r0["x0"] + r0["w"]
        p0 = o * (outer - F0[s][int(round(r0["cy"] - BOX[1]))])   # px out past the cheek at its center row
        bc0 = r0["x0"] + r0["w"] / 2; inner0 = bc0 - o * r0["w"] / 2; c_off = r0["cx"] - bc0
        hidden = 0
        for x, y in grid:
            t3, tg = T[f"{x:g},{y:g}"][s], target[(u["name"], x, y)]
            tg["cy"] = mid(eyes[(x, y)])[1] + (r0["cy"] - pm0[1]) + EAR_NOD * t3["dcy"]
            F = edges(L["face"], pose(x, y), s)
            if t3["vis"] < 0.05:   # the head hides it: tuck it behind the cheek
                hidden += 1
                tg.update(w=r0["w"], h=r0["h"], cx=F[int(round(tg["cy"] - BOX[1]))] + o * (-EAR_HIDE - r0["w"] / 2))
                continue
            fw, fh = t3["fw"], t3["fh"]
            dy = int(round(tg["cy"] - r0["cy"]))
            rr = rows[(rows + dy >= 0) & (rows + dy < len(F))]
            # on the contour, not where the 3D head puts it (t3["gap"], 60-100 px off the cheek): the least shift that
            # leaves every row covered by EAR_TUCK px, counting how far each row is already under the face at rest
            # (ignoring that buried ~20 of the ear's ~80 px at X45: the near ear looked smaller than at rest); the root
            # (front edge) stays put and the ear widens backward
            ov0 = o * (F0[s][rr] - inner[rr])   # px each ear row is under the face at rest
            fw = 1 + EAR_WIDEN * (fw - 1)
            d = o * (F[rr + dy] - F0[s][rr])   # how far the rig's contour moved out on those rows
            inner_t = inner0 + o * (np.nanpercentile(ov0 + d, 10) - EAR_TUCK)
            tg.update(w=r0["w"] * fw, h=r0["h"] * fh, cx=inner_t + o * r0["w"] * fw / 2 + c_off * fw)
        print(f"{u['name']}: sticks out {p0:.0f} px at rest; 3D targets from {EAR3D.name}, hidden at {hidden} keys")


def solve(out, iters, kind):
    L, M = layer_ids(), mesh_ids()
    eye0 = {s: bbox(L[f"iris_{s}"], {}) for s in SIDES}
    grid = [(x, y) for x in (0.0,) + XS for y in (0.0,) + YS if x or y]
    eyes = {(x, y): {s: bbox(L[f"iris_{s}"], pose(x, y)) for s in SIDES} for x, y in grid}
    sp0 = eye0["l"]["cx"] - eye0["r"]["cx"]
    yaw = {x: math.copysign(math.acos(min(1.0, (eyes[(x, 0.0)]["l"]["cx"] - eyes[(x, 0.0)]["r"]["cx"]) / sp0)), x) for x in XS}
    yaw[0.0] = 0.0
    rise = {y: -((eyes[(0.0, y)]["r"]["cy"] + eyes[(0.0, y)]["l"]["cy"]) / 2 - (eye0["r"]["cy"] + eye0["l"]["cy"]) / 2) for y in YS}
    pitch = {y: math.asin(max(-1.0, min(1.0, rise[y] / EYE_DEPTH))) for y in YS}
    pitch[0.0] = 0.0
    print("yaw deg", {k: round(math.degrees(v), 1) for k, v in yaw.items()}, "pitch deg", {k: round(math.degrees(v), 1) for k, v in pitch.items()})
    U = units(kind, eyes, eye0)
    for u in U:
        u["meshes"] = [n for n in u["meshes"] if n in L]   # e.g. no ear skin in projects made before 11-23
    rest = {n: bbox(L[n], {}) for u in U for n in u["meshes"]}
    target = {}
    for u in U:
        r0, a0 = rest[u["proxy"]], u["anchor"](eye0)
        for x, y in grid:
            t, p = yaw[x], pitch[y]
            a = u["anchor"](eyes[(x, y)])
            far = u["side"] is not None and t != 0 and (u["side"] == "r") != (t > 0)
            dx_depth = u.get("depth_far", u["depth"]) if far else u["depth"]
            tg = dict(cx=a[0] + (r0["cx"] - a0[0]) * math.cos(t) + dx_depth * math.sin(t),
                      cy=a[1] + (r0["cy"] - a0[1]) * math.cos(p) - u["depth"] * math.sin(p))
            if u["size"]:
                near = (u["side"] == "r") == (t > 0)   # turning to screen right (X+) brings the screen-left side forward
                ang = abs(t) - math.radians(WRAP) * (1 if near else -1)
                tg.update(w=r0["w"] * math.cos(ang) / math.cos(math.radians(WRAP)), h=r0["h"] * math.cos(p))
            target[(u["name"], x, y)] = tg
    if kind == "ears":
        ear_targets(L, U, rest, target, grid, yaw, eyes, eye0)
        # The skin strips keep psd2live's draw order, with their ears (150/170), over the neck. Under the neck (45) the
        # neck's outline ran up through the side of the head (preview 11-23). Their bottom fades instead (p2l_export).
    create_keys([M[n] for u in U for n in u["meshes"]])
    extra = {n: other_keys(M[n]) for u in U for n in u["meshes"]}   # e.g. the nose also keys ParamMouthOpenY 0/1
    units_px = {n: px_per_unit(M[n], rest[n]) for u in U for n in u["meshes"]}
    if kind == "ears":   # measured, not read: mesh_get_topology's bounds were off 2-17x for the ear meshes (11-23: ear_r read
        for u in U:      # 2923 px/unit, moved at 173; its skin strip read 309, moved at 2952 and flew ~850 px off on the first pass)
            for n in u["meshes"]:
                units_px[n] = probe_units(M[n], L[n], extra[n])
    # rig_deform's unit is the mesh's own vertex bounds, which can be wider than its visible pixels (the 7 px nose line moved
    # ~13 px per 1/33). So each key keeps a gain: px actually moved / px asked last time, and divides the next request by it.
    gain, last = {}, {}
    for it in range(iters + 1):
        changes, err = [], []
        for u in U:
            r0 = rest[u["proxy"]]
            for x, y in grid:
                tg = target[(u["name"], x, y)]
                fx, fy = (tg["w"] / r0["w"], tg["h"] / r0["h"]) if u["size"] else (math.cos(yaw[x]), math.cos(pitch[y]))
                for n in u["meshes"]:   # every part on its own loop: a gain measured on one part is wrong for another
                    r, cur = rest[n], bbox(L[n], pose(x, y))
                    tx, ty = tg["cx"] + (r["cx"] - r0["cx"]) * fx, tg["cy"] + (r["cy"] - r0["cy"]) * fy
                    big = min(r["w"], r["h"]) >= 15   # tiny parts (pads, hinge ends) only move: their bbox is too noisy to size
                    sx, sy = (r["w"] * fx / cur["w"], r["h"] * fy / cur["h"]) if u["size"] and big else (1.0, 1.0)
                    sx, sy = min(1.5, max(0.67, sx)), min(1.5, max(0.67, sy))
                    dx, dy = tx - cur["cx"], ty - cur["cy"]
                    err.append((abs(dx), abs(dy), abs(sx - 1), abs(sy - 1)))
                    g = gain.setdefault((n, x, y), [1.0, 1.0])
                    if (n, x, y) in last:
                        (px, py), (ax, ay) = last[(n, x, y)], (cur["cx"], cur["cy"])
                        for i, (asked, moved) in enumerate(((px[1], ax - px[0]), (py[1], ay - py[0]))):
                            if abs(asked) > 3:
                                g[i] = min(5.0, max(0.2, g[i] * moved / asked))
                    last[(n, x, y)] = ((cur["cx"], dx), (cur["cy"], dy))
                    jx, jy = cur["w"] / r["w"], cur["h"] / r["h"]   # parent stretch (and earlier scaling) at this key
                    ux, uy = units_px[n]
                    ops = [{"type": "translate", "delta": [dx / (ux * jx * g[0]), dy / (uy * jy * g[1])]}]
                    if (sx, sy) != (1.0, 1.0):
                        ops.insert(0, {"type": "scale", "factors": [sx, sy], "pivot": [0.5, 0.5]})
                    changes += [{"target": M[n], "key": {**pose(x, y), **k}, "operations": ops} for k in extra[n]]
        e = np.array(err)
        print(f"{'check' if it == iters else 'iter %d' % it}: |dx| mean {e[:, 0].mean():.1f} max {e[:, 0].max():.1f}  |dy| mean "
              f"{e[:, 1].mean():.1f} max {e[:, 1].max():.1f}  |w-1| max {e[:, 2].max():.3f}  |h-1| max {e[:, 3].max():.3f}")
        if it == iters:
            break   # last pass only measures
        deform(changes)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"iter": it, "unit": kind, "changes": changes}, ensure_ascii=False) + "\n")


def apply(path):
    """Replay a solve: same key creation, then every iteration's rig_deform changes in order."""
    steps = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    meshes = sorted({ch["target"] for st in steps for ch in st["changes"]})
    create_keys(meshes)
    for st in steps:
        deform(st["changes"])
    print("glasses keys replayed:", len(steps), "steps,", len(meshes), "meshes")


def save(path):
    ov = c.call("workspace_overview", {"request": {}})["data"]
    job(c.call("workspace_call", {"operation": "project_save_as", "wait_ms": 30000, "request": {
        "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"), "path": str(Path(path).resolve())}})["data"])
    print("saved", path)


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        Path(sys.argv[2]).unlink(missing_ok=True)
        solve(sys.argv[2], int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 3,
              sys.argv[sys.argv.index("--unit") + 1] if "--unit" in sys.argv else "glasses")
    elif sys.argv[1] == "apply":
        apply(sys.argv[2])
    if "--save" in sys.argv:   # e.g. --save work/s2/model_baked.psd2live
        save(sys.argv[sys.argv.index("--save") + 1])
