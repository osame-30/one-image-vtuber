"""Show the glasses temples only on the near side of a head turn, starting at the hinge (S3, 2026-11-20).

The temples (work/s1/parts/glasses_temple_L/R.png, drawn at their ~50 deg-turn length) are hidden at rest. On the same 5x5
X x Y grid as glasses_fit, each temple gets opacity 0 except where its side faces the camera (X+ brings the screen-left side
forward), there opacity OPACITY[|X|]; its hinge end is kept on the hinge's outer end and its tip at the ear's front edge (its
root) on the temple's row (closed loop, like glasses_fit). Run after glasses_fit and the ears fit (hinges and ears must already be in place).
Also fades the face line beside the near ear (fade_ear_lines), the same near-side opacity mechanism.
usage (from the repo root, project loaded on 23999): python harness/tools/temple_fit.py [--save <psd2live>]
"""
import math, sys, uuid

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import glasses_fit as g

TEMPLE = {"r": "glasses temple_r", "l": "glasses temple_l"}   # psd2live _r = screen-left
HINGE = {"r": "glasses hinge_r", "l": "glasses hinge_l"}
EAR = {"r": "ear_r", "l": "ear_l"}
EAR_ROOT_INSET = 4.0   # px the tip tucks over the ear's front edge (root). A real temple meets the ear at its root and runs
                       # on behind it; ending inside the back edge it lay across the ear (Astra 6.2 11-24, VTS 左15/左30)
OPACITY = {22.5: 0.85, 45.0: 1.0}
LINE = {"r": "face line ear_r", "l": "face line ear_l"}   # p2l_export.ear_junction: the contour beside each ear
LINE_OPACITY = {22.5: 0.5, 45.0: 0.0}   # near side: half gone at X22.5, gone at X45, so the jaw line ends at the earlobe
FULL_YAW = math.radians(50.0)


def set_opacity(changes):
    for i in range(0, len(changes), 100):
        ov = g.c.call("workspace_overview", {"request": {}})["data"]
        g.job(g.c.call("workspace_call", {"operation": "keyform_apply", "request": {
            "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"), "changes": changes[i:i + 100]}})["data"])


# Under the hair: psd2live stacked the temples with the glasses (560/580), over "front hair base" (500) and the screen-right
# sideburn (510), so they floated over the hair (owner 11-22: "glasses come out of thin air"). A temple runs under the hair
# to the ear: just behind the hair base, still in front of the face (170-180) and the ears (150-160).
DRAW = {"r": 495, "l": 496}


def main():
    L, M = g.layer_ids(), g.mesh_ids()
    ov = g.c.call("workspace_overview", {"request": {}})["data"]
    g.c.call("workspace_call", {"operation": "rig_edit_structure", "request": {"state": ov["state"], "edits": [
        {"action": "static", "kind": "mesh", "id": M[TEMPLE[s]].split(":", 1)[1], "draw_order": DRAW[s]} for s in TEMPLE]}})
    keys = [(x, y) for x in (0.0,) + g.XS for y in (0.0,) + g.YS]
    eye0 = {s: g.bbox(L[f"iris_{s}"], {}) for s in g.SIDES}
    sp0 = eye0["l"]["cx"] - eye0["r"]["cx"]
    yaw = {x: math.acos(min(1.0, (lambda e: (e["l"]["cx"] - e["r"]["cx"]) / sp0)(
        {s: g.bbox(L[f"iris_{s}"], g.pose(x, 0.0)) for s in g.SIDES}))) for x in g.XS}
    keyed = [s for s in TEMPLE if "ParamAngleX" in g.c.call("workspace_inspect", {"request": {
        "scope": "objects", "target": M[TEMPLE[s]]}})["data"]["axes"]]
    if keyed:   # a re-run: the rest key is already transparent, show it to measure
        set_opacity([{"op": "set", "target": M[TEMPLE[s]], "key": {**g.pose(0.0, 0.0), **e}, "channels": {"opacity": 1.0}}
                     for s in keyed for e in g.other_keys(M[TEMPLE[s]])])
    rt = {s: g.bbox(L[TEMPLE[s]], {}) for s in TEMPLE}   # before the rest key goes transparent
    ux = {s: g.px_per_unit(M[TEMPLE[s]], rt[s]) for s in TEMPLE}
    g.create_keys([M[TEMPLE[s]] for s in TEMPLE])
    extra = {s: g.other_keys(M[TEMPLE[s]]) for s in TEMPLE}
    set_opacity([{"op": "set", "target": M[TEMPLE[s]], "key": {**g.pose(x, y), **e},
                  "channels": {"opacity": OPACITY[abs(x)] if near(s, x) else 0.0}} for s in TEMPLE for x, y in keys for e in extra[s]])
    rh = {s: g.bbox(L[HINGE[s]], {}) for s in TEMPLE}
    # the hinge end: screen-left temple runs left from its right end, screen-right temple runs right from its left end
    end = lambda b, s: b["x0"] + b["w"] if s == "r" else b["x0"]
    hinge_out = lambda b, s: b["x0"] if s == "r" else b["x0"] + b["w"]
    gain, last = {}, {}
    for it in range(5):
        changes, err = [], []
        for s in TEMPLE:
            for x, y in keys:
                if not near(s, x):
                    continue
                cur, h = g.bbox(L[TEMPLE[s]], g.pose(x, y)), g.bbox(L[HINGE[s]], g.pose(x, y))
                # length: from the hinge to the ear's front edge on the temple's row - there it goes on behind the ear
                # (3D: the near ear stands off the head, the temple runs along the head into the ear's root). Not past
                # the ear over the hair (owner 11-22). The ear moves with the 3D ears fit.
                front = g.edges(L[EAR[s]], g.pose(x, y), "l" if s == "r" else "r")   # inner side = the ear's front
                rows = np.nonzero(~np.isnan(front))[0]
                r = rows[np.argmin(np.abs(rows - (cur["cy"] - g.BOX[1])))]
                start = hinge_out(h, s) + (end(rt[s], s) - hinge_out(rh[s], s))
                tip = front[r] - EAR_ROOT_INSET if s == "r" else front[r] + EAR_ROOT_INSET
                tw = max(20.0, abs(start - tip))
                sx = min(1.5, max(0.5, tw / cur["w"]))
                dx = hinge_out(h, s) + (end(rt[s], s) - hinge_out(rh[s], s)) - end(cur, s)
                dy = h["y0"] + (rt[s]["y0"] - rh[s]["y0"]) - cur["y0"]
                err.append(max(abs(dx), abs(dy), abs(tw - cur["w"])))
                k = (s, x, y); gn = gain.setdefault(k, [1.0, 1.0])
                if k in last:
                    for i, (asked, before, now) in enumerate(((last[k][0], last[k][2], end(cur, s)), (last[k][1], last[k][3], cur["y0"]))):
                        if abs(asked) > 3:
                            gn[i] = min(5.0, max(0.2, gn[i] * (now - before) / asked))
                last[k] = (dx, dy, end(cur, s), cur["y0"])
                ops = [{"type": "scale", "factors": [sx, 1.0], "pivot": [1.0 if s == "r" else 0.0, 0.5]},
                       {"type": "translate", "delta": [dx / (ux[s][0] * gn[0]), dy / (ux[s][1] * gn[1])]}]
                changes += [{"target": M[TEMPLE[s]], "key": {**g.pose(x, y), **e}, "operations": ops} for e in extra[s]]
        print(f"temples iter {it}: max err {max(err):.1f} px")
        if max(err) < 2:
            break
        g.deform(changes)
    collapse_front(L, M, keys, extra)
    fade_ear_lines(M, keys)


def near(s, x):
    return x != 0 and (s == "r") == (x > 0)   # X+ brings the screen-left ("r") side forward


def fade_ear_lines(M, keys):
    """The near ear stays on the cheek contour (glasses_fit.ear_targets); riggers erase the contour line beside it as the head
    turns, so the face reads as turning into the side of the head and the jaw line ends at the earlobe (owner 11-24, the
    Live2D "lie" instead of the 3D head's skin gap; note.com/himono_vtuber, x.com/kawase1234567). Opacity rises back to 1
    toward X 0 and on the far side, so nothing pops."""
    lines = [s for s in LINE if LINE[s] in M]
    if not lines:
        return
    g.create_keys([M[LINE[s]] for s in lines])
    set_opacity([{"op": "set", "target": M[LINE[s]], "key": {**g.pose(x, y), **e},
                  "channels": {"opacity": LINE_OPACITY[abs(x)] if near(s, x) else 1.0}}
                 for s in lines for e in g.other_keys(M[LINE[s]]) for x, y in keys])
    print("face line beside the near ear faded:", ", ".join(LINE[s] for s in lines))


REST_LEN = 10.0   # px a temple keeps at a front view


def collapse_front(L, M, keys, extra):
    """The X 0 keys kept the temple as drawn (its ~50 deg-turn length), only transparent. A slow turn interpolates from that
    toward the fitted near-side key while fading in, so between X 0 and 22.5 a long faint temple stuck out of the hair into
    thin air (owner, S3 iPhone test 11-22: "メガネのフレームが何もない空中から出てくる"). Seen from the front a temple points
    straight back and shows only its hinge end, so at X 0 it is collapsed onto that end; turning, it grows out of the hinge.
    Measured with the key made visible for the moment, so a rerun leaves it as is."""
    front = [(s, y) for s in TEMPLE for x, y in keys if x == 0.0]
    set_opacity([{"op": "set", "target": M[TEMPLE[s]], "key": {**g.pose(0.0, y), **e}, "channels": {"opacity": 1.0}}
                 for s, y in front for e in extra[s]])
    changes = []
    for s, y in front:
        w = g.bbox(L[TEMPLE[s]], g.pose(0.0, y))["w"]
        if abs(REST_LEN / w - 1) > 0.05:
            ops = [{"type": "scale", "factors": [REST_LEN / w, 1.0], "pivot": [1.0 if s == "r" else 0.0, 0.5]}]
            changes += [{"target": M[TEMPLE[s]], "key": {**g.pose(0.0, y), **e}, "operations": ops} for e in extra[s]]
    if changes:
        g.deform(changes)
    for s, y in front[:1] + front[-1:]:
        print(f"temple_{s} at X0 Y{y:+g}: {g.bbox(L[TEMPLE[s]], g.pose(0.0, y))['w']:.0f} px")
    set_opacity([{"op": "set", "target": M[TEMPLE[s]], "key": {**g.pose(0.0, y), **e}, "channels": {"opacity": 0.0}}
                 for s, y in front for e in extra[s]])


if __name__ == "__main__":
    main()
    if "--save" in sys.argv:
        g.save(sys.argv[sys.argv.index("--save") + 1])
