"""Tuck the far (screen-left) ear behind the cheek on a left turn (S3, 2026-11-20).

At ParamAngleX -45 the cheek contour slides right off the lower ear and a ~12 px background stripe opens between them
(rows y820-920); at -22.5 it starts. The far ear should go behind the cheek, so ear_r (psd2live name of our screen-left
ear) moves right by SHIFT px at the X- keys of the same 5x5 grid glasses_fit uses (closed loop on its bbox center).
usage (from the repo root, project loaded on 23999, after glasses_fit): python harness/tools/ear_fit.py [--save <psd2live>]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import glasses_fit as g

SHIFT = {-45.0: 30.0, -22.5: 15.0}


def main():
    L, M = g.layer_ids(), g.mesh_ids()
    n = "ear_r"
    grid = [(x, y) for x in (0.0,) + g.XS for y in (0.0,) + g.YS if x or y]
    base = {(x, y): g.bbox(L[n], g.pose(x, y)) for x, y in grid if x in SHIFT}
    target = {k: base[k]["cx"] + SHIFT[k[0]] for k in base}
    g.create_keys([M[n]])
    extra = g.other_keys(M[n])
    r = g.bbox(L[n], {}); unit = g.px_per_unit(M[n], r)[0]; gain = {k: 1.0 for k in base}; last = {}
    for it in range(4):
        changes, err = [], []
        for k in base:
            cur = g.bbox(L[n], g.pose(*k)); dx = target[k] - cur["cx"]; err.append(abs(dx))
            if k in last and abs(last[k][1]) > 2:
                gain[k] = min(5.0, max(0.2, gain[k] * (cur["cx"] - last[k][0]) / last[k][1]))
            last[k] = (cur["cx"], dx)
            changes += [{"target": M[n], "key": {**g.pose(*k), **e}, "operations": [
                {"type": "translate", "delta": [dx / (unit * gain[k]), 0.0]}]} for e in extra]
        print(f"iter {it}: |dx| max {max(err):.1f}")
        if max(err) < 1.5:
            break
        g.deform(changes)


if __name__ == "__main__":
    main()
    if "--save" in sys.argv:
        g.save(sys.argv[sys.argv.index("--save") + 1])
