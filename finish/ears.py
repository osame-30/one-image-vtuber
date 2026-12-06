"""耳：奥の耳は頬の裏へ隠す（不透明度のキー。15° で半分、30° で消える）。手前の耳は輪郭から離さず、見える幅を正面と同じに保つ
（耳ごとのワープを角度 X のキーで横に動かす）。3D どおりに耳を離すと「耳が顔から離れて見える」ので、そうしない。"""
import itertools

import numpy as np

from .line import fade
from .p2l import P2LError

TOL = 0.08            # while fitting one key: visible width within 8% of the front view
OK = (0.82, 1.18)     # what counts as fitted (the rule found on the first character)


def visible_width(ear, face):
    """Mean width (px) of the ear where the face does not cover it. ear, face: (H, W) bool masks."""
    rows = int(ear.any(1).sum())
    return float((ear & ~face).sum()) / rows if rows else 0.0


def near_signs(p, m):
    """Which ear comes forward for AngleX > 0. The face moves toward where it turns; the ear on the other side is near."""
    def cx(x):
        return np.nonzero(p.render(m.rect, [m.face["id"]], {"ParamAngleX": float(x)}, edge=512)[..., 3] > 128)[1].mean()
    left_near = cx(m.xmax) > cx(0)
    return {"L": 1 if left_near else -1, "R": -1 if left_near else 1}


def far_ear(p, m, log):
    """The far ear fades like the contour line. psd2live's own fade (earFade, keyed only at 0 and 45) still
    leaves the far ear at about 40 % at 30 degrees, even at earFade 100."""
    for side, ear in zip("LR", m.ears):
        fade(p, ear["id"], -m.near[side], m.xmax)
    log("奥の耳：角度 X 15 で半分、30 で消えるようにしました")


def ear_warp(p, ear_layer_id):
    """The warp the ear mesh hangs from, if it is keyed on AngleX (psd2live: "Left/Right Ear Occlusion")."""
    parent = p.inspect(scope="objects", target=p.mesh_of(ear_layer_id)).get("parent")
    if not parent:
        return None
    try:
        w = p.inspect(scope="objects", target="warp:" + parent)
    except P2LError:
        return None
    return w if "ParamAngleX" in (w.get("axes") or {}) else None


def near_ear(p, m, side, log):
    name = "画面の左の耳" if side == "L" else "画面の右の耳"
    ear = m.ears[0 if side == "L" else 1]
    w = ear_warp(p, ear["id"])
    if w is None:
        log(f"手前の耳（{name}）：耳を動かすワープが無いので飛ばしました")
        return

    def width(x):
        pose = {"ParamAngleX": float(x)}
        face = p.render(m.rect, [m.face["id"]], pose)[..., 3] > 128
        return visible_width(p.render(m.rect, [ear["id"]], pose)[..., 3] > 128, face)

    w0 = width(0)
    if w0 < 2:
        log(f"手前の耳（{name}）：正面で耳がほとんど見えていないので飛ばしました")
        return
    out = -1.0 if side == "L" else 1.0                    # outward on screen
    axes = w["axes"]
    others = [a for a in axes if a != "ParamAngleX"]
    combos = [dict(zip(others, v)) for v in itertools.product(*(axes[a] for a in others))]

    def move(x, d):   # the same sideways move at every AngleY / lean key of this AngleX key
        p.edit("rig_deform", {"changes": [{"target": w["target"], "key": {"ParamAngleX": float(x), **c},
                                           "operations": [{"type": "translate", "delta": [out * d, 0.0]}]}
                                          for c in combos]})

    report, bad = [], False
    for x in [x for x in axes["ParamAngleX"] if x * m.near[side] > 0]:
        cur = width(x)
        d = 0.02 if cur < w0 else -0.02                   # a small first step toward the front-view width
        for _ in range(6):
            if abs(cur / w0 - 1) <= TOL:
                break
            move(x, d)
            new = width(x)
            if abs(new - cur) > 0.5 and (new - cur) / d > 0:
                d = (w0 - new) / ((new - cur) / d)        # secant: the response to the last step
            else:
                d *= 2                                    # no measurable response yet (still hidden / detached)
            cur, d = new, float(np.clip(d, -0.3, 0.3))
        r = cur / w0
        bad |= not (OK[0] <= r <= OK[1])
        report.append(f"{x:+g}°:{r:.2f}")
    log(f"手前の耳（{name}）：見える幅（正面を 1）{' '.join(report)}"
        + ("  ← 0.82〜1.18 に入らなかった角度があります。比較画像で確かめてください" if bad else ""))
