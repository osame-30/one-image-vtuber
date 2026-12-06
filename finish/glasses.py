"""メガネ：顔を回しても曲がらず、目の上に乗ったまま動くようにする。
psd2live はメガネ（eyewear）を顔の曲面（顔のワープ）に貼るので、横を向くとフレームが曲がって細くなり、上下を向くと目から
大きくずれる。そこで (1) タグを headwear に変えて頭の箱（曲がらない）に付け直し、(2) 角度 X・Y のキーごとに、
メガネを左右の白目の真ん中に合わせて動かし、横幅を目の間隔と同じ割合で縮める（測って直す、を数回）。"""
import itertools

import numpy as np

from .p2l import P2LError

ITERS = 4
TOL = 0.01          # 目の間隔に対するずれ（1%）
OK = 0.03           # これを超える角度は「確かめて」と出す


def blob(a):
    """(cx, cy, width) of an alpha mask, or None when empty."""
    ys, xs = np.nonzero(a)
    if not len(xs):
        return None
    return float(xs.mean()), float(ys.mean()), float(xs.max() - xs.min() + 1)


def target(eyes, eyes0, glass0):
    """Where the glasses go at a pose: the rest offset from the eyes' midpoint, scaled sideways with the eye spacing.
    eyes, eyes0: ((lx, ly), (rx, ry)) at the pose / at rest. glass0: (cx, cy, w) at rest. Returns (cx, cy, w)."""
    (l, r), (l0, r0) = np.array(eyes, float), np.array(eyes0, float)
    s = (r[0] - l[0]) / (r0[0] - l0[0])
    mid, mid0 = (l + r) / 2, (l0 + r0) / 2
    return mid[0] + (glass0[0] - mid0[0]) * s, mid[1] + (glass0[1] - mid0[1]), glass0[2] * s


def find(layers):
    """(eyewear layer, [eye layer screen-left, screen-right]) or (None, note)."""
    ew = [l for l in layers if l.get("role") in ("eyewear",) or "eyewear" in (l.get("tags") or [])]
    if not ew:
        return None, ""
    if len(ew) > 1:
        return None, f"メガネのレイヤーが {len(ew)} 枚あるので、メガネは飛ばします（1 枚のときだけ直せます）"
    eyes = sorted((l for l in layers if l.get("role") == "eyewhite"), key=lambda l: l["bounds"][0] + l["bounds"][2])
    if len(eyes) != 2:
        return None, "白目のレイヤーが左右 2 枚ないので、メガネは飛ばします"
    return (ew[0], eyes), ""


def fix(p, m, log):
    """m: find_parts() result plus .glasses = (eyewear layer, eyes) and .rect. Retags, regenerates, then fits."""
    ew, eyes = m.glasses
    if ew.get("role") == "eyewear":
        p.edit("layer_tag", {"layer_ids": [ew["id"]], "set": ["headwear"]})
        p.edit("rig_generate", {})
        log("メガネ：顔の曲面から外して、頭に付け直しました（タグ headwear）")
    mesh = p.mesh_of(ew["id"])
    axes = p.inspect(scope="objects", target=mesh).get("axes") or {}
    if "ParamAngleX" not in axes:
        raise P2LError("メガネに角度 X のキーがありません")
    xs, ys = axes["ParamAngleX"], axes.get("ParamAngleY", [0.0])
    others = [a for a in axes if a not in ("ParamAngleX", "ParamAngleY")]
    combos = [dict(zip(others, v)) for v in itertools.product(*(axes[a] for a in others))]

    def measure(pose):
        e = [blob(p.render(m.rect, [l["id"]], pose)[..., 3] > 128)[:2] for l in eyes]
        g = blob(p.render(m.rect, [ew["id"]], pose)[..., 3] > 40)
        return e, g

    e0, g0 = measure({})
    spacing = e0[1][0] - e0[0][0]

    def move(key, d, sx=1.0):
        ops = [{"type": "translate", "delta": [float(d[0]), float(d[1])]}]
        if abs(sx - 1) > 1e-4:
            ops.insert(0, {"type": "scale", "factors": [float(sx), 1.0], "pivot": [0.5, 0.5]})
        p.edit("rig_deform", {"changes": [{"target": mesh, "key": {**key, **c}, "operations": ops} for c in combos]})

    # px per rig_deform unit, measured once at the rest key (the head box barely stretches the glasses)
    k0 = {"ParamAngleX": 0.0, "ParamAngleY": 0.0} if "ParamAngleY" in axes else {"ParamAngleX": 0.0}
    unit = []
    for i in range(2):
        d = [0.0, 0.0]; d[i] = 0.02
        move(k0, d)
        moved = measure({})[1]
        move(k0, [-v for v in d])
        unit.append(abs(moved[i] - g0[i]) / 0.02)
    if min(unit) < 1:
        raise P2LError("メガネを動かしても描画が変わりませんでした")

    worst = []
    for x, y in itertools.product(xs, ys):
        if x == 0 and y == 0:
            continue
        key = {"ParamAngleX": float(x), "ParamAngleY": float(y)} if "ParamAngleY" in axes else {"ParamAngleX": float(x)}
        e, g = measure(key)
        gain = [1.0, 1.0]
        for _ in range(ITERS):
            tx, ty, tw = target(e, e0, g0)
            dx, dy, sx = tx - g[0], ty - g[1], tw / g[2]
            if max(abs(dx), abs(dy)) <= TOL * spacing and abs(sx - 1) < 0.01:
                break
            move(key, [dx / (unit[0] * gain[0]), dy / (unit[1] * gain[1])], min(1.5, max(0.67, sx)))
            new = measure(key)[1]
            for i, asked in enumerate((dx, dy)):     # how far it really went: the box stretches at strong turns
                if abs(asked) > 2:
                    gain[i] = float(np.clip(gain[i] * (new[i] - g[i]) / asked, 0.2, 5.0))
            g = new
        tx, ty, _ = target(e, e0, g0)
        worst.append((max(abs(tx - g[0]), abs(ty - g[1])) / spacing, x, y))
    bad = [w for w in worst if w[0] > OK]
    log(f"メガネ：角度 X・Y の {len(worst)} か所で、目の上に乗るように合わせました（ずれは目の間隔の最大 "
        f"{max(worst)[0] * 100:.1f}%）" + ("  ← 合わなかった角度があります。比較画像で確かめてください" if bad else ""))
