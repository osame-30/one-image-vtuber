"""耳の横の輪郭線：手前側で角度 X 15 で半分、30 で消す（顎の線が耳たぶで終わる）。
線が別のレイヤーに無いとき（See-through の顔は線と塗りが 1 枚）は、顔のレイヤーから取り出して足す。"""
import base64, io

import numpy as np
from PIL import Image
from scipy import ndimage

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
KEYS = (-45, -30, -15, 0, 15, 30, 45)
FADE = ((0, 1.0), (15, 0.5), (30, 0.0))


def split_line(face, rows, side, band=0.03):
    """face: the face layer's own pixels, (H, W, 4) float RGBA 0..255. rows: (y0, y1), the ear's rows in that image.
    side: "L" or "R", the half of the face (as seen). Returns (new_face, line):
    line = the contour there, copied as is and fully opaque, only where the face is fully opaque;
    new_face = the face with those pixels painted with the nearest skin.
    An opaque copy over anything gives the original back, so line over new_face == face, exactly."""
    H, W = face.shape[:2]
    fa = face[..., 3] > 128
    fx = np.nonzero(fa.any(0))[0]
    mid, fw = (fx[0] + fx[-1]) / 2, fx[-1] - fx[0]
    inside = ndimage.distance_transform_edt(fa)          # distance to the face's outer edge
    B = max(4.0, fw * band)                               # how far in from the edge the contour can be
    lum = face[..., :3] @ LUMA
    skin = np.median(lum[inside > 3 * B])
    zone = np.zeros((H, W), bool)
    zone[max(rows[0], 0):max(rows[1], 0)] = True
    if side == "L":
        zone[:, int(mid):] = False
    else:
        zone[:, :int(mid)] = False
    zone &= fa & (inside <= B)
    line = np.zeros_like(face)
    if not zone.any():
        return face.copy(), line
    dark = np.percentile(lum[zone], 5)
    ink = np.clip((skin - lum) / max(skin - dark, 1.0), 0, 1)        # how much of a line each pixel is
    take = (ink * zone > 0.2) & (face[..., 3] >= 255)     # clearly line (a faint blush stays in the face)
    # the line layer also carries a 2 px ring of untouched pixels: the renderer softens a layer's edge, and under
    # that soft edge the face must still be the original, or the repainted skin shows through at rest
    keep = ndimage.binary_dilation(take, iterations=2) & (face[..., 3] >= 255)
    line[keep] = face[keep]
    src = fa & (ink < 0.05) & (inside > 1)                # skin to borrow from: light pixels anywhere on the face
    _, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
    new = face.copy()
    new[take, :3] = face[iy, ix, :3][take]
    return new, line


def opacity_at(x, near_sign):
    """The contour line's opacity at AngleX key x: fades on the near side (x * near_sign > 0), 1 elsewhere."""
    if x * near_sign <= 0:
        return 1.0
    return float(np.interp(abs(x), [a for a, _ in FADE], [v for _, v in FADE]))


def fade(p, layer_id, sign, xmax):
    """Opacity keys on a layer's own mesh along AngleX: half at 15, gone at 30, where x * sign > 0.
    (Keys on the mesh survive a modifier rebuild; keys on psd2live's generated warps do not take.)"""
    p.edit("keyform_apply", {"changes": [
        {"op": "set", "target": p.mesh_of(layer_id), "key": {"ParamAngleX": float(x)},
         "channels": {"opacity": opacity_at(x, sign)}} for x in KEYS if abs(x) <= xmax]})


def png64(a):
    b = io.BytesIO()
    Image.fromarray(np.asarray(a).round().clip(0, 255).astype(np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def apply_lines(p, m, log, tmp):
    """Split the contour beside each ear out of the face (if it isn't its own layer yet) and key its fade.
    m: find_parts() result plus .near ({"L": ±1, "R": ±1}) and .xmax. tmp: a folder for the line PNGs.
    Returns the layers it added (for the front-view check)."""
    if not m.ears:
        return []
    added = []
    todo = [(s, e) for s, e in zip("LR", m.ears) if s not in m.lines]
    if todo:
        tex = p.call("layer_get_texture", {"layer_id": m.face["id"]})
        if tex["native_density"] != {"x": 1.0, "y": 1.0}:
            log("耳の横の輪郭線：顔のレイヤーの解像度がキャンバスと違うので飛ばしました")
            return []
        W, H = tex["raster"]["width"], tex["raster"]["height"]
        rx, ry = tex["canvas_rect"]["left"], tex["canvas_rect"]["top"]
        face = p.image("view_render_layer", {"layer_id": m.face["id"], "target_long_edge": max(W, H),
                                             "max_bytes": 16777216}).astype(np.float32)
        if face.shape[:2] != (H, W):
            log("耳の横の輪郭線：顔の画素を元の大きさで読めなかったので飛ばしました")
            return []
        new, lines = face, {}
        for side, ear in todo:
            new, lines[side] = split_line(new, (int(ear["bounds"][1] - ry), int(ear["bounds"][3] - ry)), side)
        lines = {s: a for s, a in lines.items() if (a[..., 3] > 0).any()}
        if not lines:
            log("耳の横の輪郭線：顔の縁に線が見つからなかったので飛ばしました")
            return []
        p.edit("layer_replace_image", {"layer_id": m.face["id"], "png_base64": png64(new)})
        parent = p.inspect(scope="objects", target=p.mesh_of(m.face["id"]))["parent"]
        for side, a in lines.items():
            ys, xs = np.nonzero(a[..., 3])
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            name = f"face line ear-{side.lower()}"
            f = tmp / f"{name}.png"
            Image.fromarray(a[y0:y1, x0:x1].astype(np.uint8)).save(f)
            p.edit("layer_import_images", {"paths": [str(f.resolve())], "parent_deformer_id": parent,
                                           "anchor_layer_id": m.face["id"], "in_front": True,
                                           "at": [rx + (x0 + x1) / 2, ry + (y0 + y1) / 2]})
            m.lines[side] = next(l for l in p.layers() if l["name"] == name)
            added.append(m.lines[side])
        log(f"耳の横の輪郭線：顔から線を取り出して {len(added)} 枚のレイヤーにしました")
    for side, lay in m.lines.items():
        fade(p, lay["id"], m.near[side], m.xmax)
    log("耳の横の輪郭線：手前側で角度 X 15 で半分、30 で消えるようにしました")
    return added
