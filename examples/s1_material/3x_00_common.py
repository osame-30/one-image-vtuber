"""S1 パーツ作り（髪）の共通部品。3x_10〜3x_90 から読み込む。実行場所: リポジトリ直下。
座標は base_2x（2048x3072）。L/R は「画面の左／右」。
顔パーツ（work/s1/parts/）は読むだけ。書き込むのは work/s1/parts_hair/ だけ。"""
import importlib, json, os, shutil, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")          # 顔の工程の共通部品（base, poly, smooth_fill, over など）を再利用

OUT = "work/s1/parts_hair/"
WORK, DBG, REVIEW = OUT + "_work/", OUT + "_dbg/", OUT + "review/"
W, H = C.W, C.H
GREEN = (64, 160, 96)
FACE_SRC, FACE_SNAP = "work/s1/parts/", OUT + "_work/face/"


def snapshot_face():
    """顔パーツ（layers.json と、そこに書かれた PNG）を _work/face/ に写す。ファイルが欠けていたら止まる（顔の作業が更新の途中）。"""
    spec = json.load(open(FACE_SRC + "layers.json"))
    missing = [L["file"] for L in spec["layers"] if not os.path.exists(FACE_SRC + L["file"])]
    assert not missing, f"顔パーツが更新の途中（layers.json にあるのに無い）: {missing}"
    newer = [L["file"] for L in spec["layers"] if os.path.getmtime(FACE_SRC + L["file"]) > os.path.getmtime(FACE_SRC + "layers.json")]
    assert not newer, f"顔パーツが更新の途中（layers.json より新しい PNG）: {newer}"
    shutil.rmtree(FACE_SNAP, ignore_errors=True)
    os.makedirs(FACE_SNAP)
    for f in ["layers.json"] + [L["file"] for L in spec["layers"]]:
        shutil.copy2(FACE_SRC + f, FACE_SNAP + f)


def face_layers():
    """顔パーツ（写し）の一覧。奥から手前。"""
    return json.load(open(FACE_SNAP + "layers.json"))["layers"]


def face_load(name):
    L = next(l for l in face_layers() if l["name"] == name)
    return _place(FACE_SNAP + L["file"], L["left"], L["top"])


def _place(path, left, top):
    im = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32)
    rgb, a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    rgb[top:top + im.shape[0], left:left + im.shape[1]] = im[..., :3]
    a[top:top + im.shape[0], left:left + im.shape[1]] = im[..., 3] / 255
    return rgb, a


def face_composite(bottom, groups=None, closed=False, skip=()):
    """顔パーツ（hidden 以外）を bottom の上に重ねる。groups を渡すと、そのグループ（先頭一致）だけ。
    虹彩とハイライトは白目の形で切り抜く（リグでのクリッピングと同じ。顔の工程の確認用合成と同じ扱い）。"""
    out, clip = bottom.copy(), {}
    for L in face_layers():
        n = L["name"]
        open_eye = n.split("_")[0] in ("eyewhite", "iris", "highlight", "lash", "eyelid") and not n.startswith("eyelid_shade_lower")
        if n in skip or (closed and open_eye) or (L["hidden"] and not (closed and n.startswith("eye_closed"))) or (groups and not L["group"].startswith(tuple(groups))):
            continue
        rgb, a = _place(FACE_SNAP + L["file"], L["left"], L["top"])
        k = L["name"][-1]
        if L["name"].startswith("eyewhite"):
            clip[k] = a
        if L["name"].startswith(("iris", "highlight")) and k in clip:
            a = a * clip[k]
        out = C.over(out, rgb, a)
    return out


def save_full(path, rgb, a):
    Image.fromarray(np.dstack([np.clip(rgb + 0.5, 0, 255), np.clip(a * 255 + 0.5, 0, 255)]).astype(np.uint8)).save(path)


def load_full(path):
    im = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32)
    return im[..., :3], im[..., 3] / 255


def save(name, rgb, alpha, pad=2):
    """パーツを切り抜いて parts_hair/ に保存し、_meta.json に位置を書く。"""
    a8 = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(a8)
    assert len(ys), f"{name}: 空のパーツ"
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H), max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    out = np.dstack([np.clip(rgb + 0.5, 0, 255).astype(np.uint8), a8])[y0:y1, x0:x1]
    out[out[..., 3] == 0] = 0
    Image.fromarray(out).save(f"{OUT}{name}.png")
    mp = OUT + "_meta.json"
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    meta[name] = {"left": int(x0), "top": int(y0)}
    json.dump(meta, open(mp, "w"), indent=1)
    print(f"{name}: x{x0}-{x1} y{y0}-{y1}")


def load(name):
    meta = json.load(open(OUT + "_meta.json"))[name]
    return _place(f"{OUT}{name}.png", meta["left"], meta["top"])


def view(path, rgb, box, z=1.0, alpha=None, bg=GREEN, step=None):
    """確認用の切り抜き（目盛りつき）。alpha を渡すと bg 色の上に重ねる。"""
    x0, y0, x1, y1 = box
    c = rgb[y0:y1, x0:x1]
    if alpha is not None:
        c = C.over(np.broadcast_to(np.array(bg, np.float32), c.shape), c, alpha[y0:y1, x0:x1])
    im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).resize((int((x1 - x0) * z), int((y1 - y0) * z)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    step = step or (100 if x1 - x0 > 500 else 50)
    for x in range((x0 // step + 1) * step, x1, step):
        d.line([((x - x0) * z, 0), ((x - x0) * z, 8)], fill=(0, 160, 255)); d.text(((x - x0) * z + 2, 10), str(x), fill=(255, 0, 0))
    for y in range((y0 // step + 1) * step, y1, step):
        d.line([(0, (y - y0) * z), (8, (y - y0) * z)], fill=(0, 160, 255)); d.text((10, (y - y0) * z - 4), str(y), fill=(255, 0, 0))
    im.save(path)
