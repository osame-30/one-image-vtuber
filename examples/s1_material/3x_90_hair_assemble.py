"""髪パーツを layers_hair.json にまとめ、PSD を組み立て、確認用の合成を作る。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/3x_90_hair_assemble.py
先に 3x_10 → 3x_20 を実行しておく。
出力: work/s1/parts_hair/layers_hair.json, hair_s1.psd, review/*.png
確認用の合成の重ね順（奥→手前）:
  Hair/Back →（仮の首・服）→ 顔（Ears, Face, Eyes, Brows）→ Hair/Base → side hair_R → 顔（Glasses）
  → side hair_L → Hair/Front → Glasses/Over（眼鏡の上掛け）→ Hair/Ahoge
  ※ 元の絵では、画面右のもみあげは眼鏡の丁番・リムより奥、画面左のもみあげは丁番より手前に描かれている。
review/ の中身:
  a_*        全部重ねた頭部と base_2x の並べ比較、差の図、閉じ目
  b_*        前髪の束を1本ずつ外した状態
  c_*        前髪の束ごとの色分け
  hair_only_magenta_*   髪だけ（マゼンタ背景）。リム・丁番・眉の形が髪に残っていないかを見る用
  sway_A/B_* 揺れテスト。前髪の束を根元を軸に ±5° 回す（A: 奇数番 +5°・偶数番 −5°、B: その逆）
  part_*     パーツ1枚ずつ"""
import importlib, json, subprocess, sys, os
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("3x_00_common")
C = K.C
S = importlib.import_module("3x_20_hair_split")

FRONT = [f"front hair_{i}" for i in S.Z_ORDER]
ORDER = [("back hair", "Hair/Back"), ("back hair_nape_L", "Hair/Back"), ("back hair_nape_R", "Hair/Back"),
         ("hair base", "Hair/Base"), ("side hair_R", "Hair/Side"), ("side hair_L", "Hair/Side")] \
        + [(n, "Hair/Front") for n in FRONT] + [("glasses_frame_over_L", "Glasses/Over"), ("glasses_frame_over_R", "Glasses/Over")] \
        + [("ahoge", "Hair/Ahoge"), ("stray hair", "Hair/Ahoge")]
COLORS = {1: (230, 60, 60), 2: (240, 160, 40), 3: (220, 220, 50), 4: (60, 190, 80), 5: (60, 190, 220), 6: (70, 100, 235), 7: (180, 80, 220)}
HEAD = (440, 0, 1700, 1300)
ROWS = 1400                                                       # 合成は頭のある高さまでで行う（速くするため）
MAGENTA = (255, 0, 255)


def stack(layers):
    """(rgb, a) のリストを奥から重ねて、1枚の (rgb, a) にまとめる。"""
    acc = np.zeros((ROWS, C.W, 3), np.float32)                    # 透明度を掛けた色
    aa = np.zeros((ROWS, C.W), np.float32)
    for rgb, a in layers:
        acc = acc * (1 - a[..., None]) + rgb * a[..., None]
        aa = aa + a * (1 - aa)
    return acc / np.maximum(aa, 1e-6)[..., None], aa


def face_stack(groups, closed=False):
    """顔パーツ（写し）のうち groups のものを1枚にまとめる。虹彩とハイライトは白目の形で切り抜く。"""
    out, clip = [], {}
    for L in K.face_layers():
        n = L["name"]
        open_eye = n.split("_")[0] in ("eyewhite", "iris", "highlight", "lash", "eyelid") and not n.startswith("eyelid_shade_lower")
        if (closed and open_eye) or (L["hidden"] and not (closed and n.startswith("eye_closed"))) or not L["group"].startswith(tuple(groups)):
            continue
        rgb, a = K._place(K.FACE_SNAP + L["file"], L["left"], L["top"])
        rgb, a = rgb[:ROWS], a[:ROWS]
        if n.startswith("eyewhite"):
            clip[n[-1]] = a
        if n.startswith(("iris", "highlight")) and n[-1] in clip:
            a = a * clip[n[-1]]
        out.append((rgb, a))
    return stack(out)


def rotate(part, deg, pivot):
    """パーツを pivot を軸に deg 度回す（透明度を掛けた色で回すので、縁に色がにじまない）。"""
    rgb, a = part
    pre = np.dstack([rgb * a[..., None], a * 255])
    im = Image.fromarray(np.clip(pre + 0.5, 0, 255).astype(np.uint8), "RGBa").rotate(deg, Image.BICUBIC, center=pivot)
    out = np.asarray(im).astype(np.float32)
    a2 = out[..., 3] / 255
    return out[..., :3] / np.maximum(a2, 1e-6)[..., None], a2


def composite(skip=(), closed=False, bottom=None, sway=None, hair_only=False):
    """髪＋顔パーツの合成。skip に入れた髪パーツは外す。sway = {パーツ名: 角度} で前髪の束を根元を軸に回す。"""
    out = np.full((ROWS, C.W, 3), 255, np.float32) if bottom is None else bottom.copy()
    def put(layer):
        nonlocal out
        out = C.over(out, *layer)
    def hair(*names_or_groups):
        for n, g in ORDER:
            if (g in names_or_groups or n in names_or_groups) and n not in skip:
                put(rotate(PARTS[n], sway[n], PIVOT[n]) if sway and n in sway else PARTS[n])
    hair("Hair/Back")
    if not hair_only:
        put(BODY)                                                 # 仮の首・服（base_2x の画素。まだパーツが無いので）
        put(FACE_CLOSED if closed else FACE_OPEN)
    hair("Hair/Base", "side hair_R")
    if not hair_only:
        put(GLASSES)
    hair("side hair_L", "Hair/Front")
    if not hair_only:
        hair("Glasses/Over")                                      # 眼鏡の上掛け（眼鏡と一緒に動くので、揺れテストでは回さない）
    hair("Hair/Ahoge")
    return out


def crop(img, box, z, path):
    x0, y0, x1, y1 = box
    im = Image.fromarray(np.clip(img[y0:y1, x0:x1], 0, 255).astype(np.uint8))
    im.resize((int((x1 - x0) * z), int((y1 - y0) * z)), Image.LANCZOS).save(path)


def side_by_side(a, b, box, z, path):
    x0, y0, x1, y1 = box
    pair = np.concatenate([a[y0:y1, x0:x1], np.full((y1 - y0, 12, 3), 128, np.float32), b[y0:y1, x0:x1]], 1)
    Image.fromarray(np.clip(pair, 0, 255).astype(np.uint8)).resize((int(pair.shape[1] * z), int(pair.shape[0] * z)), Image.LANCZOS).save(path)


if __name__ == "__main__":
    meta = json.load(open(K.OUT + "_meta.json"))
    spec = {"width": C.W, "height": C.H,
            "layers": [{"name": n, "file": f"{n}.png", "left": meta[n]["left"], "top": meta[n]["top"], "group": g, "hidden": False} for n, g in ORDER]}
    json.dump(spec, open(K.OUT + "layers_hair.json", "w"), indent=1)
    r = subprocess.run(["node", "harness/tools/psd_writer/build_psd.mjs", K.OUT + "layers_hair.json", K.OUT + "hair_s1.psd"], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0

    B = C.base()[:ROWS]
    cover = np.maximum.reduce([K.face_load(n)[1] for n in ("face_fill", "ear_L", "ear_R")])[:ROWS]
    hair_a = K.load_full(K.WORK + "hair_visible.png")[1][:ROWS]
    M = K.load_full(K.WORK + "rim_mask.png")[1][:ROWS] > 0.5
    yy = C.YY[:ROWS]
    BODY = (B, ((B.min(-1) < 250) & (yy > 1000) & (cover < 0.5) & (hair_a == 0)).astype(np.float32))
    PARTS = {n: tuple(v[:ROWS] for v in K.load(n)) for n, _ in ORDER}
    FACE_OPEN, FACE_CLOSED = face_stack(["Ears", "Face", "Eyes", "Brows"]), face_stack(["Ears", "Face", "Eyes", "Brows"], closed=True)
    GLASSES = face_stack(["Glasses"])
    PIVOT = {}                                                    # 束の根元 = 根元の線の上で、束の横幅のまん中
    for n in FRONT:
        ys, xs = np.nonzero(PARTS[n][1] > 0.5)
        top = ys < ys.min() + 80
        PIVOT[n] = (float(xs[top].mean()), float(S.ROOT(xs[top].mean())))
    R = K.REVIEW
    os.makedirs(R, exist_ok=True)
    allc = composite()

    # (a) 顔＋髪を全部重ねた頭部 と base_2x
    VIEWS = [("head", HEAD, 0.75), ("bangsL", (560, 480, 1100, 960), 1.5), ("bangsR", (1000, 440, 1600, 960), 1.5),
             ("eyeL", (720, 640, 1020, 870), 3), ("eyeR", (1140, 620, 1430, 880), 3),
             ("top", (700, 0, 1300, 320), 1.5), ("sideL", (600, 740, 840, 960), 4), ("sideR", (1280, 700, 1520, 940), 4),
             ("napeL", (820, 1040, 980, 1200), 4), ("napeR", (1240, 940, 1420, 1150), 4), ("chin_neck", (740, 900, 1420, 1300), 1.5)]
    for tag, box, z in VIEWS:
        side_by_side(allc, B, box, z, f"{R}a_all_vs_base_{tag}.png")
    diff = np.abs(allc - B).max(-1)
    crop(np.dstack([diff * 6] * 3), HEAD, 0.75, f"{R}a_diff_x6_head.png")
    crop(composite(closed=True), HEAD, 0.75, f"{R}a_closed_head.png")
    crop(composite(closed=True), (720, 620, 1430, 880), 2, f"{R}a_closed_eyes_x2.png")

    # 髪だけ（マゼンタ背景）
    mg = np.broadcast_to(np.array(MAGENTA, np.float32), B.shape)
    hair_only = composite(bottom=mg, hair_only=True, skip=["back hair"])
    crop(hair_only, HEAD, 0.75, f"{R}hair_only_magenta_head.png")
    crop(hair_only, (700, 620, 1440, 920), 2, f"{R}hair_only_magenta_eyes_x2.png")
    front_only = composite(bottom=mg, hair_only=True, skip=[n for n, g in ORDER if g != "Hair/Front" and not n.startswith("side")])
    crop(front_only, (700, 620, 1440, 920), 2, f"{R}hair_only_magenta_front_side_eyes_x2.png")
    for n, _ in ORDER:                                            # パーツ1枚ずつ
        rgb, a = PARTS[n]
        ys, xs = np.nonzero(a > 0)
        box = (max(xs.min() - 20, 0), max(ys.min() - 20, 0), min(xs.max() + 20, C.W), min(ys.max() + 20, ROWS))
        z = min(2.0, 1100 / max(box[2] - box[0], box[3] - box[1]))
        K.view(f"{R}part_{n.replace(' ', '_')}.png", rgb, box, z, alpha=a, bg=MAGENTA)

    # 揺れテスト
    for tag, sign in (("A", 1), ("B", -1)):
        sw = {f"front hair_{i}": sign * (5 if i % 2 else -5) for i in range(1, 8)}
        img = composite(sway=sw)
        crop(img, HEAD, 0.75, f"{R}sway_{tag}_head.png")
        crop(img, (700, 600, 1440, 900), 2, f"{R}sway_{tag}_eyes_x2.png")
        crop(composite(sway=sw, closed=True), (700, 600, 1440, 900), 2, f"{R}sway_{tag}_closed_eyes_x2.png")

    # (b) 前髪の束を1本ずつ外した状態
    for i in range(1, 8):
        crop(composite(skip=[f"front hair_{i}"]), (480, 380, 1640, 980), 1, f"{R}b_without_front_{i}.png")
    crop(composite(skip=FRONT), (480, 380, 1640, 980), 1, f"{R}b_without_all_front.png")
    crop(composite(skip=FRONT + ["hair base", "ahoge", "stray hair", "side hair_L", "side hair_R"]), HEAD, 0.75, f"{R}b_back_hair_only_head.png")

    # (c) 前髪の束ごとの色分け（境界の通り方が分かるよう、髪だけを暗い背景に置く）
    idx = np.load(K.WORK + "front_idx.npy")[:ROWS]
    tint = np.full_like(B, 30)
    hv = K.load_full(K.WORK + "hair_visible.png")[0][:ROWS]
    tint = C.over(tint, hv * 0.5 + 60, hair_a)
    for i, col in COLORS.items():
        m = ((idx == i) * hair_a)[..., None]
        tint = tint * (1 - m) + (hv * 0.5 + np.array(col, np.float32) * 0.5) * m
    x0, y0, x1, y1 = (480, 380, 1640, 980)
    im = Image.fromarray(np.clip(tint[y0:y1, x0:x1], 0, 255).astype(np.uint8)).resize(((x1 - x0) * 2, (y1 - y0) * 2), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    for i, col in COLORS.items():
        ys_, xs_ = np.nonzero(idx == i)
        dr.text(((int(xs_.mean()) - x0) * 2, (int(ys_.mean()) - y0) * 2), f"front hair_{i}", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    for x in range(500, x1, 100):
        dr.text(((x - x0) * 2, 2), str(x), fill=(255, 255, 0))
    for y in range(400, y1, 100):
        dr.text((2, (y - y0) * 2), str(y), fill=(255, 255, 0))
    im.save(f"{R}c_front_split_colors_x2.png")

    # --- 数字での自己チェック ---
    d_crown = diff[250:420, 900:1150].mean()
    e = diff[M]
    print("crown hair |still - base| mean:", round(float(d_crown), 3))
    print(f"inside band ({int(M.sum())} px): |still - base| mean {e.mean():.1f}, p50 {np.percentile(e, 50):.0f}, p95 {np.percentile(e, 95):.0f}, "
          f"px>=12: {int((e >= 12).sum())} ({100 * (e >= 12).mean():.0f}%)")
    hz = (hair_a > 0) & ~M
    print(f"hair outside band ({int(hz.sum())} px): |still - base| mean {diff[hz].mean():.2f}, px>=12: {int((diff[hz] >= 12).sum())} ({100 * (diff[hz] >= 12).mean():.2f}%)")
    for n, _ in ORDER:                                            # 透明な所につながっている白い画素が残っていないか
        rgb, a = PARTS[n]
        w = (a > 0.5) & (rgb.min(-1) > 235) & ~M
        lab, k = __import__("scipy.ndimage", fromlist=["x"]).label(w, structure=np.ones((3, 3)))
        t = np.unique(lab[w & __import__("scipy.ndimage", fromlist=["x"]).binary_dilation((a == 0) & (hair_a == 0), structure=np.ones((3, 3)))])
        cnt = int(np.isin(lab, t[t > 0]).sum())
        if cnt:
            print(f"  white px connected to transparency in {n}: {cnt}")
    assert d_crown < 0.5
