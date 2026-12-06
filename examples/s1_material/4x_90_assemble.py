"""体・首・口のパーツを layers_body.json と parts_body.psd にまとめ、確認用の合成を review/ に出す。組み立ての前に 4x_32 の口素材を生成する。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/4x_90_assemble.py
頭と合わせるときの重なり順（奥 → 手前）:
  Hair/Back → collar_back → Neck(neck, chin_shadow, neck_line, choker) → Body(shirt_front, sweater_body, chick, sweater_rib, sleeve_R, sleeve_L, collar_L, collar_R)
  → Ears → Face, Face/Nose → Mouth → Eyes 以降（頭の layers.json の順のまま）"""
import importlib, json, os, subprocess, sys
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
from pathlib import Path
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("4x_00_common"); C = K.C
W, H = K.W, K.H
CLIPPED = ("mouth_inner_base", "teeth_lower", "tongue", "teeth_upper")
OPEN = ["mouth_inner", *CLIPPED, "mouth_open_line_lower", "mouth_open_line_upper"]
LAYERS = ([("collar_back", "Body")] + [(n, "Neck") for n in ("neck", "chin_shadow", "neck_line", "choker")]
          + [(n, "Body") for n in ("shirt_front", "sweater_body", "chick", "sweater_rib", "sleeve_R", "sleeve_L", "collar_L", "collar_R")]
          + [(n, "Mouth") for n in OPEN + ["mouth_close"]])


def spec():
    meta = json.load(open(K.OUT + "_meta.json"))
    layers = [{"name": n, "file": n + ".png", "left": meta[n]["left"], "top": meta[n]["top"], "group": g, "hidden": n in OPEN} for n, g in LAYERS]
    for layer in layers:
        if layer["name"] in CLIPPED:
            layer.update(clipping=True, clip_to="mouth_inner")
    return layers


def merged(body):
    """頭と体を合わせた並び（奥 → 手前）。各要素は (レイヤー, 画像のあるフォルダ)。"""
    head = K.head_layers()
    back = [L for L in head if L["group"] == "Hair/Back"]
    face = [L for L in head if L["group"] == "Ears" or L["group"].startswith("Face")]
    rest = [L for L in head if L not in back and L not in face]
    hd = lambda ls: [(L, K.HEAD) for L in ls]
    bd = lambda ls: [(L, K.OUT) for L in ls]
    return (hd(back) + bd([L for L in body if L["group"] != "Mouth"]) + hd(face) + bd([L for L in body if L["group"] == "Mouth"]) + hd(rest))


_png = {}


def compose(stack, bg=(255, 255, 255), hide=(), show=(), only=None, shift=None):
    """重ねる。各レイヤーは自分の四角の中だけ計算する（全画面に広げない）。
    shift: {レイヤー名: (dx, dy)} または 関数(L, フォルダ) -> (dx, dy)。ずらしテスト用。
    口腔底・上下歯・舌は PSD と同じく mouth_inner で切り抜く。
    chin_shadow は neck の不透明度で切り抜く（S2 でのクリッピングと同じ。PSD 自体には切り抜きは入っていない）。"""
    out, clip = np.broadcast_to(np.array(bg, np.float32), (H, W, 3)).copy(), {}
    for L, d in stack:
        n = L["name"]
        if n in hide or (L["hidden"] and n not in show) or (only and not only(L)):
            continue
        if d + L["file"] not in _png:
            _png[d + L["file"]] = np.asarray(Image.open(d + L["file"]).convert("RGBA"))
        im = _png[d + L["file"]]
        dx, dy = (shift(L, d) if callable(shift) else (shift or {}).get(n, (0, 0)))
        x0, y0 = L["left"] + dx, L["top"] + dy
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + im.shape[1], W), min(y0 + im.shape[0], H)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        im = im[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        sl = np.s_[cy0:cy1, cx0:cx1]
        a = im[..., 3].astype(np.float32) / 255
        key = n[-1] if d == K.HEAD else None
        if d == K.HEAD and n.startswith("eyewhite"):                     # 虹彩とハイライトは白目で切り抜く（3x と同じ扱い）
            clip[key] = np.zeros((H, W), np.float32); clip[key][sl] = a
        if d == K.HEAD and n.startswith(("iris", "highlight_")) and key in clip:
            a = a * clip[key][sl]
        if d == K.OUT and n == "neck":
            clip["neck"] = np.zeros((H, W), np.float32); clip["neck"][sl] = a
        if d == K.OUT and n == "chin_shadow" and "neck" in clip:
            a = a * clip["neck"][sl]
        if d == K.OUT and n == "mouth_inner":
            clip["mouth_inner"] = np.zeros((H, W), np.float32); clip["mouth_inner"][sl] = a
        if d == K.OUT and L.get("clip_to") == "mouth_inner":
            if "mouth_inner" not in clip:
                continue
            a = a * clip["mouth_inner"][sl]
        out[sl] = out[sl] * (1 - a[..., None]) + im[..., :3] * a[..., None]
    return out


def side(path, ims, bx, z, step):
    """同じ範囲の切り抜きを横に並べて保存。"""
    tiles = []
    for i, im in enumerate(ims):
        K.grid(K.WORK + f"_t{i}.png", im, bx, z, step)
        tiles.append(Image.open(K.WORK + f"_t{i}.png"))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), tiles[0].height), (255, 0, 0))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0)); x += t.width + 8
    sheet.save(path)


def main():
    importlib.import_module("4x_32_mouth_v2").main()
    _png.clear()
    body = spec()
    json.dump({"width": W, "height": H, "layers": body}, open(K.OUT + "layers_body.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    subprocess.run(["node", "harness/tools/psd_writer/build_psd.mjs", K.OUT + "layers_body.json", K.OUT + "parts_body.psd"], check=True)

    B, st, R = C.base(), merged(body), K.REVIEW
    MG = (255, 0, 255)
    full = compose(st)
    # (a) 全部重ねたもの と base_2x（等倍で横並び）、差の6倍
    Image.fromarray(np.hstack([full, B]).clip(0, 255).astype(np.uint8)).save(R + "a_all_vs_base_full.png")
    diff = np.abs(full - B).sum(-1, keepdims=True).repeat(3, -1) * 6
    Image.fromarray(diff.clip(0, 255).astype(np.uint8)).save(R + "a_diff_x6_full.png")
    print("全体の差: 平均 %.2f、差が30を超える画素 %d" % (np.abs(full - B).sum(-1).mean(), (np.abs(full - B).sum(-1) > 30).sum()))
    for nm, bx, z, s in [("neck", (780, 1080, 1420, 1560), 2, 50), ("collar", (600, 1180, 1520, 1820), 1.5, 50), ("torso", (0, 1300, 2048, 3072), 0.5, 100),
                         ("shoulderL", (100, 1350, 700, 1750), 2, 50), ("shoulderR", (1400, 1420, 1950, 1900), 2, 50), ("armL_edge", (420, 1900, 760, 3072), 1.5, 50)]:
        side(R + f"a_all_vs_base_{nm}.png", [full, B], bx, z, s)
    # (b) 口: 閉じた口 / 開いた口（開いた口は、閉じた線を消して開いた口のパーツを出す）
    opened = compose(st, hide=("mouth_close",), show=OPEN)
    side(R + "b_mouth_closed_vs_base_x4.png", [full, B], (930, 970, 1240, 1120), 4, 20)
    side(R + "b_mouth_open_vs_pixai_x4.png", [opened, np.roll(K.pixai("pixai_mouth_01"), 12, 0)], (930, 970, 1240, 1145), 4, 20)
    side(R + "b_mouth_open_closed_face.png", [full, opened], (680, 600, 1440, 1260), 1.2, 100)
    # Remove only generated mouth-step previews whose numbering changed.
    for old in Path(R).glob("b_mouth_open_step*.png"):
        old.unlink()
    acc = []
    for n in OPEN:                                                       # 開いた口を奥から1枚ずつ足した様子
        acc.append(n)
        K.grid(R + f"b_mouth_open_step{len(acc)}_{n}.png", compose(st, hide=("mouth_close",), show=acc), (960, 1006, 1212, 1146), 4, 20)
    # (c) ヒヨコを消して、下のセーターを見る
    nochick = compose(st, hide=("chick",))
    side(R + "c_nochick_vs_base.png", [nochick, B], (640, 1900, 1480, 2720), 1, 100)
    K.grid(R + "c_nochick_x2_left.png", nochick, (680, 1960, 1100, 2660), 2, 50)
    K.grid(R + "c_nochick_x2_right.png", nochick, (1040, 1960, 1460, 2660), 2, 50)
    # (d) 首・チョーカー・襟
    bx = (780, 1080, 1420, 1600)
    side(R + "d_neck_all_vs_base_x2.png", [full, B], bx, 2, 50)
    nohead = lambda L: L["group"] in ("Body", "Neck")
    K.grid(R + "d_neck_body_only_x2.png", compose(st, MG, only=nohead), (780, 960, 1420, 1660), 2, 50)
    K.grid(R + "d_neck_no_choker_x2.png", compose(st, MG, only=nohead, hide=("choker",)), bx, 2, 50)
    K.grid(R + "d_neck_no_shadow_x2.png", compose(st, MG, only=nohead, hide=("chin_shadow",)), (780, 960, 1420, 1660), 2, 50)
    K.grid(R + "d_neck_no_front_clothes_x2.png", compose(st, MG, only=nohead, hide=("collar_L", "collar_R", "shirt_front", "sweater_rib", "sweater_body", "chick", "sleeve_L", "sleeve_R")),
           (780, 960, 1420, 1660), 2, 50)
    K.grid(R + "d_collar_back_only_x2.png", compose(st, MG, only=lambda L: L["name"] == "collar_back"), (820, 1160, 1360, 1480), 2, 50)
    K.grid(R + "d_no_collar_leaves.png", compose(st, MG, only=nohead, hide=("collar_L", "collar_R")), (600, 1180, 1520, 1820), 1.5, 50)
    K.grid(R + "d_no_sleeves.png", compose(st, MG, only=nohead, hide=("sleeve_L", "sleeve_R")), (0, 1300, 2048, 3072), 0.5, 100)
    # 後ろ髪の下端のトゲが、首と襟で隠れるか
    side(R + "e_backhair_spikes_x3.png", [full, B, compose(st, MG, only=lambda L: L["group"] == "Hair/Back" or nohead(L))], (840, 1060, 1340, 1260), 3, 20)
    # パーツ1枚ずつ（マゼンタの上）
    meta = json.load(open(K.OUT + "_meta.json"))
    for L in body:
        rgb, a = K.H3._place(K.OUT + L["file"], L["left"], L["top"])
        im = Image.open(K.OUT + L["file"])
        bx = (max(L["left"] - 10, 0), max(L["top"] - 10, 0), min(L["left"] + im.width + 10, W), min(L["top"] + im.height + 10, H))
        z = 4 if im.width < 300 else 2 if im.width < 500 else 1 if im.width < 1100 else 0.5
        K.grid(R + f"part_{L['name']}.png", rgb, bx, z, 20 if z >= 4 else 50 if z >= 1 else 100, alpha=a)


if __name__ == "__main__":
    main()
