"""顔まわりのパーツを layers.json にまとめ、PSD を組み立て、確認用の合成を作る。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_90_assemble.py
先に 2x_10 → 2x_20 → 2x_30 → 2x_32 → 2x_40 → 2x_50 を実行しておく。
出力: work/s1/parts/layers.json, face_s1.psd, review/*.png
確認用の合成では、虹彩とハイライトを白目の形で切り抜いて表示する（リグでのクリッピングと同じ。PSD の中の虹彩は丸いまま）。"""
import importlib, json, subprocess, sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

# 奥から手前。(名前, グループ, 最初は非表示か)
ORDER = [("ear_L", "Ears", 0), ("ear_R", "Ears", 0),
         ("face_fill", "Face", 0), ("face_outline", "Face", 0), ("cheek_L", "Face", 0), ("cheek_R", "Face", 0),
         ("cheek_highlight_R", "Face", 0), ("nose_shadow", "Face/Nose", 0), ("nose_highlight", "Face/Nose", 0), ("nose_line", "Face/Nose", 0)]
for k in "LR":
    ORDER += [(f"{n}_{k}", f"Eyes/{k}", n == "eye_closed") for n in
              ["eyelid_shade_lower", "eyelid_shade_upper", "eyewhite", "iris", "highlight", "lash_lower", "lash_upper", "eyelid_line", "eye_closed"]]
ORDER += [("eyebrow_L", "Brows", 0), ("eyebrow_R", "Brows", 0),
          ("glasses_lens_L", "Glasses", 0), ("glasses_lens_R", "Glasses", 0), ("glasses_pad_L", "Glasses", 0), ("glasses_pad_R", "Glasses", 0),
          ("glasses_hinge_L", "Glasses", 0), ("glasses_hinge_R", "Glasses", 0), ("glasses_bridge", "Glasses", 0),
          ("glasses_frame_L", "Glasses", 0), ("glasses_frame_R", "Glasses", 0)]


def composite(bottom, names, closed=False):
    out, clip = bottom.copy(), {}
    for name, _, hidden in names:
        open_eye = name.split("_")[0] in ("eyewhite", "iris", "highlight", "lash", "eyelid") and not name.startswith("eyelid_shade_lower")   # 閉じ目では上まぶたの影も消す
        if (hidden and not closed) or (closed and open_eye):
            continue
        rgb, a = C.load(name)
        k = name[-1]
        if name.startswith("eyewhite"):
            clip[k] = a
        if name.startswith(("iris", "highlight")):
            a = a * clip[k]
        out = C.over(out, rgb, a)
    return out


def crop(img, box, z, path):
    x0, y0, x1, y1 = box
    im = Image.fromarray(np.clip(img[y0:y1, x0:x1], 0, 255).astype(np.uint8))
    im.resize((int((x1 - x0) * z), int((y1 - y0) * z)), Image.LANCZOS).save(path)


if __name__ == "__main__":
    meta = json.load(open(C.OUT + "_meta.json"))
    missing = [n for n, _, _ in ORDER if n not in meta]
    assert not missing, missing
    spec = {"width": C.W, "height": C.H,
            "layers": [{"name": n, "file": f"{n}.png", "left": meta[n]["left"], "top": meta[n]["top"], "group": g, "hidden": bool(h)} for n, g, h in ORDER]}
    json.dump(spec, open(C.OUT + "layers.json", "w"), indent=1)
    r = subprocess.run(["node", "harness/tools/psd_writer/build_psd.mjs", C.OUT + "layers.json", C.OUT + "face_s1.psd"], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0

    B = C.base()
    R = C.OUT + "review/"
    os.makedirs(R, exist_ok=True)
    green = np.broadcast_to(np.array([64, 160, 96], np.float32), B.shape).copy()
    views = {"a_nobangs_on_base": composite(B, ORDER),                       # (a) base_2x の上に顔パーツ全部（前髪なし）
             "a_parts_on_green": composite(green, ORDER),                    # パーツだけ（穴・フチの確認用）
             "a_closed_on_base": composite(B, ORDER, closed=True),           # 閉じ目に切り替えた状態
             "c_fill_only_on_base": composite(B, [o for o in ORDER if o[0] == "face_fill"]),   # (c) 顔の塗りだけ
             "c_fill_only_on_green": composite(green, [o for o in ORDER if o[0] == "face_fill"]),
             "base_2x": B}
    for name, img in views.items():
        crop(img, (600, 250, 1540, 1280), 1, f"{R}{name}_face.png")
        if name.startswith("c_"):
            crop((img - 190) * 3.5, (600, 250, 1540, 1280), 1, f"{R}{name}_face_contrast.png")   # 跡が残っていないかを強調して見る
            continue
        for tag, box, z in [("eyeL", (740, 710, 1010, 890), 5), ("eyeR", (1100, 680, 1380, 850), 5), ("brows", (720, 620, 1400, 760), 2),
                            ("glasses", (690, 680, 1430, 990), 2), ("bridge", (950, 750, 1160, 910), 5), ("hingeL", (680, 770, 790, 870), 7),
                            ("hingeR", (1340, 720, 1440, 820), 7), ("earL", (650, 780, 830, 1030), 4), ("earR", (1340, 720, 1510, 1000), 4), ("sideL", (670, 740, 830, 1040), 4), ("sideR", (1330, 740, 1450, 1010), 4),
                            ("nose_cheeks", (760, 800, 1380, 1010), 2), ("chin", (760, 980, 1400, 1250), 2)]:
            crop(img, box, z, f"{R}{name}_{tag}.png")
    # 自己チェック: 前髪もリムも口もかからないアゴの上の肌は、合成が base_2x とほぼ同じになるはず
    d = np.abs(views["a_nobangs_on_base"] - B)[1100:1170, 980:1180].mean()
    print("mean |composite - base| on chin skin:", round(float(d), 2))
    assert d < 1.5
