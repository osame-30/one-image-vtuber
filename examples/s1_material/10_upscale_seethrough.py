"""Upscale the See-through 1280 layers chosen by the judge onto base_2x coordinates (2048x3072).

usage (from the repo root): uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/10_upscale_seethrough.py
writes work/s1/seethrough/up2x/seed<N>_<layer>.png (RGBA, 2048x3072)

1280 canvas -> base_2x: x_2x = 2.4x - 512, y_2x = 2.4y  (realesr-animevideov3 x2, then Lanczos x1.2, then shift).
RGB and alpha are upscaled separately; colours are bled outward under transparent pixels first so edges get no halo.
"""
import subprocess, shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/s1/seethrough/up2x"
TMP = OUT / "_tmp"
ESR = ROOT / "harness/tools/realesrgan/realesrgan-ncnn-vulkan.exe"
PICK = {1234: ["eyewhite", "irides", "eyelash", "eyebrow", "eyewear", "ears", "back hair", "neckwear", "handwear", "topwear"],
        2026: ["face", "neck"],
        42: ["topwear"]}

for d in (TMP / "in", TMP / "out"):
    d.mkdir(parents=True, exist_ok=True)
jobs = []
for seed, names in PICK.items():
    for name in names:
        im = np.asarray(Image.open(ROOT / f"work/s1/seethrough/out/seed{seed}/input/{name}.png").convert("RGBA"))
        rgb, a = im[..., :3], im[..., 3]
        solid = a > 8
        if solid.any() and not solid.all():
            idx = ndi.distance_transform_edt(~solid, return_distances=False, return_indices=True)
            rgb = rgb[idx[0], idx[1]]                      # nearest opaque colour under transparent pixels
        key = f"seed{seed}_{name.replace(' ', '_')}"
        Image.fromarray(rgb.astype(np.uint8)).save(TMP / "in" / f"{key}__rgb.png")
        Image.fromarray(np.dstack([a] * 3)).save(TMP / "in" / f"{key}__a.png")
        jobs.append(key)

r = subprocess.run([str(ESR), "-i", str(TMP / "in"), "-o", str(TMP / "out"), "-n", "realesr-animevideov3", "-s", "2", "-f", "png"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-2000:]

for key in jobs:
    rgb = Image.open(TMP / "out" / f"{key}__rgb.png").convert("RGB").resize((3072, 3072), Image.LANCZOS)
    a = Image.open(TMP / "out" / f"{key}__a.png").convert("L").resize((3072, 3072), Image.LANCZOS)
    big = rgb.convert("RGBA"); big.putalpha(a)
    canvas = Image.new("RGBA", (2048, 3072))
    canvas.paste(big.crop((512, 0, 512 + 2048, 3072)), (0, 0))
    canvas.save(OUT / f"{key}.png")
    print(key, canvas.getbbox())
shutil.rmtree(TMP)
