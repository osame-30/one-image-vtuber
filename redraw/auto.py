"""自動の描き直し：自分の PC の Stable Diffusion WebUI（Forge / AUTOMATIC1111。起動に --api）に、下絵の塗る範囲だけを
描き直させ、各パーツの in フォルダに auto_<シード>.png を入れる。PixAI で描いて in に保存するのと同じ扱いで、
そのあとは「描き直し2_取り込み」がずれと色を確かめる。"""
import base64, io, json, math, random, urllib.error, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from .guide import BASE

URL = "http://127.0.0.1:7860"
# Animagine XL 4.0's own quality tags; other anime SDXL models take them too
QUALITY = "masterpiece, high score, great score, absurdres"
NEGATIVE = ("lowres, bad anatomy, text, error, worst quality, low quality, low score, bad score, average score, "
            "signature, watermark, username, blurry, deformed, extra eyes, extra mouth")
AREA = 896 * 896      # SDXL on 8 GB: 1024² can run out of memory when the picture is decoded
PAD = 64              # px of the picture around the mask that the model sees ("only masked")
# per part, on top of the guide's prompt and strength: (settings, more negative prompt). Tried on the author's character
# with Animagine XL 4.0 (2026-12-06): starting from the picture, the forehead kept the dark of the bangs it replaced;
# starting from the colour around the mask ("fill") gave clean skin. The open mouth stuck its tongue out half the time.
EXTRA = {
    "mouth_a": ({}, "tongue out"),
    "forehead": ({"inpainting_fill": 0, "denoising_strength": 0.95}, "bangs, hair over eyes, hair over face, shadow"),
}


class NoWebUI(Exception):
    pass


def post(url, path, body=None, timeout=900):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, ConnectionError) as e:
        raise NoWebUI(str(e))


def size_for(mask):
    """Width and height (multiples of 64) the masked area is drawn at: about AREA pixels, the shape of the area."""
    ys, xs = np.nonzero(mask)
    w, h = xs.max() - xs.min() + 1 + 2 * PAD, ys.max() - ys.min() + 1 + 2 * PAD
    r = min(max(w / h, 1 / 3), 3)
    return max(512, round(math.sqrt(AREA * r) / 64) * 64), max(512, round(math.sqrt(AREA / r) / 64) * 64)


def b64(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def body(base, mask, prompt, strength, seed, model=None, folder=None):
    w, h = size_for(np.asarray(mask) > 127)
    extra, negative = EXTRA.get(folder, ({}, ""))
    b = {"init_images": [b64(base)], "mask": b64(mask), "prompt": f"{prompt}, {QUALITY}",
         "negative_prompt": f"{NEGATIVE}, {negative}" if negative else NEGATIVE,
         "denoising_strength": strength, "seed": seed, "steps": 28, "cfg_scale": 5, "sampler_name": "Euler a",
         "width": w, "height": h, "inpaint_full_res": True, "inpaint_full_res_padding": PAD, "inpainting_fill": 1,
         "mask_blur": 8, "inpainting_mask_invert": 0, "resize_mode": 0, "send_images": True, "save_images": False}
    b.update(extra)
    if model:
        b["override_settings"] = {"sd_model_checkpoint": model}
    return b


def pick_model(url, want):
    """The WebUI's checkpoint whose name contains `want` (None: the one it has loaded)."""
    if not want:
        return None
    names = [m["title"] for m in post(url, "/sdapi/v1/sd-models")]
    hit = [n for n in names if want.lower() in n.lower()]
    if not hit:
        raise SystemExit(f"「{want}」という名前のモデルがありません。WebUI にあるもの：\n  " + "\n  ".join(names))
    return hit[0]


def run(out, n=4, url=URL, model=None, parts=None, log=print):
    """n pictures per part into <part>/in/auto_<seed>.png. Returns the files written."""
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    base = Image.open(out / BASE).convert("RGB")
    model = pick_model(url, model)
    log(f"モデル：{model or '（WebUI で選ばれているもの）'}")
    made = []
    for folder, (prompt, strength) in meta["prompts"].items():
        if parts and folder not in parts:
            continue
        d = out / folder
        mask = Image.open(d / "mask.png").convert("L")
        (d / "in").mkdir(exist_ok=True)
        for _ in range(n):
            seed = random.randrange(1, 2 ** 31)
            r = post(url, "/sdapi/v1/img2img", body(base, mask, prompt, strength, seed, model, folder))
            im = Image.open(io.BytesIO(base64.b64decode(r["images"][0]))).convert("RGB")
            if im.size != base.size:
                im = im.resize(base.size, Image.LANCZOS)
            f = d / "in" / f"auto_{seed}.png"
            im.save(f)
            made.append(f)
            log(f"  {folder}：{f.name}")
    return made
