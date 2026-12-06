"""Review sheets for the Fable QA gate (see harness/QUALITY_BAR.md).

usage (from the repo root):
  uv run --quiet --no-project --python 3.11 --with psd-tools --with playwright --with pillow \
      python harness/render_review.py Anime2.5DRig/vtuber.psd --original input/original.webp

writes harness/review/<psd stem>/:
  layers.png   every layer cropped to its own bbox (material check)
  compare.png  original | PSD composite | difference
  face.png     rest / half blink / closed / mouth 0.5 / mouth 1 / smile-mouth   (Anime2.5DRig render)
  angles.png   head angle X x Y grid + Z tilt                                    (Anime2.5DRig render)
  report.json  layer table + app diagnostics
"""
import argparse, json, socket, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage

ROOT = Path(__file__).resolve().parent.parent
RIG_DIR = ROOT / "Anime2.5DRig"
BG = (128, 128, 128, 255)


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 0))
    return im


def grid(tiles, cols):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (w * cols, h * rows), (40, 40, 40))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * w, (i // cols) * h))
    return out


def on_bg(rgba):
    bg = Image.new("RGBA", rgba.size, BG)
    bg.alpha_composite(rgba)
    return bg.convert("RGB")


def material(psd_path, original, out):
    psd = PSDImage.open(psd_path)
    W, H = psd.size
    layers, table = [], []
    for L in psd.descendants():
        if L.is_group() or not L.visible:
            continue
        im = Image.new("RGBA", (W, H))
        t = L.topil()
        if t is not None:
            im.paste(t.convert("RGBA"), (L.left, L.top))
        layers.append((L.name, im))
        a = np.asarray(im)[..., 3]
        ys, xs = np.nonzero(a > 64)
        bb = None
        if len(xs):   # see-through leaves faint specks across the canvas; ignore the outer 0.2%
            (x0, x1), (y0, y1) = np.quantile(xs, [.002, .998]), np.quantile(ys, [.002, .998])
            bb = [int(x0), int(y0), int(x1) + 1, int(y1) + 1]
        table.append({"name": L.name, "bbox": bb, "opaque_px": int((a > 128).sum())})
    T = 256
    tiles = []
    for (name, im), row in zip(layers, table):
        tile = Image.new("RGB", (T, T + 16), (40, 40, 40))
        if row["bbox"]:
            x0, y0, x1, y1 = row["bbox"]
            p = max(4, (x1 - x0) // 10)
            crop = on_bg(im.crop((max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p))))
            crop.thumbnail((T, T), Image.LANCZOS)
            tile.paste(crop, ((T - crop.width) // 2, 16 + (T - crop.height) // 2))
        tiles.append(label(tile, f"{name}  {row['opaque_px']}px" if row["bbox"] else f"{name}  EMPTY"))
    grid(tiles, 6).save(out / "layers.png")

    comp = Image.new("RGBA", (W, H), BG)
    whites = {n: im for n, im in layers if n.startswith("eyewhite")}
    hidden = {L.name for L in psd.descendants() if not L.is_group() and not L.visible}
    for name, im in layers:
        if name in ("eye_close", "eye_close2", "eyeclose2", "mouth_open") or name in hidden:   # alternate states
            continue
        if name.split("_")[0] in ("iris", "irides", "highlight"):        # clip to the eye white, as Live2D does
            side = name[len(name.split("_")[0]):]                        # "_L", "_R" or ""
            white = whites.get("eyewhite" + side) or whites.get("eyewhite")
            if white is not None:
                im = im.copy()
                im.putalpha(Image.fromarray((np.asarray(im)[..., 3].astype(np.uint16) * np.asarray(white)[..., 3] // 255).astype(np.uint8)))
        comp.alpha_composite(im)
    panels = [label(comp.convert("RGB"), "PSD composite")]
    if original:
        o = Image.open(original).convert("RGB")
        k = min(W / o.width, H / o.height)        # fit inside the canvas, centred (square See-through canvas or 2x base)
        o = o.resize((round(o.width * k), round(o.height * k)), Image.LANCZOS)
        sq = Image.new("RGB", (W, H), (255, 255, 255))
        sq.paste(o, ((W - o.width) // 2, (H - o.height) // 2))
        diff = np.abs(np.asarray(sq, float) - np.asarray(comp.convert("RGB"), float)).max(2)
        panels = [label(sq, "original (padded)"), panels[0],
                  label(Image.fromarray(np.clip(diff * 3, 0, 255).astype(np.uint8)).convert("RGB"), "difference x3")]
    grid(panels, len(panels)).save(out / "compare.png")
    face = next((r["bbox"] for r in table if r["name"] == "face" and r["bbox"]), None)
    return table, face, (W, H)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rig(psd_path, out, face, size):
    from playwright.sync_api import sync_playwright
    port = free_port()
    srv = subprocess.Popen([sys.executable, "obs_server.py", "--port", str(port)], cwd=RIG_DIR,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/relay-info", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as p:
            b = p.chromium.launch(channel="msedge", headless=True, args=["--ignore-gpu-blocklist"])
            page = b.new_context(viewport={"width": 1400, "height": 1000}, accept_downloads=True).new_page()
            page.goto(f"http://127.0.0.1:{port}/")
            page.set_input_files("#fileInput", str(psd_path))
            page.wait_for_function("window.Anime25D && window.Anime25D.state().layers > 0", timeout=180000)
            time.sleep(2)
            diag = {"rigInfo": page.inner_text("#rigInfo"),
                    "diagnostics": page.eval_on_selector_all("#diagnostics li", "els => els.map(e => e.textContent)")}
            for tg in ("tgIdle", "tgBlink", "tgRand", "tgTalk", "tgPhys"):   # deterministic poses
                if "on" in (page.get_attribute("#" + tg, "class") or ""):
                    page.click("#" + tg)

            def shot(vals):
                base = {"pEyeL": 1, "pEyeR": 1, "pMouthOpen": 0, "pMouthForm": 0, "pAngleX": 0, "pAngleY": 0, "pAngleZ": 0}
                page.evaluate("""(v) => { for (const [id, x] of Object.entries(v)) { const el = document.getElementById(id);
                    el.value = x; el.dispatchEvent(new Event('input', {bubbles: true})); } }""", {**base, **vals})
                time.sleep(1.5)
                with page.expect_download() as dl:
                    page.click("#btnPng")
                path = out / "_frame.png"
                dl.value.save_as(path)
                return Image.open(path).convert("RGBA")

            W, H = size
            fx0, fy0, fx1, fy1 = face or (W // 3, H // 6, 2 * W // 3, H // 2)
            fw, fh = fx1 - fx0, fy1 - fy0
            fbox = (fx0 - fw * 0.15, fy0 - fh * 0.35, fx1 + fw * 0.15, fy1 + fh * 0.1)
            ubox = (fx0 - fw * 0.9, fy0 - fh * 0.6, fx1 + fw * 0.9, fy1 + fh * 1.3)

            def tile(im, box, text, t=360):
                c = on_bg(im.crop(tuple(int(v) for v in box)))
                c = c.resize((t, int(t * c.height / c.width)), Image.LANCZOS)
                return label(c, text)

            faces = [("rest", {}), ("eyes 0.5", {"pEyeL": .5, "pEyeR": .5}), ("eyes 0", {"pEyeL": 0, "pEyeR": 0}),
                     ("mouth 0.5", {"pMouthOpen": .5}), ("mouth 1", {"pMouthOpen": 1}),
                     ("mouth .6 + form +1", {"pMouthOpen": .6, "pMouthForm": 1})]
            grid([tile(shot(v), fbox, n) for n, v in faces], 3).save(out / "face.png")
            angles = [(f"X{x:+} Y{y:+}", {"pAngleX": x, "pAngleY": y}) for y in (1, 0, -1) for x in (-1, 0, 1)]
            angles += [("Z -1", {"pAngleZ": -1}), ("Z +1", {"pAngleZ": 1}), ("X+1 Y+1 Z+1", {"pAngleX": 1, "pAngleY": 1, "pAngleZ": 1})]
            grid([tile(shot(v), ubox, n, 300) for n, v in angles], 3).save(out / "angles.png")
            (out / "_frame.png").unlink(missing_ok=True)
            b.close()
        return diag
    finally:
        srv.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("psd")
    ap.add_argument("--original")
    ap.add_argument("--no-rig", action="store_true", help="material sheets only (PSD not built for Anime2.5DRig yet)")
    a = ap.parse_args()
    psd_path = Path(a.psd).resolve()
    out = ROOT / "harness" / "review" / psd_path.stem
    out.mkdir(parents=True, exist_ok=True)
    table, face, size = material(psd_path, a.original, out)
    report = {"psd": str(psd_path), "size": size, "layers": table}
    if not a.no_rig:
        report.update(rig(psd_path, out, face, size))
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
