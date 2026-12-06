"""Review sheets for a psd2live rig (S2).

Poses come from the project loaded in the MCP server (view_render_poses, ~0.5 s/pose, physics off), so build it
first with harness/tools/p2l_build.py (which leaves it loaded). Clips come from the saved project via the CLI
(`export --target png-sequence`, physics on, ~1 min each).

usage (from the repo root):
  uv run --quiet --no-project --python 3.11 --with psd-tools --with pillow --with numpy \
      python harness/p2l_review.py work/s2/p2l_input/model_p2l.psd --project work/s2/model.psd2live [--no-clips]
  ... python harness/p2l_review.py poses <out.png> --box L T W H [--tile 720] [--cols 3] [--hide "neck shadow"] \
      "label:ParamAngleZ=10,ParamBodyAngleZ=5" "rest:" ...
Default out dir: harness/review/model_p2l/
  face.png    rest / blink / mouth / mouth form / gaze / eye smile   (720 px tiles)
  angles.png  head X x Y grid, Z tilt, body X                        (600 px tiles)
  clips.png   frames of the generated Idle / Shake / Talk motions (physics on)
  frames/     12 consecutive 1024 px frames (rendered at 2048, halved) from the middle of each clip
"""
import argparse, base64, io, os, subprocess, sys, tempfile, time
from pathlib import Path

from PIL import Image
from psd_tools import PSDImage

from render_review import label, grid, on_bg, ROOT

sys.path.insert(0, str(ROOT / "harness/tools"))
from p2l_mcp import Client

EXE = Path(os.environ.get("P2L_EXE", ROOT / "psd2live/app/PSD2Live.exe"))   # P2L_EXE: trial another psd2live build
FACE = [("rest", ""), ("eyes 0.5", "ParamEyeLOpen=0.5,ParamEyeROpen=0.5"), ("eyes 0", "ParamEyeLOpen=0,ParamEyeROpen=0"),
        ("mouth 0.5", "ParamMouthOpenY=0.5"), ("mouth 1", "ParamMouthOpenY=1"), ("mouth .6 form +1", "ParamMouthOpenY=0.6,ParamMouthForm=1"),
        ("form -1", "ParamMouthForm=-1"), ("gaze X+1", "ParamEyeBallX=1"), ("eye smile", "ParamEyeLSmile=1,ParamEyeRSmile=1"),
        ("smile + closed", "ParamEyeLOpen=0,ParamEyeROpen=0,ParamEyeLSmile=1,ParamEyeRSmile=1")]
ANGLES = [(f"X{x:+} Y{y:+}", f"ParamAngleX={x},ParamAngleY={y}") for y in (30, 0, -30) for x in (-30, 0, 30)]
ANGLES += [("Z -30", "ParamAngleZ=-30"), ("Z +30", "ParamAngleZ=30"), ("X+30 Y+30 Z+30", "ParamAngleX=30,ParamAngleY=30,ParamAngleZ=30"),
           ("body X -10", "ParamBodyAngleX=-10"), ("body X +10", "ParamBodyAngleX=10")]
CLIPS = ["Idle", "Shake", "Talk"]


def parse(values):
    return {k: float(v) for k, v in (p.split("=") for p in values.split(",") if p)}


def pose_sheet(out, box, poses, tile=720, cols=3, hide=()):
    """poses: [(label, "ParamX=1,...")]; box: canvas (PSD pixel) rect L, T, W, H."""
    c = Client()
    req = {"viewport": {"mode": "canvas_rect", "left": box[0], "top": box[1], "width": box[2], "height": box[3]},
           "columns": 1, "target_long_edge": tile * max(box[3], box[2]) // box[2] + 24}
    if hide:
        layers, nxt = [], 0
        while nxt is not None:   # paged, 24 per call
            d = c.call("workspace_inspect", {"request": {"scope": "layers", "offset": nxt}})["data"]
            layers, nxt = layers + d["items"], d.get("next")
        req["include_layer_ids"] = [L["id"] for L in layers if L["name"] not in hide]
        assert len(req["include_layer_ids"]) + len(hide) == len(layers), f"--hide names not found: {hide}"
    tiles = []
    for name, values in poses:
        res = c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [parse(values)]}}})
        if res.get("isError"):
            raise RuntimeError(str(res.get("content"))[:1500])
        im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image")
        head = im.height - round(im.width * box[3] / box[2])   # psd2live draws a label bar on top
        im = on_bg(im.crop((0, head, im.width, im.height)).convert("RGBA")).resize((tile, round(tile * box[3] / box[2])), Image.LANCZOS)
        tiles.append(label(im, name))
    grid(tiles, cols).save(out)
    return out


def p2l(args, log):
    """Run PSD2Live; on a Java error the launcher shows a dialog and never exits, so kill it once stderr has text."""
    with open(log, "w") as out, open(str(log) + ".err", "w+") as err:
        p = subprocess.Popen([str(EXE), *args, "--lang", "en"], stdout=out, stderr=err)
        while p.poll() is None:
            time.sleep(2)
            err.seek(0)
            if err.read(1):
                time.sleep(2)
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)   # own tree only: MCP servers keep running
                err.seek(0)
                raise RuntimeError(f"psd2live {args[:3]}: {err.read(800)}")


def main():
    if sys.argv[1:2] == ["poses"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("out"); ap.add_argument("poses", nargs="+")
        ap.add_argument("--box", nargs=4, type=int, required=True)
        ap.add_argument("--tile", type=int, default=720); ap.add_argument("--cols", type=int, default=3)
        ap.add_argument("--hide", action="append", default=[])
        a = ap.parse_args()
        print(pose_sheet(a.out, a.box, [p.split(":", 1) for p in a.poses], a.tile, a.cols, a.hide))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("psd")
    ap.add_argument("--project", required=True, help="saved .psd2live project, the one loaded in the MCP server")
    ap.add_argument("--no-clips", action="store_true")
    a = ap.parse_args()
    out = ROOT / "harness/review" / (Path(a.project).stem + "_p2l")
    out.mkdir(parents=True, exist_ok=True)
    face = next(L for L in PSDImage.open(a.psd).descendants() if L.name == "face")
    fx0, fy0, fx1, fy1 = face.bbox
    fw, fh = fx1 - fx0, fy1 - fy0
    fbox = [int(fx0 - fw * 0.15), int(fy0 - fh * 0.35), int(fw * 1.3), int(fh * 1.5)]
    ubox = [int(fx0 - fw * 0.9), int(fy0 - fh * 0.6), int(fw * 2.8), int(fh * 3.0)]
    pose_sheet(out / "face.png", fbox, FACE, 720, 3)
    pose_sheet(out / "angles.png", ubox, ANGLES, 600, 3)
    if not a.no_clips:
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for clip in CLIPS:
                d = Path(tmp) / clip
                # rendered at 2048 and scaled down: psd2live's own 1024 output aliases thin lines into dots (S2 QA r4 m-4)
                p2l(["export", str(Path(a.project).resolve()), "--target", "png-sequence", "--set", f"clip={clip}", "--set", "size=2048",
                     "--set", "background=FF808080", "--output", str(d)], Path(tmp) / "log.txt")
                frames = sorted(d.glob("*.png"))
                pick = [frames[round(k * (len(frames) - 1) / 5)] for k in range(6)]
                (out / "frames").mkdir(exist_ok=True)   # 12 consecutive 1024 px frames from mid-clip (S2 QA r3 asked to see sway)
                for f in frames[max(0, len(frames) // 2 - 6):][:12]:
                    im = Image.open(f)
                    im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(out / "frames" / f"{clip}_{f.stem[-4:]}.png")
                rows += [label(Image.open(f).convert("RGB").resize((256, 384), Image.LANCZOS), f"{clip} {f.stem[-4:]}") for f in pick]
            grid(rows, 6).save(out / "clips.png")
    print(out)


if __name__ == "__main__":
    main()
