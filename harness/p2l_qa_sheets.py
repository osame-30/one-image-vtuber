"""Close-up sheets for an S2 judge who can't call psd2live (read-only sandbox): renders every check below from the project
loaded in the MCP server, plus face/angles/clips, into harness/review/model_p2l/<out>/ with an index.md.

usage (from the repo root, model_baked loaded in the server):
  uv run --quiet --no-project --python 3.11 --with psd-tools --with pillow --with numpy python harness/p2l_qa_sheets.py r3
"""
import shutil, subprocess, sys
from pathlib import Path

from p2l_review import pose_sheet, Client, ROOT

Z = [f"Z{z:+}:ParamAngleZ={z}" for z in (-30, -15, -8, 8, 15, 30)]
SHEETS = [   # name, what to look at, box (L T W H), tile, cols, poses
    ("neck_left_collar", "B-1 collar_back behind the neck when tilting", (840, 1080, 260, 195), 400, 4,
     ["rest:", "Z-8:ParamAngleZ=-8", "Z-15:ParamAngleZ=-15", "X30 Z-30:ParamAngleX=30,ParamAngleZ=-30"]),
    ("neck_lookup", "M-1 chin shadow when looking up", (780, 1000, 620, 465), 450, 3,
     ["rest:", "Y+15:ParamAngleY=15", "Y+30:ParamAngleY=30", "X+30 Y+30:ParamAngleX=30,ParamAngleY=30",
      "X-30 Y+30:ParamAngleX=-30,ParamAngleY=30", "XYZ+30:ParamAngleX=30,ParamAngleY=30,ParamAngleZ=30"]),
    ("neck_tilt", "neck bend, choker sync, m-6 right edge", (760, 950, 700, 600), 450, 3, ["rest:"] + Z),
    ("neck_tilt_body", "head + body tilt together (r3 request)", (760, 950, 700, 600), 800, 2,
     ["Z+15 bZ+5:ParamAngleZ=15,ParamBodyAngleZ=5", "Z-15 bZ-5:ParamAngleZ=-15,ParamBodyAngleZ=-5"]),
    ("neck_right_collar", "m-5 neck right edge into collar_R", (1210, 1180, 150, 200), 640, 4,
     ["Z-30:ParamAngleZ=-30", "Z-15:ParamAngleZ=-15", "Z+15:ParamAngleZ=15", "Z+30:ParamAngleZ=30"]),
    ("mouth", "B-2/M-3 mouth shapes", (930, 1000, 260, 150), 400, 4,
     ["rest:", "open .15:ParamMouthOpenY=0.15", "open .3:ParamMouthOpenY=0.3", "open .5:ParamMouthOpenY=0.5",
      "open 1:ParamMouthOpenY=1", "A:ParamA=1", "I:ParamI=1", "U:ParamU=1", "E:ParamE=1", "O:ParamO=1",
      "form-1:ParamMouthForm=-1", "form+1 open .6:ParamMouthOpenY=0.6,ParamMouthForm=1"]),
    ("glasses", "B-2 glasses, m-2 overlay frame, M-2 bangs", (640, 560, 800, 520), 600, 3,
     ["rest:", "Y-15:ParamAngleY=-15", "Y-30:ParamAngleY=-30", "Y+30:ParamAngleY=30", "X+15:ParamAngleX=15",
      "X+30:ParamAngleX=30", "X-30:ParamAngleX=-30", "X-30 Y-30:ParamAngleX=-30,ParamAngleY=-30", "Z+30:ParamAngleZ=30"]),
    ("bangs_bridge", "M-2 bangs near the bridge", (880, 640, 400, 300), 520, 4,
     ["rest:", "Y-15:ParamAngleY=-15", "Y+30:ParamAngleY=30", "X+30:ParamAngleX=30"]),
    ("brow_gap", "m-3 bangs gap edge", (820, 620, 160, 110), 400, 4,
     ["rest:", "brow Y-1:ParamBrowLY=-1,ParamBrowRY=-1", "eye smile:ParamEyeLSmile=1,ParamEyeRSmile=1",
      "eyes 0:ParamEyeLOpen=0,ParamEyeROpen=0"]),
    ("head_turn", "m-1 stray dot, m-4 far ear, m-5 back hair", (450, 150, 1250, 1150), 500, 3,
     ["X+30:ParamAngleX=30", "X+30 Y+30:ParamAngleX=30,ParamAngleY=30", "X-30:ParamAngleX=-30",
      "Y-30:ParamAngleY=-30", "X+30 Y-30:ParamAngleX=30,ParamAngleY=-30", "XYZ+30:ParamAngleX=30,ParamAngleY=30,ParamAngleZ=30"]),
    ("shoulders_R", "M-4 sleeves (screen right)", (1150, 1250, 800, 900), 400, 5,
     ["rest:", "bX+10:ParamBodyAngleX=10", "bX-10:ParamBodyAngleX=-10", "bZ+10:ParamBodyAngleZ=10", "bZ-10:ParamBodyAngleZ=-10"]),
    ("shoulders_L", "M-4 sleeves (screen left)", (150, 1250, 800, 900), 400, 5,
     ["rest:", "bX+10:ParamBodyAngleX=10", "bX-10:ParamBodyAngleX=-10", "bZ+10:ParamBodyAngleZ=10", "bZ-10:ParamBodyAngleZ=-10"]),
    ("eyes", "blink stages, wink, smile", (760, 640, 560, 300), 450, 3,
     ["rest:", "eyes .75:ParamEyeLOpen=0.75,ParamEyeROpen=0.75", "eyes .5:ParamEyeLOpen=0.5,ParamEyeROpen=0.5",
      "eyes .25:ParamEyeLOpen=0.25,ParamEyeROpen=0.25", "eyes 0:ParamEyeLOpen=0,ParamEyeROpen=0",
      "wink:ParamEyeLOpen=0,ParamEyeROpen=1", "smile+closed:ParamEyeLOpen=0,ParamEyeROpen=0,ParamEyeLSmile=1,ParamEyeRSmile=1",
      "gaze X+1:ParamEyeBallX=1", "gaze Y-1:ParamEyeBallY=-1"]),
    ("brows", "brow up and angle (r4 request)", (760, 560, 600, 380), 720, 2,
     ["rest:", "brow Y+1:ParamBrowLY=1,ParamBrowRY=1", "angle+1:ParamBrowLAngle=1,ParamBrowRAngle=1",
      "angle-1:ParamBrowLAngle=-1,ParamBrowRAngle=-1"]),
    ("body", "body Y/Z, breath", (150, 300, 1800, 2700), 360, 4,
     ["rest:", "bY+10:ParamBodyAngleY=10", "bY-10:ParamBodyAngleY=-10", "breath:ParamBreath=1"]),
]


def expressions(out):
    """Each exp3 expression of the loaded model applied at full weight on the rest pose (ADD/MULTIPLY on the parameter's
    default, OVERWRITE as is, clamped to its range), rendered with physics off; returns index lines with the values used."""
    c = Client()
    params, n = {}, 0
    while n is not None:   # paged
        d = c.call("workspace_inspect", {"request": {"scope": "parameters", "offset": n}})["data"]
        params.update({p["id"]: p for p in d["items"]})
        n = d.get("next")
    poses, rows = [("rest", "")], []
    for e in c.call("expression", {"op": "list", "request": {}})["data"]["expressions"]:
        vals = {}
        for x in e["entries"]:
            p = params[x["parameter"]]
            v = {"ADD": p["default"] + x["value"], "MULTIPLY": p["default"] * x["value"]}.get(x["blend"], x["value"])
            vals[x["parameter"]] = round(min(max(v, p["min"]), p["max"]), 3)
        s = ",".join(f"{k}={v}" for k, v in vals.items())
        poses.append((e["name"], s))
        rows.append(f"  - {e['name']} (`{e['id']}`): `{s}`")
    box = (450, 150, 1250, 1150)
    pose_sheet(out / "expressions.png", box, poses, 1024, 4)
    print("expressions")
    return [f"- `expressions.png` - every expression of the model at full weight on the rest pose. box {box}. "
            "Values = the parameter's default with each entry's ADD / MULTIPLY applied, or OVERWRITE:"] + rows


def main():
    out = ROOT / "harness/review/model_p2l" / sys.argv[1]
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# S2 check sheets ({sys.argv[1]})", "", "Rendered by psd2live from work/s2/model_baked.psd2live, physics off.",
             "Each tile is labelled with its pose; the box is in PSD pixels (2048x3072).", ""]
    for name, what, box, tile, cols, poses in SHEETS:
        pose_sheet(out / f"{name}.png", box, [p.split(":", 1) for p in poses], tile, cols)
        lines.append(f"- `{name}.png` - {what}. box {box}. poses: " + "; ".join(poses))
        print(name)
    lines += expressions(out)
    review = ROOT / "harness/review/model_baked_p2l"
    subprocess.run([sys.executable, str(ROOT / "harness/p2l_review.py"), str(ROOT / "work/s2/p2l_input/model_p2l.psd"),
                    "--project", str(ROOT / "work/s2/model_baked.psd2live")], check=True)
    for f in ("face.png", "angles.png", "clips.png"):
        shutil.copy(review / f, out / f)
    shutil.copytree(review / "frames", out / "frames", dirs_exist_ok=True)
    lines += ["- `face.png` - rest / blink / mouth / gaze / eye smile (720 px tiles)",
              "- `angles.png` - head X x Y grid, Z tilt, body X (600 px tiles)",
              "- `clips.png` - frames of the generated Idle / Shake / Talk motions, physics on",
              "- `frames/<clip>_<frame>.png` - 12 consecutive 1024 px frames (rendered at 2048, halved) from the middle of Idle / Shake / Talk, physics on"]
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
