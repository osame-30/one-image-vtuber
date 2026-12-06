"""Full rebuild for S3: materials -> psd2live rig -> bake -> post-bake 3D fits -> VTube Studio export.

Post-bake edits live only in the baked project, so every rebuild must replay them in this order (each measures the rig
it gets, so they re-solve rather than replay stored numbers):
  p2l_neckfix (upright head, choker, mouth masks, expressions) -> glasses_fit (glasses) -> glasses_fit (nose)
  -> 3D head proxy for the ears (work/s3/ear3d: extract the rest pose, render it in Blender, measure) -> glasses_fit (ears)
  -> neck_fit -> temple_fit (needs the fitted hinges and ears) -> save -> mouth_trace -> voice_mouth -> mouth_inside -> p2l_vts_fix --export (voice only).
usage (from the repo root, psd2live MCP server on 23999, python):
  python harness/tools/s3_rebuild.py            # then: python harness/tools/vts_pose.py deploy work/s3/vts (system python)
  python harness/tools/s3_rebuild.py --from p2l_neckfix   # resume at the first step whose text contains this: re-bakes
                                                            # from model.psd2live (--from open would reuse a FITTED baked file)
                                                            # never resume after the bake (e.g. --from ear_keys): neck_fit
                                                            # can't run twice (KEY_INCOMPLETE once its X/Y keys exist)
"""
import os, subprocess, sys, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # the console is cp932
PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ("harness", "harness/tools"))}
TAG = os.environ.get("P2L_TAG", "")   # e.g. _384: build a trial beside the live model (work/s2/model_baked_384, work/s3/vts_384)
MODEL, BAKED, VTS = f"work/s2/model{TAG}.psd2live", f"work/s2/model_baked{TAG}.psd2live", f"work/s3/vts{TAG}"
BLENDER = os.environ.get("BLENDER", "blender")   # Blender 4.x/5.x; full path if it is not on PATH
S3D = "skills/live2d-3d-reference/scripts"
E3 = str(ROOT / "work/s3/ear3d")
STEPS = [
    ["examples/s1_material/91_merge_head.py"],
    ["examples/s1_material/92_merge_full.py"],
    ["harness/tools/p2l_export.py", "--out", f"work/s2/p2l_input{TAG}"],   # P2L_FANG=1 in the env: the fang variant
    ["harness/tools/p2l_build.py", f"work/s2/p2l_input{TAG}/model_p2l.psd", MODEL],
    ["harness/tools/p2l_neckfix.py", MODEL, BAKED],
    "open",
    ["harness/tools/glasses_fit.py", "solve", "work/s3/glasses/keys.jsonl", "--iters", "6", "--unit", "glasses"],
    ["harness/tools/glasses_fit.py", "solve", "work/s3/glasses/nose_keys.jsonl", "--iters", "4", "--unit", "nose"],
    [f"{S3D}/extract_rest.py"],
    [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(ROOT / S3D / "head3d.py"), "--", E3, f"{E3}/r_grid", f"{E3}/poses_grid.json"],
    [f"{S3D}/measure3d.py", "work/s3/ear3d/r_grid", "work/s3/ear3d/poses_grid.json", "work/s3/ear3d/targets.json"],
    ["harness/tools/glasses_fit.py", "solve", "work/s3/glasses/ear_keys.jsonl", "--iters", "4", "--unit", "ears"],
    ["harness/tools/neck_fit.py"],
    ["harness/tools/temple_fit.py", "--save", BAKED],
    ["harness/tools/mouth_trace.py", BAKED],   # the PixAI mouth's opening, lines kept whole (11-27; replaces mouth_seam_fit)
    ["harness/tools/voice_mouth.py", BAKED, BAKED],   # voice-only vowels: one nested warp each, keyed on the opening (11-29)
    ["harness/tools/mouth_inside.py", BAKED, BAKED, "--nohooks"],   # the inside painted on the mask, lines without hooks (11-29)
    ["harness/tools/p2l_vts_fix.py", VTS, "--export", BAKED],
]


def open_baked():
    sys.path.insert(0, str(ROOT / "harness/tools"))
    from p2l_mcp import Client
    c = Client(); ov = c.call("workspace_overview", {"request": {}})["data"]
    d = c.call("workspace_call", {"operation": "project_open", "wait_ms": 30000, "request": {
        "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"),
        "path": str((ROOT / BAKED).resolve()), "discard_unsaved": True}})["data"]
    while d.get("terminal") is False:
        d = c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
    assert d.get("status") == "completed", d


start = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else None
if start:
    STEPS = STEPS[next(i for i, st in enumerate(STEPS) if start in (st if isinstance(st, str) else " ".join(st))):]
for step in STEPS:
    t = time.time()
    if step == "open":
        open_baked(); print("opened", BAKED, flush=True); continue
    r = subprocess.run(step if step[0] == BLENDER else [PY, *step], cwd=ROOT, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and not l.startswith("  ")][-3:]
    print(f"[{time.time() - t:5.0f}s] {' '.join(Path(a).name if i == 0 else a for i, a in enumerate(step[:2]))}: " + " | ".join(tail)[:600], flush=True)
    if r.returncode:
        sys.exit(f"failed: {step}")
print("rebuild done")
