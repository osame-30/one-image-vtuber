"""PSD -> saved psd2live project with our generation settings, via the headless MCP server (see p2l_mcp.py).

usage (from the repo root, MCP server running):
  python harness/tools/p2l_build.py work/s2/p2l_input/model_p2l.psd work/s2/model.psd2live [--modifiers recommended]
then review with: harness/p2l_review.py work/s2/p2l_input/model_p2l.psd --project work/s2/model.psd2live

OFF lists modifier types switched off, per the owner's decision (brows/eyes stay under the bangs, as in the original).
Projects built from a preset use a modifier stack, so settings_update refuses preset content: toggle modifiers instead.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from p2l_mcp import Client, ROOT

OFF = {"eye.see-through", "brow.see-through",
       "simulation",   # cloth sim targeted only the chick, so it slid on the sweater (S2 QA M-2, 2026-11-16)
       "body.bust",    # male character; bounced the chick (S2 QA m-3)
       "mouth.outline",   # drew a straight closed-mouth line through U/O past both corners (S2 QA B-2, isolated 11-17)
       # face.neck bends the neck for ParamAngleZ as a blend shape. The Cubism 5.0 export (VTube Studio) has no blend
       # shapes: in VTS the neck did not bend at all, carried a fixed counter-clockwise lean in its top, and ignored edits
       # made to its rest key (Cubism Core read of the moc3, 11-22). neck_fit.neck_roll keys the same bend instead.
       "face.neck",
       # mouth.capture (ARKit-style PuckerWiden/Shrug/Corner/Funnel/PressLipOpen/MouthX...): nothing drives them since
       # 11-27 (no resting pucker; vowels are traced onto the PixAI drawings), and the geometry gate refused every
       # traced vowel over their extreme mixes (PuckerWiden -1 + Corner -1 + MouthX -1 + Press -1).
       "mouth.capture",
       "mouth.tongue"}   # needs mouth.capture (the bake failed without it): no tongue-out until capture comes back
TUNE = {"hair": {"tuning": {"backHairTurn": 1.2}},   # 1.8 showed the back hair as a flat slab at X+30 (S2 QA M-3)
        "face/fitted": {"tuning": {"earFade": 0.0},   # 48 left the far ear as a pale see-through blob at X+30 (S2 QA m-4)
                        # the owner found the nose and glasses barely turning in VTS (S3, 2026-11-19): turn 45 -> 70,
                        # accessory (glasses follow) 0 -> 100. 90/150 tore the jaw edge.
                        "values": {"turn": 70.0, "accessory": 100.0}},
        "mouth/fitted": {"values": {"early": 60.0}}}  # 35 let the cavity sag below the lower line at open .3-.5 (S2 QA M-3; work/s2/mouthvar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("psd")
    ap.add_argument("project")
    ap.add_argument("--modifiers", default="recommended")
    ap.add_argument("--off", action="append", default=[], help="extra modifier type to switch off (repeatable)")
    ap.add_argument("--set", action="append", default=[], help="extra tuning <type>.<section>.<key>=<number>, e.g. mouth/fitted.values.inside=0")
    a = ap.parse_args()
    off = OFF | set(a.off)
    tune = json.loads(json.dumps(TUNE))
    for s in a.set:   # modifier types contain dots (mouth.interior-depth), the config path is the last two parts
        path, value = s.rsplit("=", 1)
        mtype, section, key = path.rsplit(".", 2)
        tune.setdefault(mtype, {}).setdefault(section, {})[key] = float(value)
    c = Client()
    state = c.call("workspace_overview", {"request": {}})["data"]["state"]

    def op(name, request, tries=300):
        nonlocal state
        res = c.call("workspace_call", {"operation": name, "request": {"state": state, **request}, "wait_ms": 30000})
        if not res.get("ok"):
            raise RuntimeError(json.dumps(res, ensure_ascii=False)[:1500])
        data = res["data"]
        while isinstance(data, dict) and data.get("terminal") is False and tries:   # background job still running
            tries -= 1
            data = c.call("job", {"op": "wait", "request": {"id": data["id"], "timeout_ms": 30000}})["data"]
        if isinstance(data, dict) and data.get("status") in ("failed", "cancelled"):
            raise RuntimeError(json.dumps(data, ensure_ascii=False)[:1500])
        state = c.call("workspace_overview", {"request": {}})["data"]["state"]
        return data

    t = time.time()
    op("project_import_psd", {"path": str(Path(a.psd).resolve()), "modifiers": a.modifiers, "discard_unsaved": True})
    print(f"imported {time.time() - t:.0f}s")
    stack = c.call("workspace_call", {"operation": "modifier_stack", "request": {}})["data"]["entries"]
    for m in stack:
        if m["type"] in off and m["enabled"]:
            op("modifier_enable", {"id": m["id"], "enabled": False})
            print("off:", m["type"], m["id"])
    assert {m["type"] for m in stack} >= off | set(tune), "a modifier in OFF/TUNE is not in the stack (renamed upstream?)"
    for m in stack:
        if m["type"] in tune:
            cfg = m["config"]
            for key, sub in tune[m["type"]].items():
                cfg[key] = {**cfg.get(key, {}), **sub}
            op("modifier_update", {"id": m["id"], "type": m["type"], "config": cfg})
            print("tuned:", m["type"], tune[m["type"]])
    print(f"modifiers {time.time() - t:.0f}s")
    op("project_save_as", {"path": str(Path(a.project).resolve())})
    print(f"saved {Path(a.project).resolve()} {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
