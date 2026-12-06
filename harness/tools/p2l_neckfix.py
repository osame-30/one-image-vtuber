"""Bake the neck-roll fix into a psd2live project.

Opens <in> in its own psd2live MCP server, applies the whole modifier stack (bakes the shapes), sets the post-bake fixes
below (upright head, choker, mouth masks and order, expressions), saves <out> and stops that server.
(psd2live 3.8.0's NeckAlgorithm turned the neck opposite to the head; p2l_build switches face.neck off, so the stock app
is used. P2L_NECKFIX_EXE points at another build if you have one.)

usage (from the repo root): python harness/tools/p2l_neckfix.py work/s2/model.psd2live work/s2/model_baked.psd2live
Baked projects can't be re-tuned: change settings in p2l_build, rebuild, bake again.
"""
import os, subprocess, sys, time, uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from p2l_mcp import Client, ROOT
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # split lip names (上唇线) are not in cp932

EXE = Path(os.environ.get("P2L_NECKFIX_EXE", ROOT / "psd2live/app/PSD2Live.exe"))   # stock app: face.neck is off (p2l_build)
PORT = 24002
# Clipping set after the bake (mesh name -> mask mesh names). psd2live's mouth/fitted gives TONGUE/TOOTH meshes an empty mask
# list and drops their PSD clipping, so they spilled past the lips at U/O and open .15-.5 (S2 QA r3 B-1, 2026-11-18). On the
# live stack the edit is regenerated away; once the stack is applied it stays.
MASKS = {"舌": ["口腔"], "上牙": ["口腔"], "下牙": ["口腔"]}
# Mouth draw order, back to front, as in the PSD. psd2live put 口腔底 and 上牙 over the lip lines and 口腔底 over the tongue
# (250 口腔, 260 舌, 270 mouth, 280 口腔底, 290 上牙), hiding the tongue and half of each line; their slots are reused in this order.
MOUTH_ORDER = ["口腔", "口腔底", "下牙", "舌", "上牙", "mouth", "下唇线", "上唇线", "mouth close"]   # merged or split lips (3.8.4 split-close)
# Expression entries replaced (or added) after the bake, per S2 QA r4b (2026-11-18): the brows sit under the bangs, so
# BrowAngle mostly lowers the upper lids and angry (Angle -0.8, Squint .1, Open x.9) read as sleepy; shy's full blush
# (Cheek 1) stood out from the skin. Values are the judge's.
EXPRESSIONS = {
    "angry": {"ParamEyeLOpen": ("MULTIPLY", 1.0), "ParamEyeROpen": ("MULTIPLY", 1.0), "ParamBrowLY": ("ADD", -0.3),
              "ParamBrowRY": ("ADD", -0.3), "ParamBrowLAngle": ("ADD", -0.4), "ParamBrowRAngle": ("ADD", -0.4),
              "ParamEyeLSquint": ("ADD", 0.0), "ParamEyeRSquint": ("ADD", 0.0)},
    "shy": {"ParamCheek": ("OVERWRITE", 0.4)},
}
# The choker sits on the body warp, so it stayed level while the bent neck and the head tilted over it (owner, S3 VTS test
# 2026-11-19). It now turns with the head at ParamAngleZ +-30 and slides with the bent neck, which at the choker rows moves
# about -18 px (Z+30) / +14 px (Z-30) (measured on the neck layers alone). Only the choker: keys on the neck meshes replace
# the bend psd2live computes for them. 5 deg without the slide left its ends past the neck edge at Z-30.
CHOKER_TILT = 3.0
CHOKER_SLIDE = {30: -18.0, -30: 14.0}   # canvas px at the key
# The source art tilts the head ~6 deg (eye line). The owner wants an upright head and neck at rest with the body as drawn:
# ParamAngleZ +1 turns the head ~1 deg, so its default becomes this. p2l_vts_fix shifts the VTS mapping to match.
HEAD_Z_REST = 6.0


def main():
    src, dst = (Path(p).resolve() for p in sys.argv[1:3])
    token = (ROOT / "work/s2/.mcp_token").read_text().strip()
    srv = subprocess.Popen([str(EXE), "mcp", "--port", str(PORT), "--token", token, "--store", str(ROOT / "work/s2/mcp_store_neckfix"),
                            "--profile", "core"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                c = Client(f"http://127.0.0.1:{PORT}/mcp")
                break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("psd2live MCP server did not start")

        def call(op, req):
            ov = c.call("workspace_overview", {"request": {}})["data"]
            r = c.call("workspace_call", {"operation": op, "wait_ms": 30000, "request": {
                "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"), **req}})   # null while no project is open
            d = r["data"]
            while d.get("terminal") is False:
                d = c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
            if d.get("status") != "completed":
                raise RuntimeError(f"{op}: {d}")
            return d

        call("project_open", {"path": str(src), "discard_unsaved": True})
        last = c.call("workspace_call", {"operation": "modifier_stack", "request": {}})["data"]["entries"][-1]["id"]
        call("modifier_apply", {"id": last})
        meshes, n = {}, 0
        while n is not None:   # paged
            d = c.call("workspace_inspect", {"request": {"scope": "objects", "offset": n}})["data"]
            meshes.update({o["name"]: o["target"].split(":", 1)[1] for o in d["items"] if o.get("target", "").startswith("mesh:")})
            n = d.get("next")
        edits = [{"action": "static", "kind": "mesh", "id": meshes[k], "masked_by": [meshes[m] for m in v]}
                 for k, v in MASKS.items() if k in meshes]
        order = [k for k in MOUTH_ORDER if k in meshes]
        slots = sorted(c.call("workspace_inspect", {"request": {"scope": "objects", "target": "mesh:" + meshes[k]}})
                       ["data"]["static"]["draw_order"] for k in order)
        edits += [{"action": "static", "kind": "mesh", "id": meshes[k], "draw_order": int(s)} for k, s in zip(order, slots)]
        if edits:   # a document op: no background job, so no wait_ms
            ov = c.call("workspace_overview", {"request": {}})["data"]
            c.call("workspace_call", {"operation": "rig_edit_structure", "request": {"state": ov["state"], "edits": edits}})
            print("masks:", {k: v for k, v in MASKS.items() if k in meshes}, "mouth order:", dict(zip(order, slots)))
        for eid, change in EXPRESSIONS.items():
            entries = {x["parameter"]: x for x in c.call("expression", {"op": "get", "request": {"id": eid}})["data"]["expression"]["entries"]}
            entries.update({p: {"parameter": p, "blend": b, "value": v} for p, (b, v) in change.items()})
            ov = c.call("workspace_overview", {"request": {}})["data"]
            c.call("expression", {"op": "set_entries", "request": {"state": ov["state"], "id": eid, "entries": list(entries.values())}})
            got = {x["parameter"]: (x["blend"], x["value"]) for x in
                   c.call("expression", {"op": "get", "request": {"id": eid}})["data"]["expression"]["entries"]}
            assert all(got.get(p) == bv for p, bv in change.items()), f"{eid}: {got}"
            print("expression", eid, change)
        choker = next(f"mesh:{m}" for k, m in meshes.items() if k == "neckwear choker")
        width = 391.0   # choker layer width in canvas px (877..1268); rig_deform units are the target's normalized bounds
        ov = c.call("workspace_overview", {"request": {}})["data"]
        d = c.call("author_axis", {"request": {"state": ov["state"], "summary": "choker follows head Z", "parameter": {"id": "ParamAngleZ"},
                                               "shapes": [{"target": choker, "value": v, "operations": [
                                                   {"type": "rotate", "degrees": s * CHOKER_TILT, "pivot": [0.5, 0.5]},
                                                   {"type": "translate", "delta": [CHOKER_SLIDE[v] / width, 0.0]}]}
                                                   for v, s in ((30, 1), (-30, -1))]}})["data"]
        while d.get("terminal") is False:
            d = c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
        assert d.get("status") == "completed", d
        print("choker tilt", CHOKER_TILT, "slide", CHOKER_SLIDE)
        ov = c.call("workspace_overview", {"request": {}})["data"]   # after author_axis, which seeds its neutral key at the default
        c.call("workspace_call", {"operation": "parameter_update", "request": {
            "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"),
            "parameter_id": "ParamAngleZ", "default": HEAD_Z_REST}})
        print("ParamAngleZ default", HEAD_Z_REST)
        call("project_save_as", {"path": str(dst)})
        print("baked", dst)
    finally:
        subprocess.run(["taskkill", "/PID", str(srv.pid), "/T", "/F"], capture_output=True)   # only our own server tree


if __name__ == "__main__":
    main()
