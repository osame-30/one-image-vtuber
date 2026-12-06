"""Compare rig-setting variants side by side (one row per variant) on a scratch MCP server.

Each variant reopens <project> (unbaked, modifier stack intact), applies its changes, and renders the same poses.
usage (from the repo root, a scratch server on P2L_MCP_PORT, not the one the artists render from):
  P2L_MCP_PORT=24003 python harness/tools/p2l_variants.py <project> <out.png> --box L T W H --tile 400 \
      --variant "base:" --variant "no outline:off=mouth.outline" --variant "inside 0:set=mouth/fitted.values.inside=0" \
      "rest:" "U:ParamU=1" ...
A variant is "label:" + ";"-joined changes: off=<type>, on=<type>, set=<type>.<config path>=<number>,
add=<type> (a catalog modifier missing from the preset, e.g. face.depth-turn; needs a face/fitted stack).
"""
import argparse, sys, uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1]))
from PIL import Image
from p2l_mcp import Client
from p2l_review import pose_sheet
from render_review import label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project"); ap.add_argument("out"); ap.add_argument("poses", nargs="+")
    ap.add_argument("--box", nargs=4, type=int, required=True)
    ap.add_argument("--tile", type=int, default=400)
    ap.add_argument("--variant", action="append", required=True)
    a = ap.parse_args()
    c = Client()

    def call(op, req):
        ov = c.call("workspace_overview", {"request": {}})["data"]
        d = c.call("workspace_call", {"operation": op, "wait_ms": 30000, "request": {
            "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"), **req}})["data"]
        while d.get("terminal") is False:
            d = c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
        if d.get("status", "completed") != "completed":
            raise RuntimeError(f"{op}: {str(d)[:600]}")

    rows = []
    for v in a.variant:
        name, changes = v.split(":", 1)
        call("project_open", {"path": str(Path(a.project).resolve()), "discard_unsaved": True})
        stack = c.call("workspace_call", {"operation": "modifier_stack", "request": {}})["data"]["entries"]
        for ch in filter(None, changes.split(";")):
            kind, arg = ch.split("=", 1)
            if kind == "add":   # add=<type>: a catalog modifier that is not in the preset, wired to the scaffold and face
                ids = {m["type"]: m["id"] for m in stack}
                face = next(m for m in stack if m["type"] == "face/fitted")
                call("modifier_add", {"type": arg, "targets": face["targets"], "config": {"scaffold": ids["rig.scaffold"],
                                                              "dependencies": {"face/legacy": ids["face/fitted"]}}})
            elif kind in ("off", "on"):
                for m in [m for m in stack if m["type"] == arg]:
                    call("modifier_enable", {"id": m["id"], "enabled": kind == "on"})
            else:   # set=<type>.<path.to.key>=<value>
                path, value = arg.rsplit("=", 1)
                m = max((m for m in stack if path.startswith(m["type"] + ".")), key=lambda m: len(m["type"]))   # types contain dots
                keys = path[len(m["type"]) + 1:].split(".")
                node = m["config"]
                for k in keys[:-1]:
                    node = node.setdefault(k, {})
                node[keys[-1]] = float(value)
                call("modifier_update", {"id": m["id"], "type": m["type"], "config": m["config"]})
            stack = c.call("workspace_call", {"operation": "modifier_stack", "request": {}})["data"]["entries"]
        tmp = Path(a.out).with_suffix(f".{len(rows)}.png")
        pose_sheet(tmp, a.box, [p.split(":", 1) for p in a.poses], a.tile, len(a.poses))
        row = Image.open(tmp)
        rows.append(label(row, name + "   |   " + " / ".join(p.split(":", 1)[0] for p in a.poses)))
        tmp.unlink()
    out = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        out.paste(r, (0, y)); y += r.height
    out.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
