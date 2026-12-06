"""psd2live の MCP につなぐ。GUI（設定 → MCP、ポート 23871）でも、ヘッドレスの `PSD2Live.exe mcp` でも同じ。
ツールセットは「フル」（操作ごとに 1 つのツール）でも「コンパクト」（workspace_call 経由）でも動く。"""
import base64, io, json, sys, uuid
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness/tools"))
from p2l_mcp import Client  # noqa: E402  (the small Streamable-HTTP client from the original work)


class P2LError(RuntimeError):
    pass


class P2L:
    def __init__(self, port, token):
        self.c = Client(url=f"http://127.0.0.1:{port}/mcp", token=token)
        self.tools = {t["name"] for t in self.c.rpc("tools/list", {})["tools"]}
        self._fields = {}

    def _rpc(self, op, req):
        if op in self.tools:
            name, args = op, {"request": req}
        else:   # compact tool set: everything else goes through workspace_call
            name, args = "workspace_call", {"operation": op, "request": req}   # jobs: call() waits
        res = self.c.rpc("tools/call", {"name": name, "arguments": args})
        sc = res.get("structuredContent") or {}
        if res.get("isError") or sc.get("ok") is False:
            raise P2LError(f"{op}: " + json.dumps(sc.get("error") or res.get("content"), ensure_ascii=False)[:800])
        return res, sc

    def call(self, op, req=None):
        """One operation; returns its data. A job is waited for and returned finished."""
        d = self._rpc(op, req or {})[1].get("data")
        while isinstance(d, dict) and d.get("terminal") is False:
            d = self.call("job_wait", {"id": d["id"], "timeout_ms": 30000})
        if isinstance(d, dict) and d.get("status") in ("failed", "cancelled"):
            raise P2LError(f"{op}: " + json.dumps(d.get("error") or d.get("message"), ensure_ascii=False)[:800])
        return d

    def edit(self, op, req):
        """A change to the project. Adds state / project_id / request_id where the operation takes them."""
        if op not in self._fields:
            schema = self.call("workspace_get_operation", {"id": op})["request_schema"]
            self._fields[op] = set(schema.get("properties", {}))
        ins = self.inspect()
        auto = {"state": ins["state"], "project_id": ins.get("project_id"), "request_id": str(uuid.uuid4())}
        d = self.call(op, {**{k: v for k, v in auto.items() if k in self._fields[op]}, **req})
        return d.get("result", d) if isinstance(d, dict) else d

    def inspect(self, **req):
        return self.call("workspace_inspect", req)

    def _pages(self, **req):
        out, n = [], 0
        while n is not None:
            d = self.inspect(offset=n, **req)
            out += d["items"]
            n = d.get("next")
        return out

    def layers(self):
        return self._pages(scope="layers")

    def objects(self):
        return self._pages(scope="objects")

    def mesh_of(self, layer_id):
        return next(o["target"] for o in self.objects() if o.get("layerId") == layer_id and o["target"].startswith("mesh:"))

    def image(self, op, req):
        res, _ = self._rpc(op, req)
        b = next((x["data"] for x in res.get("content", []) if x.get("type") == "image"), None)
        if b is None:
            raise P2LError(f"{op}: no image in the result")
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(b))).convert("RGBA"))

    def render(self, rect, ids, params=None, edge=1024):
        """The model at a pose: layers `ids` only, canvas rect (left, top, width, height), long edge `edge` px."""
        l, t, w, h = rect
        return self.image("view_render_model", {
            "viewport": {"mode": "canvas_rect", "left": l, "top": t, "width": w, "height": h},
            "include_layer_ids": ids, "parameters": params or {}, "target_long_edge": int(min(4096, max(128, edge)))})

    def sheet(self, rect, ids, poses):
        """Up to 9 poses on one image, 3 columns, labelled A, B, C ... by psd2live."""
        l, t, w, h = rect
        return self.image("view_render_poses", {
            "viewport": {"mode": "canvas_rect", "left": l, "top": t, "width": w, "height": h},
            "include_layer_ids": ids, "poses": poses, "columns": 3, "target_long_edge": 2400})
