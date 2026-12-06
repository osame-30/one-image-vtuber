"""Minimal client for psd2live's headless MCP server (Streamable HTTP + Bearer).

start the server (from the repo root):  psd2live/app/PSD2Live.exe mcp --port 23999 --token <T> --store work/s2/mcp_store --profile core
token is read from work/s2/.mcp_token.

  python harness/tools/p2l_mcp.py list                      # tool names
  python harness/tools/p2l_mcp.py <tool> '<json args>'      # one call, prints the result
"""
import json, os, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Client:
    def __init__(self, url=None, token=None):
        url = url or f"http://127.0.0.1:{os.environ.get('P2L_MCP_PORT', '23999')}/mcp"   # second server: another port
        self.url, self.sid, self.n = url, None, 0
        self.token = token or (ROOT / "work/s2/.mcp_token").read_text().strip()
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "harness", "version": "1"}})
        self.rpc("notifications/initialized", None, notify=True)

    def rpc(self, method, params, notify=False):
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self.n += 1
            body["id"] = self.n
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Authorization": f"Bearer {self.token}"}
        if self.sid:
            h["Mcp-Session-Id"] = self.sid
        with urllib.request.urlopen(urllib.request.Request(self.url, json.dumps(body).encode(), h), timeout=600) as r:
            self.sid = r.headers.get("Mcp-Session-Id") or self.sid
            text = r.read().decode("utf-8")
        if notify or not text.strip():
            return None
        if "text/event-stream" in (r.headers.get("Content-Type") or ""):   # last "data:" line holds the response
            text = [l[5:] for l in text.splitlines() if l.startswith("data:")][-1]
        msg = json.loads(text)
        if "error" in msg:
            raise RuntimeError(msg["error"])
        return msg["result"]

    def call(self, tool, args=None):
        res = self.rpc("tools/call", {"name": tool, "arguments": args or {}})
        if res.get("isError"):
            raise RuntimeError(json.dumps(res.get("content"), ensure_ascii=False)[:2000])
        return res.get("structuredContent") or res.get("content")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = Client()
    if sys.argv[1] == "list":
        print("\n".join(t["name"] for t in c.rpc("tools/list", {})["tools"]))
    else:
        print(json.dumps(c.call(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}), ensure_ascii=False, indent=1)[:20000])
