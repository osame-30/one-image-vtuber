"""Open the mouth from the drawn closed line (S3, 2026-11-25).

psd2live 3.8.4 --mouth split-close cross-fades `mouth close` (opaque at open 0) into the open-mouth set (上唇线/下唇线/口腔/
口腔底/上牙/舌, opaque from open 0.05), but closes that set ~14 px BELOW the closed line and ~20 px narrower (its seam is the
middle of the drawn open mouth, which hangs below the line; psd2live issue #72 "lips close on the closed line" is not in yet).
In between both show: the owner saw two mouths in VTS (iPhone jawOpen idles at 0.03-0.06 -> ParamMouthOpenY 0-0.14).

The open-0 key cannot be moved: psd2live takes every blend shape (PuckerWiden, vowels, corners...) as a difference from
the default key, so moving it shifts all other shapes the other way (measured: key 0 up 8 px -> open .05-.5 down 3 px at
the VTS rest PuckerWiden -.5, 9 px with ParamA 1; the geometry gate refused it). Instead a key at open KEY_IN is added:
  open 0 .. KEY_IN : the open set stays transparent (it travels up from psd2live's seam), the closed line alone shows
  open KEY_IN      : the lips' seam on the closed line, same width and centre   } cross-fade from KEY_IN to 0.05,
  open 0.05        : the upper lip line on the closed line (the jaw drops, the     } both on the same line
                     upper lip stays), width halfway to open 0.25
Closed loop, rendered at the VTS rest PuckerWiden, for every MouthForm key at the default PressLipOpen (nothing drives it).

Each pass runs in its own psd2live server (port PORT), saved and killed after: the server's heap never comes back, and the
geometry gate samples every combination of the mouth's ~15 blend shapes on each deform (one call with 40 changes ran out
of Java heap; ~70 single changes reached 7.7 GB of the 8 GB default and then failed with HTTP 500).
usage (from the repo root): python harness/tools/mouth_seam_fit.py <src.psd2live> <dst.psd2live>   (src may be dst)
"""
import base64, io, itertools, os, subprocess, sys, time, uuid
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]   # harness/tools, harness (p2l_review)
from p2l_mcp import Client, ROOT
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXE = Path(os.environ.get("P2L_EXE", ROOT / "psd2live/app/PSD2Live.exe"))
PORT = 24003
BOX = (900, 960, 400, 200)
OPEN_SET = ("上唇线", "下唇线", "口腔", "口腔底", "上牙", "舌")
CLOSED = "mouth close"
REST = {"ParamMouthPuckerWiden": 0.0}   # VTS rest (no resting pucker since 11-27)
KEY_IN = 0.01
UPPER_ABOVE = 1.0   # px the upper lip line sits above the closed line's centre at open 0.05
TOL = 1.5           # px
F, O, P = "ParamMouthForm", "ParamMouthOpenY", "ParamMouthPressLipOpen"
g = None            # glasses_fit: imported once a server is up (it makes its client at import)


def session(src, dst, work):
    global g
    token = (ROOT / "work/s2/.mcp_token").read_text().strip()
    srv = subprocess.Popen([str(EXE), "mcp", "--port", str(PORT), "--token", token, "--store", str(ROOT / "work/s2/mcp_store_seam"),
                            "--profile", "core"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)   # 5-6 GB, CPU-heavy: keep the PC usable (owner 11-26)
    try:
        for _ in range(90):
            try:
                c = Client(f"http://127.0.0.1:{PORT}/mcp")
                break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("MCP server did not start")
        os.environ["P2L_MCP_PORT"] = str(PORT)
        if g is None:
            import glasses_fit
            g = glasses_fit
        g.c = c
        pid = None
        for attempt in range(4):   # a server killed mid-session leaves its project in the store: the next one restores
            ov = c.call("workspace_overview", {"request": {}})["data"]   # it a moment after start, so open names it
            d = c.call("workspace_call", {"operation": "project_open", "wait_ms": 30000, "request": {
                "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": pid or ov.get("project_id"),
                "path": str(Path(src).resolve()), "discard_unsaved": True}})["data"]
            while d.get("terminal") is False:
                d = c.call("job", {"op": "wait", "request": {"id": d["id"], "timeout_ms": 30000}})["data"]
            if d.get("status", "completed") == "completed":
                break
            err = d.get("error") or {}
            if err.get("code") != "project_conflict" or attempt == 3:
                raise AssertionError(str(d)[:500])
            pid = err.get("actual_project")
            time.sleep(3)
        out = work(Rig())
        g.save(dst)
        return out
    finally:
        subprocess.run(["taskkill", "/PID", str(srv.pid), "/T", "/F"], capture_output=True)   # only our own server tree


class Rig:
    """The mouth meshes of the loaded project."""

    def __init__(self):
        self.L = g.layer_ids()
        self.layer = {}   # mesh target -> layer (two 舌 meshes: the tongue and psd2live's tongue-out copy)
        for name in OPEN_SET + (CLOSED,):
            for o in g.c.call("workspace_inspect", {"request": {"scope": "objects", "query": name, "limit": 64}})["data"]["items"]:
                if o["name"] == name and o["target"].startswith("mesh:"):
                    self.layer[o["target"]] = o["layerId"]
        self.closed = next(t for t in self.layer if self.layer[t] == self.L[CLOSED])
        self.lip = next(t for t in self.layer if self.layer[t] == self.L["上唇线"])
        self.info = {t: g.c.call("workspace_inspect", {"request": {"target": t}})["data"] for t in self.layer}
        self.open = [t for t in self.layer if t != self.closed]
        for t in self.open:
            ax = self.info[t]["axes"]
            assert {F, O} <= set(ax) <= {F, O, P} and {0.0, 0.05} <= set(ax[O]), (t, ax)
        self.forms = self.info[self.lip]["axes"][F]
        self.press = self.info[self.lip]["axes"].get(P)   # gone with mouth.capture off (11-27)
        self.faded = [t for t in self.open if any(ch["channel"] == "opacity" and O in ch.get("axes", {}) for ch in self.info[t]["channels"])]

    def keys(self, o):
        if self.press is None:
            return [{F: f, O: o} for f in self.forms]
        return [{F: f, O: o, P: p} for f, p in itertools.product(self.forms, self.press)]

    def opacity(self, targets, keys, value):
        apply("keyform_apply", [{"op": "set", "target": t, "key": k, "channels": {"opacity": value}} for t in targets for k in keys])


def apply(op, changes):
    for i in range(0, len(changes), 60):
        ov = g.c.call("workspace_overview", {"request": {}})["data"]
        g.job(g.c.call("workspace_call", {"operation": op, "request": {
            "state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id"), "changes": changes[i:i + 60]}})["data"])


def prep(r):
    """Add the KEY_IN key (interpolated, so the look is unchanged) and show it for measuring."""
    if KEY_IN not in r.info[r.lip]["axes"][O]:
        apply("keyform_apply", [{"op": "seed", "target": t, "key": k} for t in r.open for k in r.keys(KEY_IN)])
    r.opacity(r.faded, r.keys(KEY_IN), 1.0)   # a rerun finds them transparent there
    return r.open, r.forms


def units(src, targets, forms):
    """px per rig_deform unit, per mesh and key. rig_deform normalizes a move to the target's own bounds at that key: on
    the lip line probes matched its moc3 size within 3 % (open .05: 196 x 11.3 px/unit probed, 190 x 11.5 px mesh;
    MouthForm -1: 39.6 vs 38.7). The lower lip line is 18.9 px tall there, so one normalized move for all (as first
    tried) moved it 1.7x the upper and the two crossed at the corners. Sizes come from a plain export of src, evaluated
    with Cubism Core (cubism_eval) at each key, every other parameter at its default (blend shapes off)."""
    from cubism_eval import Moc
    from p2l_review import p2l
    out = ROOT / "work/s3/seam_export"
    out.mkdir(parents=True, exist_ok=True)
    p2l(["export", str(Path(src).resolve()), "--target", "vtube-studio", "--name", "seam", "--output", str(out)], out / "export.log")
    m = Moc(out / "seam.moc3")
    u = {}
    for f, o in itertools.product(forms, (KEY_IN, 0.05)):
        m.set(**{F: f, O: o})
        for t in targets:
            v = m.verts(t.split(":", 1)[1])
            u[f"{t}|{f}/{o}"] = [float(np.ptp(v[:, 0])), float(np.ptp(v[:, 1]))]
    return u


def alpha(lid, vals):
    req = {"viewport": {"mode": "canvas_rect", "left": BOX[0], "top": BOX[1], "width": BOX[2], "height": BOX[3]},
           "columns": 1, "target_long_edge": BOX[2], "include_layer_ids": [lid]}
    res = g.c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": {**req, "poses": [vals]}}})
    im = next(Image.open(io.BytesIO(base64.b64decode(x["data"]))) for x in res["content"] if x["type"] == "image").convert("RGBA")
    head = im.height - round(im.width * BOX[3] / BOX[2])
    return np.asarray(im.crop((0, head, im.width, im.height)))[..., 3].astype(float) / 255


def line(a, col=None):
    """x0, x1 (ends, at 40% of the layer's own peak) and the alpha-weighted row at column col (default: the middle)."""
    cols = np.nonzero(a.max(0) > 0.4 * a.max())[0]
    x0, x1 = cols.min(), cols.max()
    col = round((x0 + x1) / 2) if col is None else round(col - BOX[0])
    c = a[:, col - 2:col + 3].sum(1)
    return BOX[0] + x0, BOX[0] + x1, BOX[1] + (c * np.arange(len(c))).sum() / max(c.sum(), 1e-6)


def fit(r, cal):
    """One pass: measure every MouthForm, move the open set at KEY_IN and 0.05. Once within TOL, hide the open set below
    KEY_IN and keep the closed line to it instead. Returns the error measured before the pass (px)."""
    changes, err = [], []
    for f in r.forms:
        v = lambda o: {**REST, F: f, O: o}
        cx0, cx1, cy = line(alpha(r.L[CLOSED], v(0.0)))
        cw, ccx = cx1 - cx0, (cx0 + cx1) / 2
        m = {}
        for o in (KEY_IN, 0.05, 0.25):
            up, lo = alpha(r.L["上唇线"], v(o)), alpha(r.L["下唇线"], v(o))
            x0, x1, _ = line(np.maximum(up, lo))
            m[o] = (x0, x1, line(up, ccx)[2], line(lo, ccx)[2])
        for o, want_w, want_y, now_y in ((KEY_IN, cw, cy, (m[KEY_IN][2] + m[KEY_IN][3]) / 2),
                                         (0.05, (cw + m[0.25][1] - m[0.25][0]) / 2, cy - UPPER_ABOVE, m[0.05][2])):
            x0, x1 = m[o][:2]
            w = x1 - x0
            sx, dx, dy = want_w / w, ccx - (x0 + x1) / 2, want_y - now_y
            e = max(abs(dx), abs(dy), abs(want_w - w))
            err.append(e)
            print(f"  form {f:+.1f} open {o:.2f}: width {w:5.1f}->{want_w:5.1f}  centre {dx:+5.1f}  y {dy:+5.1f}", flush=True)
            if e < 0.5:
                continue
            for t in r.open:
                u = cal[f"{t}|{f}/{o}"]
                changes.append({"target": t, "key": {F: f, O: o, P: 0.0}, "operations": [
                    {"type": "scale", "factors": [sx, 1.0], "pivot": [0.5, 0.5]},
                    {"type": "translate", "delta": [dx / u[0], dy / u[1]]}]})   # bounds fixed at the input
                u[0] *= sx   # the next pass starts from the scaled mesh
    print(f"mouth seam: max err {max(err):.1f} px", flush=True)
    if max(err) < TOL:
        r.opacity(r.faded, r.keys(KEY_IN), 0.0)
        r.opacity([r.closed], [{**k, O: KEY_IN} for k in closed_keys(r.info[r.closed])], 1.0)
        print(f"opacity: open set 0 up to open {KEY_IN}, closed line 1 up to open {KEY_IN}")
    else:
        for ch in changes:   # one change per call (see the module note)
            g.deform([ch])
    return max(err)


def closed_keys(d):
    """The closed line's keys without the opening (its geometry has no open axis; its opacity is keyed on it)."""
    axes = {k: v for k, v in d["axes"].items() if k != O}
    return [dict(zip(axes, vals)) for vals in itertools.product(*axes.values())]


def main():
    src, dst = sys.argv[1:3]
    cal = units(src, *session(src, dst, prep))
    for _ in range(5):
        if session(dst, dst, lambda r: fit(r, cal)) < TOL:
            return
    raise SystemExit("mouth seam did not converge")


if __name__ == "__main__":
    main()
