"""Pose the model loaded in VTube Studio through its public API and capture the window (S3 checks).

VTube Studio's API only takes tracking inputs (FaceAngleX, MouthOpen, ...), which the model's vtube.json maps to
Live2D parameters. So each pose is injected as inputs for a few seconds (the API drops injected values after 1 s, and
the mappings smooth), then the window is captured and the Live2D values actually in effect are read back. Those go to
<out>.json so psd2live can render the same pose (harness/p2l_review.py poses ...) for a side-by-side.

Needs the API on (VTS settings > "VTube Studio API を起動", port 8001). The first run asks for the plugin in VTS; the
token is kept in work/s3/.vts_token. Runs on the system python (has websockets + PIL; nothing installed):
  python harness/tools/vts_pose.py <out.png> "X+20:FaceAngleX=20" "Z+15:FaceAngleZ=15" [--settle 2.5] [--cols 3]
Inputs not given are held neutral (face found, eyes open, mouth closed, gaze centred, brows mid).
  python harness/tools/vts_pose.py deploy work/s3/vts [model_vts] [--keep-settings]   # copy an export into VTS's model_vts
    folder and reload it; --keep-settings: only the model files (moc3, textures), not the vtube.json
"""
import argparse, asyncio, ctypes, ctypes.wintypes as wt, json, os, sys, time, uuid
from pathlib import Path

import websockets
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
TOKEN = ROOT / "work/s3/.vts_token"
PLUGIN = {"pluginName": "one-image-vtuber check", "pluginDeveloper": "one-image-vtuber"}
NEUTRAL = {"FaceAngleX": 0, "FaceAngleY": 0, "FaceAngleZ": 0, "EyeOpenLeft": 1, "EyeOpenRight": 1, "MouthOpen": 0,
           "MouthSmile": 0.5, "MouthX": 0, "EyeLeftX": 0, "EyeLeftY": 0, "EyeRightX": 0, "EyeRightY": 0,
           "BrowLeftY": 0.5, "BrowRightY": 0.5, "CheekPuff": 0, "TongueOut": 0}
KEEP = "--keep-settings" in sys.argv   # deploy: leave VTS's <name>.vtube.json (the owner's settings, framing) as it is
READ_BACK = ("ParamAngleX", "ParamAngleY", "ParamAngleZ", "ParamBodyAngleX", "ParamBodyAngleY", "ParamBodyAngleZ",
             "ParamEyeLOpen", "ParamEyeROpen", "ParamMouthOpenY", "ParamMouthForm", "ParamA", "ParamI", "ParamU", "ParamE", "ParamO", "ParamBrowLY", "ParamBrowRY",
             "ParamEyeBallLX", "ParamEyeBallLY", "ParamEyeBallRX", "ParamEyeBallRY", "ParamEyeLSmile", "ParamEyeRSmile")


class VTS:
    async def __aenter__(self):
        self.ws = await websockets.connect("ws://127.0.0.1:8001", max_size=None, open_timeout=60)   # a backgrounded VTS answers slowly
        token = TOKEN.read_text().strip() if TOKEN.exists() else None
        if token is None or not (await self.req("AuthenticationRequest", {**PLUGIN, "authenticationToken": token}, timeout=40))["authenticated"]:
            print("allow the plugin in VTube Studio ...")
            while True:
                try:
                    token = (await self.req("AuthenticationTokenRequest", PLUGIN, timeout=600))["authenticationToken"]
                    break
                except RuntimeError as e:   # 51: an older request's window is still open in VTS
                    if "'errorID': 51" not in str(e):
                        raise
                    await asyncio.sleep(3)
            TOKEN.write_text(token)
            assert (await self.req("AuthenticationRequest", {**PLUGIN, "authenticationToken": token}))["authenticated"]
        return self

    async def __aexit__(self, *a):
        await self.ws.close()

    async def req(self, kind, data=None, timeout=10):
        rid = uuid.uuid4().hex[:12]
        await self.ws.send(json.dumps({"apiName": "VTubeStudioPublicAPI", "apiVersion": "1.0", "requestID": rid,
                                       "messageType": kind, "data": data or {}}))
        while True:
            r = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
            if r.get("requestID") == rid:
                if r["messageType"] == "APIError":
                    raise RuntimeError(f"{kind}: {r['data']}")
                return r["data"]

    async def hold(self, values, seconds):
        vals = [{"id": k, "value": v} for k, v in {**NEUTRAL, **values}.items()]
        for _ in range(int(seconds * 10)):
            await self.req("InjectParameterDataRequest", {"faceFound": True, "mode": "set", "parameterValues": vals})
            await asyncio.sleep(0.1)


def capture():
    """Client area of the VTube Studio window (PrintWindow with PW_RENDERFULLCONTENT sees the D3D surface)."""
    u, g = ctypes.windll.user32, ctypes.windll.gdi32
    u.SetProcessDPIAware()
    h = u.FindWindowW(None, "VTube Studio")
    assert h, "VTube Studio window not found"
    if u.IsIconic(h):   # a minimized window has an empty client area
        u.ShowWindow(h, 9); time.sleep(1.5)
    r = wt.RECT(); u.GetClientRect(h, ctypes.byref(r))
    w, ht = r.right, r.bottom
    hdc = u.GetDC(h); mdc = g.CreateCompatibleDC(hdc); bmp = g.CreateCompatibleBitmap(hdc, w, ht)
    g.SelectObject(mdc, bmp)
    u.PrintWindow(h, mdc, 3)   # PW_CLIENTONLY | PW_RENDERFULLCONTENT
    buf = ctypes.create_string_buffer(w * ht * 4)
    bi = (ctypes.c_uint32 * 10)(40, w, -ht, 1 | (32 << 16), 0, 0, 0, 0, 0, 0)
    g.GetDIBits(mdc, bmp, 0, ht, buf, bi, 0)
    g.DeleteObject(bmp); g.DeleteDC(mdc); u.ReleaseDC(h, hdc)
    return Image.frombuffer("RGBA", (w, ht), buf, "raw", "BGRA", 0, 1).convert("RGB")


async def deploy(src, folder="model_vts"):
    """Copy an exported model into VTS and reload it. VTS rewrites <name>.vtube.json when it unloads a model, so the
    files are swapped while another model is loaded."""
    import shutil
    dst = Path(os.environ.get("VTS_DIR", "C:/Program Files (x86)/Steam/steamapps/common/VTube Studio")) / "VTube Studio_Data/StreamingAssets/Live2DModels" / folder
    async with VTS() as v:
        frame = (await v.req("CurrentModelRequest")).get("modelPosition")   # the owner's framing; a load resets it
        ms = {m["modelName"]: m["modelID"] for m in (await v.req("AvailableModelsRequest"))["availableModels"]}
        name = next(Path(src).glob("*.vtube.json")).name.split(".")[0]
        await v.req("ModelLoadRequest", {"modelID": next(i for n, i in ms.items() if n != name)}, timeout=60)
        await asyncio.sleep(3)
        for f in Path(src).rglob("*"):
            if f.is_file() and not f.name.endswith(".report.json") and not (KEEP and f.name.endswith(".vtube.json")):
                (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst / f.relative_to(src))
        for _ in range(10):   # a new folder shows up after VTS rescans
            ms = {m["modelName"]: m["modelID"] for m in (await v.req("AvailableModelsRequest"))["availableModels"]}
            if name in ms:
                break
            await asyncio.sleep(2)
        for _ in range(10):   # errorID 153: one model load per 2 s
            try:
                await v.req("ModelLoadRequest", {"modelID": ms[name]}, timeout=60)
                break
            except RuntimeError as e:
                if "'errorID': 153" not in str(e):
                    raise
                await asyncio.sleep(1.5)
        for _ in range(30):   # a 4096 x5 model takes ~10 s
            await asyncio.sleep(1)
            cm = await v.req("CurrentModelRequest")
            if cm["modelLoaded"]:
                break
        assert cm["modelLoaded"] and cm["modelName"] == name, cm
        if frame:
            await v.req("MoveModelRequest", {"timeInSeconds": 0, "valuesAreRelativeToModel": False, **frame})
        print("deployed", name, {k: cm[k] for k in ("numberOfLive2DParameters", "numberOfLive2DArtmeshes", "hasPhysicsFile")})


async def main():
    if sys.argv[1:2] == ["deploy"]:   # python harness/tools/vts_pose.py deploy work/s3/vts
        return await deploy(*[a for a in sys.argv[2:] if a != "--keep-settings"][:2])
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("poses", nargs="+")
    ap.add_argument("--settle", type=float, default=2.5); ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--crop", nargs=4, type=int, help="L T R B of the client area to keep")
    a = ap.parse_args()
    tiles, record = [], {}
    async with VTS() as v:
        for p in a.poses:
            name, _, vals = p.partition(":")
            values = {k: float(x) for k, x in (s.split("=") for s in vals.split(",") if s)}
            await v.hold(values, a.settle)
            im = capture()   # injected values hold for 1 s after the last inject: capture and read back within it
            live = {x["name"]: round(x["value"], 3) for x in (await v.req("Live2DParameterListRequest"))["parameters"]
                    if x["name"] in READ_BACK}
            if a.crop:
                im = im.crop(a.crop)
            d = ImageDraw.Draw(im); d.rectangle([0, 0, im.width, 16], fill=(0, 0, 0)); d.text((4, 2), name, fill=(255, 255, 0))
            tiles.append(im); record[name] = {"inputs": values, "live2d": live}
            print(name, live)
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * a.cols, h * ((len(tiles) + a.cols - 1) // a.cols)), (40, 40, 40))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % a.cols) * w, (i // a.cols) * h))
    sheet.save(a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(a.out)


if __name__ == "__main__":
    asyncio.run(main())
