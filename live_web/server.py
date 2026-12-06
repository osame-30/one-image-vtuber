"""iPhone (VTube Studio app, free) -> this PC -> browser Live2D page.

The VTube Studio iPhone app's "3rd Party PC Clients" option sends raw ARKit tracking
(52 blendshapes, head rotation, eye rotation, hotkeys) over UDP to whoever asks.
Protocol: github.com/DenchiSoft/VTubeStudioBlendshapeUDPReceiverTest

This server asks the iPhone for data every 0.5 s (finding it on the Wi-Fi by itself), relays each packet to the page as
Server-Sent Events (/events), and serves the page and the model. Python stdlib only.

    python server.py            then open http://127.0.0.1:8770/
"""
import argparse
import ipaddress
import json
import socket
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
IPHONE_PORT = 21412  # fixed by the VTS iPhone app
BOOL_KEYS = ("flipYaw", "flipPitch", "flipRoll", "swapEyes")

cond = threading.Condition()
state = {"last": 0.0, "pps": 0, "error": "", "events": {}}  # events: kind -> (seq, one-line data)
config = {"iphone": "", "flipYaw": False, "flipPitch": False, "flipRoll": False,
          "swapEyes": False, "calib": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
          "mouth": "iphone", "gate": -45.0, "vowels": {}}
VOWELS = ("a", "i", "u", "e", "o")


def publish(kind, data):
    """Hands [data] to every open page; only the newest of each kind matters."""
    with cond:
        seq = state["events"].get(kind, (0, None))[0]
        state["events"][kind] = (seq + 1, data)
        cond.notify_all()


def number(v, lo, hi):
    v = float(v)
    if not lo <= v <= hi:  # also refuses NaN
        raise ValueError(f"{v} not in {lo}..{hi}")
    return v


def load_config():
    if CONFIG.exists():
        try:
            config.update(json.loads(CONFIG.read_text(encoding="utf-8")))
        except ValueError:
            pass


def merge_config(body):
    """Takes only known keys with the right types; the iPhone must be on the local network."""
    if "iphone" in body:
        ip = str(body["iphone"]).strip()
        if ip and not ipaddress.ip_address(ip).is_private:  # raises ValueError on junk
            raise ValueError("not a local network address")
        config["iphone"] = ip
    for k in BOOL_KEYS:
        if k in body:
            config[k] = bool(body[k])
    if "calib" in body:
        config["calib"] = {k: float(body["calib"].get(k, 0)) for k in ("yaw", "pitch", "roll")}
    if "mouth" in body:
        if body["mouth"] not in ("iphone", "voice"):
            raise ValueError("mouth is iphone or voice")
        config["mouth"] = body["mouth"]
    if "gate" in body:
        config["gate"] = number(body["gate"], -90, 0)
    if "vowels" in body:  # each vowel's registered voice print (normalized MFCC)
        config["vowels"] = {v: [number(x, -1, 1) for x in body["vowels"][v][:32]]
                            for v in VOWELS if v in body["vowels"]}
    CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")


def face_packet(body):
    """The web camera's packet, checked and re-encoded as one line (shapes in 0..1, angles in degrees)."""
    rot = body.get("Rotation") or {}
    out = {"FaceFound": bool(body.get("FaceFound")),
           "Rotation": {k: number(rot.get(k, 0), -360, 360) for k in "xyz"},
           "BlendShapes": [{"k": str(b["k"])[:40], "v": number(b["v"], 0, 1)} for b in body.get("BlendShapes", [])[:64]]}
    return json.dumps(out, separators=(",", ":"))


def lan_hosts():
    """Every other address in this PC's /24 on the network that routes outward."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 9))  # only picks the outgoing interface; sends nothing
        me = probe.getsockname()[0]
    except OSError:
        return []
    finally:
        probe.close()
    return [str(h) for h in ipaddress.ip_network(me + "/24", strict=False).hosts() if str(h) != me]


def udp_loop(sock, port):
    request = json.dumps({"messageType": "iOSTrackingDataRequest", "time": 2.0,
                          "sentBy": "one-image-vtuber-live-web", "ports": [port]}).encode()

    def ask():
        tick = sweep = 0.0
        while True:
            now = time.time()
            if config["iphone"]:
                try:
                    sock.sendto(request, (config["iphone"], IPHONE_PORT))
                except OSError as e:
                    state["error"] = f"send: {e}"
            # The app shows its mobile-data IP, which the PC can't reach. While nothing arrives,
            # ask every address on the Wi-Fi; whoever answers is the iPhone (adopted below).
            if now - state["last"] > 3 and now - sweep > 2:
                sweep = now
                for ip in lan_hosts():
                    try:
                        sock.sendto(request, (ip, IPHONE_PORT))
                    except OSError:
                        pass
            time.sleep(0.5)
            if now - tick >= 1:
                state["pps"], state["count"] = round(state.get("count", 0) / (now - tick)), 0
                tick = now

    threading.Thread(target=ask, daemon=True).start()
    while True:
        try:
            data, addr = sock.recvfrom(65535)
        except OSError:  # Windows reports ICMP "port unreachable" as a recv error
            continue
        try:
            parsed = json.loads(data)
        except ValueError:
            continue
        if addr[0] != config["iphone"]:
            # Only the configured iPhone may drive the avatar, unless it has gone quiet and
            # another VTS app on the local network answered the sweep.
            if (time.time() - state["last"] < 3 or "BlendShapes" not in parsed
                    or not ipaddress.ip_address(addr[0]).is_private):
                continue
            merge_config({"iphone": addr[0]})
        state.update(last=time.time(), error="", count=state.get("count", 0) + 1, source="iphone")
        publish("tracking", json.dumps(parsed, separators=(",", ":")))  # one line: safe for SSE


class Handler(SimpleHTTPRequestHandler):
    # Windows' registry often maps .js to text/plain, which module scripts refuse.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json"}

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def foreign(self):
        """Other web sites' pages can reach 127.0.0.1 too (and a DNS-rebound name can read it): only this page's own requests pass."""
        port = self.server.server_address[1]
        own = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") not in own or (origin is not None and origin.split("//", 1)[-1] not in own)

    def do_GET(self):
        if self.foreign():
            return self.send_error(403)
        path = self.path.split("?")[0]
        if path == "/events":
            return self.events()
        if path == "/status":
            age = time.time() - state["last"] if state["last"] else None
            return self.send_json({"pps": state["pps"], "age": age, "error": state["error"],
                                   "source": state.get("source"), "config": config})
        if path == "/config":
            return self.send_json(config)
        if path.endswith((".py", "config.json")):
            return self.send_error(404)
        super().do_GET()

    def do_POST(self):
        if self.foreign():
            return self.send_error(403)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/config":
                merge_config(body)
            elif self.path == "/key":  # expression key: every open page (OBS too) gets it
                publish("key", int(number(body["n"], 0, 9)))
            elif self.path == "/face":  # web camera: the same packet the iPhone sends, from the page
                publish("tracking", face_packet(body))
                state.update(last=time.time(), error="", count=state.get("count", 0) + 1, source="camera")
                return self.send_json({})
            elif self.path == "/mouth":  # voice mouth from the page with the mic, for every page
                publish("mouth", json.dumps({k: round(number(body[k], 0, 1), 3) for k in ("open", "i", "u", "e", "o")}))
                return self.send_json({})
            else:
                return self.send_error(404)
        except (ValueError, TypeError, AttributeError, KeyError) as e:
            return self.send_json({"error": str(e)}, 400)
        self.send_json(config)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = state["events"]
        seen = {k: seq for k, (seq, _) in events.items()}
        try:
            while True:
                with cond:
                    cond.wait_for(lambda: any(seq != seen.get(k) for k, (seq, _) in events.items()), timeout=1.0)
                    fresh = [(k, d) for k, (seq, d) in events.items() if seq != seen.get(k)]
                    seen = {k: seq for k, (seq, _) in events.items()}
                # Tracking is the default "message" event; the others are named.
                out = "".join(f"data: {d}\n\n" if k == "tracking" else f"event: {k}\ndata: {d}\n\n" for k, d in fresh)
                self.wfile.write(out.encode() or b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def main():
    global CONFIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", type=int, default=8770)
    ap.add_argument("--udp", type=int, default=21420, help="port the iPhone sends to")
    ap.add_argument("--open", action="store_true", help="open the settings page in the browser")
    ap.add_argument("--config", type=Path, default=CONFIG, help="settings file (tests use their own)")
    args = ap.parse_args()
    CONFIG = args.config
    load_config()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.udp))
    threading.Thread(target=udp_loop, args=(sock, args.udp), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.http), Handler)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{args.http}/"
    print(f"Open {url}   (OBS: {url}?obs=1)")
    print(f"iPhone: {config['iphone'] or '(set it on the page)'}   Ctrl+C to stop")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
