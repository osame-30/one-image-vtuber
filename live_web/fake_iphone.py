"""Stand-in for the VTube Studio iPhone app, for testing server.py without a phone.

Listens on 127.0.0.1:21412 like the app, and while requests keep coming sends
Unity-JsonUtility-shaped packets (same fields as VTubeStudioRawTrackingData.cs)
at 60 fps to the requested ports. Set the page's iPhone IP to 127.0.0.1.

    python fake_iphone.py                  head sweeps, blinks, talks
    python fake_iphone.py --pose 20 0 0 0.3  hold yaw pitch roll jawOpen
"""
import argparse
import json
import math
import socket
import threading
import time

NAMES = ("EyeBlinkLeft EyeLookDownLeft EyeLookInLeft EyeLookOutLeft EyeLookUpLeft EyeSquintLeft EyeWideLeft "
         "EyeBlinkRight EyeLookDownRight EyeLookInRight EyeLookOutRight EyeLookUpRight EyeSquintRight EyeWideRight "
         "JawForward JawRight JawLeft JawOpen MouthClose MouthFunnel MouthPucker MouthLeft MouthRight "
         "MouthSmileLeft MouthSmileRight MouthFrownLeft MouthFrownRight MouthDimpleLeft MouthDimpleRight "
         "MouthStretchLeft MouthStretchRight MouthRollLower MouthRollUpper MouthShrugLower MouthShrugUpper "
         "MouthPressLeft MouthPressRight MouthLowerDownLeft MouthLowerDownRight MouthUpperUpLeft MouthUpperUpRight "
         "BrowDownLeft BrowDownRight BrowInnerUp BrowOuterUpLeft BrowOuterUpRight CheekPuff CheekSquintLeft "
         "CheekSquintRight NoseSneerLeft NoseSneerRight TongueOut").split()


def frame(t, pose):
    b = dict.fromkeys(NAMES, 0.0)
    if pose:
        yaw, pitch, roll, jaw = pose
    else:
        yaw, pitch, roll = 25 * math.sin(t * 0.8), 10 * math.sin(t * 0.5), 10 * math.sin(t * 0.3)
        jaw = max(0.0, 0.3 * math.sin(t * 6)) if (t % 4) < 2 else 0.0
        if (t % 3) < 0.15:
            b["EyeBlinkLeft"] = b["EyeBlinkRight"] = 0.95
        b["MouthFunnel"] = 0.4 if (t % 8) > 6 else 0.0
        b["EyeLookOutLeft"] = b["EyeLookInRight"] = max(0.0, 0.4 * math.sin(t * 0.7))
        b["BrowInnerUp"] = max(0.0, 0.5 * math.sin(t * 0.4))
    b["JawOpen"] = jaw
    v3 = lambda x, y, z: {"x": x, "y": y, "z": z}
    # VTS order and signs: x = yaw, y = -pitch, z = -roll (signed degrees, as the real app sends).
    return {"Timestamp": int(time.time() * 1000), "Hotkey": -1, "FaceFound": True,
            "Rotation": v3(yaw, -pitch, -roll), "Position": v3(0, 0, 0),
            "BlendShapes": [{"k": k, "v": v} for k, v in b.items()],
            "EyeLeft": v3(0, 0, 0), "EyeRight": v3(0, 0, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", type=float, nargs=4, metavar=("YAW", "PITCH", "ROLL", "JAW"))
    args = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 21412))
    clients = {}  # (ip, port) -> stop time

    def listen():
        while True:
            try:
                data, addr = sock.recvfrom(4096)
                req = json.loads(data)
            except (OSError, ValueError):
                continue
            if req.get("messageType") == "iOSTrackingDataRequest":
                for p in req["ports"]:
                    clients[(addr[0], p)] = time.time() + min(10.0, max(0.5, req["time"]))

    threading.Thread(target=listen, daemon=True).start()
    print("fake iPhone on 127.0.0.1:21412")
    t0 = time.time()
    while True:
        now = time.time()
        packet = json.dumps(frame(now - t0, args.pose)).encode()
        for target, until in list(clients.items()):
            if now > until:
                del clients[target]  # the real app stops when requests stop
            else:
                try:
                    sock.sendto(packet, target)
                except OSError:
                    pass
        time.sleep(1 / 60)


if __name__ == "__main__":
    main()
