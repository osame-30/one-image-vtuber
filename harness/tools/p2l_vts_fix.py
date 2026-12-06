"""Fix a psd2live 3.8.0 Cubism / VTube Studio export whose hair physics drives nothing.

The exporter caps every Cubism ID at 64 bytes: hair chain parameters ("modifier:m6:" + hex of
"chain-parameter:Front:15:front hair 4#66:1") are written to the .moc3 / cdi3 truncated, with -2, -3 ...
added on collision, but physics3.json keeps the full IDs, so all 48 hair outputs point at nothing.
This maps each output to the moc3 parameter whose cdi3 display name is "<layer> <chain><suffix>" for the
same layer and suffix (L1, C2, Y ...), rewrites physics3.json, and checks that every parameter ID used by
physics3 / motion3 / exp3 / vtube.json exists in the .moc3.

usage (from the repo root, python):
  python harness/tools/p2l_vts_fix.py work/s3/vts [--export work/s2/model_baked.psd2live] [--name model]
--export first writes the VTube Studio target there with EXPORT_SETTINGS (old files are left; same names overwrite).
"""
import json, re, sys
from pathlib import Path

# voice_hybrid: mouth open = iPhone + voice volume, vowels A I U E O from the mic. With "standard" the vowel shapes were
# never driven and O read as a frown (owner, S3 VTS test 2026-11-19).
# vts_gaze=shared: one tracked eye drives ParamEyeBallX/Y for both, so the eyes stop darting apart ("目の位置がシュッシュッ").
EXPORT_SETTINGS = ["vts_mouth=voice_hybrid", "vts_gaze=shared"]
SMOOTHING = {"ParamEyeBallX": 20, "ParamEyeBallY": 20}   # VTS mapping smoothing (psd2live writes 15)
HEAD_Z_REST = 6.0   # = p2l_neckfix.HEAD_Z_REST: an untilted face maps to ParamAngleZ 6 (upright head), not 0
# Eye open: the owner's eyes are narrow (owner 11-24: "目が細くて、常にモデルが半眼"). Their EyeOpen measured in VTS over
# 25 s: median 0.61, middle half 0.55-0.66, closed -0.09. psd2live maps 0.1-0.85 -> 0-1, so the model sat at ~0.68 open;
# with 0.6 as the top their usual eye is fully open and blinks still close it. Re-measure for another performer.
EYE_OPEN_IN = (0.1, 0.54)   # owner set 0.54 in VTS on 11-24 after trying 0.6
# Mouth open from the iPhone only (owner 11-24/25: vowels "い いの口じゃない / う えの口 / お あに見える"). With the mic added
# to the opening (VoiceVolumePlusMouthOpen) every vowel opened as wide as the voice was loud, so い and う gaped like あ.
# The iPhone sees the real mouth (talking: median 0.11, p90 0.22, closed 0.02-0.05 for this owner) and the vowel blend
# shapes driven by the mic add their own opening, so the opening differs per vowel.
MOUTH_INPUT, MOUTH_OPEN_IN = "MouthOpen", (0.03, 0.25)
# Vowel shapes: psd2live's ParamA..O blend shapes move the mouth only 10-16 px; its ARKit-style shapes give the missing
# difference, driven by the same mic vowel (rendered and judged 11-25; editing ParamI/U/O itself failed psd2live's
# geometry gate and ran it out of heap). (name, input, Live2D output, output at input 1)
VOWEL_SHAPES = []   # 11-27: vowels are traced onto the PixAI drawings (vowel_trace); the helpers below are gone
OLD_SHAPES = {"Vowel U pucker",   # dropped settings, removed on re-runs
              "Smile widen", "Vowel O funnel", "Vowel I corner L", "Vowel I corner R"}   # owner 11-27: no resting pucker - on the PixAI mouth (11-27) it pulled the open mouth into a triangle


def decode(pid):
    """'modifier:m6:<hex>' -> (layer, suffix) for chain parameters, else None. The hex in physics3 is also
    damaged in its first bytes ('chai`\\r' for 'chain-'), so only the part after 'parameter:' is used."""
    m = re.fullmatch(r"modifier:m\d+:([0-9a-f]+)", pid)
    if not m:
        return None
    text = bytes.fromhex(m.group(1)).decode("utf-8", "replace")
    _, _, rest = text.partition("parameter:")   # Front:15:front hair 4#66:1
    parts = rest.split(":")
    if len(parts) != 4:
        return None
    return parts[2].split("#")[0], parts[3]


def chain_name(setting, suffix):
    """3.8.4 names a chain's parameters after its physics setting: setting "Hair Front hair 15 C" + output "C1" ->
    "Front hair 15 C Seg 1"; "Hair bounce Front hair 15" + "Y" -> "Front hair 15 Bounce"."""
    if setting.startswith("Hair bounce "):
        return setting[len("Hair bounce "):] + " Bounce"
    seg = re.search(r"(\d+)$", suffix)
    return f"{setting[len('Hair '):]} Seg {seg.group(1)}" if setting.startswith("Hair ") and seg else None


# Voice only (owner 11-29: "トラッキングなしで音声だけで違和感のない口"; the default since): the opening follows the mic
# volume and each vowel bends its own warp (voice_mouth.py). psd2live's own vowel shapes (ParamA..O: built for the old
# parts, they also faded a see-through open mouth over the closed line) and the pitch/smile MouthForm are not driven.
# --iphone keeps the earlier mapping (MouthOpen from the iPhone, mic vowels on ParamA..O).
VOICE = "--iphone" not in sys.argv
VOICE_OPEN = ("Mouth open (voice)", "VoiceVolume", (0.02, 0.6), 8)   # name, input, input range, smoothing
VOICE_VOWELS = [("Vowel I (voice)", "VoiceI", "ParamVowelI"), ("Vowel U (voice)", "VoiceU", "ParamVowelU"),
                ("Vowel E (voice)", "VoiceE", "ParamVowelE"), ("Vowel O (voice)", "VoiceO", "ParamVowelO")]
VOWEL_SMOOTHING = 10


def voice_only(ps):
    """Replace every mouth setting with the voice ones."""
    base = dict(ps[0])
    mouth = {"ParamMouthOpenY", "ParamMouthForm", "ParamA", "ParamI", "ParamU", "ParamE", "ParamO",
             *(o for _, _, o in VOICE_VOWELS)}
    ps = [h for h in ps if h.get("OutputLive2D") not in mouth and not str(h.get("Input", "")).startswith("Voice")]
    name, inp, (lo, hi), sm = VOICE_OPEN
    ps.append({**base, "Name": name, "Input": inp, "OutputLive2D": "ParamMouthOpenY", "InputRangeLower": lo, "InputRangeUpper": hi,
               "OutputRangeLower": 0.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True, "Smoothing": sm,
               "UseBlinking": False, "UseBreathing": False})
    for name, inp, out in VOICE_VOWELS:
        ps.append({**base, "Name": name, "Input": inp, "OutputLive2D": out, "InputRangeLower": 0.0, "InputRangeUpper": 1.0,
                   "OutputRangeLower": 0.0, "OutputRangeUpper": 1.0, "ClampInput": True, "ClampOutput": True,
                   "Smoothing": VOWEL_SMOOTHING, "UseBlinking": False, "UseBreathing": False})
    return ps


def main(d):
    d = Path(d)
    cdi = json.loads(next(d.glob("*.cdi3.json")).read_text(encoding="utf-8"))
    ids = {p["Id"]: p["Name"] for p in cdi["Parameters"]}
    moc = next(d.glob("*.moc3")).read_bytes()
    assert all(i.encode() in moc for i in ids), "cdi3 and moc3 disagree"

    phys_path = next(d.glob("*.physics3.json"))
    phys = json.loads(phys_path.read_text(encoding="utf-8"))
    setting_names = {e["Id"]: e["Name"] for e in phys.get("Meta", {}).get("PhysicsDictionary", [])}
    fixed = {}
    for s in phys["PhysicsSettings"]:
        for o in s["Output"]:
            dst = o["Destination"]
            if dst["Id"] in ids:
                continue
            layer, suffix = decode(dst["Id"]) or ("?", "?")
            pat = re.compile(rf"{re.escape(layer)} [A-Za-z]+\d+{re.escape(suffix)}")   # 3.8.0: "front hair 4 Front13" + "1"
            want = chain_name(setting_names.get(s["Id"], ""), suffix)   # 3.8.4: "Front hair 15 C Seg 1"
            hits = [i for i, n in ids.items() if pat.fullmatch(n) or n == want]
            assert len(hits) == 1, f"{dst['Id']} -> {layer!r} {suffix!r}: {hits}"
            fixed[dst["Id"]] = hits[0]
            dst["Id"] = hits[0]
    assert len(set(fixed.values())) == len(fixed), "two outputs mapped to one parameter"
    phys_path.write_text(json.dumps(phys, ensure_ascii=False, indent="\t"), encoding="utf-8")

    used = set()
    for s in phys["PhysicsSettings"]:
        used |= {x["Source"]["Id"] for x in s["Input"]} | {x["Destination"]["Id"] for x in s["Output"]}
    for f in list(d.glob("*.motion3.json")):
        used |= {c["Id"] for c in json.loads(f.read_text(encoding="utf-8"))["Curves"] if c["Target"] == "Parameter"}
    for f in d.glob("*.exp3.json"):
        used |= {p["Id"] for p in json.loads(f.read_text(encoding="utf-8"))["Parameters"]}
    vts_path = next(d.glob("*.vtube.json"))
    vts = json.loads(vts_path.read_text(encoding="utf-8"))
    used |= {h["OutputLive2D"] for h in vts.get("ParameterSettings", []) if h.get("OutputLive2D")}
    # hotkeys are named after psd2live's internal clip IDs ("modifier_6d3336"); use the model3 motion group names
    motions = json.loads(next(d.glob("*.model3.json")).read_text(encoding="utf-8"))["FileReferences"].get("Motions", {})
    by_file = {m["File"]: group for group, ms in motions.items() for m in ms}
    for h in vts.get("Hotkeys", []):
        h["Name"] = by_file.get(h.get("File"), h["Name"])
    # psd2live writes "ScreenButton": 0 on every hotkey; VTS 1.35 then throws in HotkeyConfigItem.UpdateScreenButtonUI
    # mid-load and the model never registers (API: modelLoaded false, injected tracking ignored). Keep the expression
    # toggles on screen buttons 1..8 like the bundled models, and drop the motion triggers (not used on stream).
    vts["Hotkeys"] = [h for h in vts.get("Hotkeys", []) if h.get("Action") != "TriggerAnimation"][:8]
    for i, h in enumerate(vts["Hotkeys"], 1):
        h.setdefault("Triggers", {})["ScreenButton"] = i
    for h in vts.get("ParameterSettings", []):
        h["Smoothing"] = SMOOTHING.get(h.get("OutputLive2D"), h["Smoothing"])
        if h.get("Input") in ("EyeOpenLeft", "EyeOpenRight"):
            h["InputRangeLower"], h["InputRangeUpper"] = EYE_OPEN_IN
            h["UseBlinking"] = False   # VTS auto-blink off: the iPhone tracks blinks (owner 11-24: 毎回onになるからoff)
        if h.get("OutputLive2D") == "ParamMouthOpenY" and not VOICE:
            h["Input"] = h["Name"] = MOUTH_INPUT
            h["InputRangeLower"], h["InputRangeUpper"] = MOUTH_OPEN_IN
        if h.get("Input") == "FaceAngleZ" and h.get("OutputLive2D") == "ParamAngleZ" and h["OutputRangeLower"] == -30:
            h["OutputRangeLower"] += HEAD_Z_REST; h["OutputRangeUpper"] += HEAD_Z_REST   # VTS clamps past +30
    base = None if VOICE else next((h for h in vts.get("ParameterSettings", []) if h.get("Input") == "VoiceA"), None)
    if VOICE:
        vts["ParameterSettings"] = voice_only(vts["ParameterSettings"])
        outs = [h["OutputLive2D"] for h in vts["ParameterSettings"]]
        assert len(outs) == len(set(outs)), "two VTS settings drive one Live2D parameter"
    if base:   # re-runs replace them
        vts["ParameterSettings"] = [h for h in vts["ParameterSettings"] if h.get("Name") not in {v[0] for v in VOWEL_SHAPES} | OLD_SHAPES]
        for name, inp, out, lo, hi in VOWEL_SHAPES:
            vts["ParameterSettings"].append({**base, "Name": name, "Input": inp, "OutputLive2D": out, "InputRangeLower": 0.0,
                                             "InputRangeUpper": 1.0, "OutputRangeLower": lo, "OutputRangeUpper": hi})
        outs = [h["OutputLive2D"] for h in vts["ParameterSettings"]]
        assert len(outs) == len(set(outs)), "two VTS settings drive one Live2D parameter"
    vts_path.write_text(json.dumps(vts, ensure_ascii=False, indent="\t"), encoding="utf-8")
    missing = sorted(used - set(ids))
    assert not missing, f"IDs not in the moc3: {missing}"
    for k, v in fixed.items():
        print(f"{ids[v]:32s} <- {decode(k)}")
    print(f"fixed {len(fixed)} physics outputs; all {len(used)} referenced parameter IDs exist in the moc3")


if __name__ == "__main__":
    if "--export" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from p2l_review import p2l
        out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
        sets = [x for kv in EXPORT_SETTINGS for x in ("--set", kv)]
        p2l(["export", str(Path(sys.argv[sys.argv.index("--export") + 1]).resolve()), "--target", "vtube-studio",
             "--name", sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "model",
             *sets, "--output", str(out)], out.parent / "vts_export.log")
    main(sys.argv[1])
