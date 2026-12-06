# 仕上げツール v1（耳と、耳の横の輪郭線）実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** psd2live で開いているモデルの耳と、耳の横の輪郭線を、顔を回したときに Live2D の定番どおりに見えるように直す道具（`仕上げ.bat` と `python -m finish`）を作る。

**Architecture:** psd2live の MCP（GUI の「設定 → MCP」、またはヘッドレスの `PSD2Live.exe mcp`）に HTTP でつなぎ、開いているプロジェクトだけを書き換える（PSD は使わない）。奥の耳は顔のモディファイアの値 `earFade`、手前の耳は耳のワープのキー、輪郭線は顔から線を取り出して足したレイヤーの不透明度キーで直す。描画して測る → 動かす → また測る、の繰り返しで合わせ、正面の描画が変わったら始める前の履歴に戻す。

**Tech Stack:** Python 3.11、numpy、scipy、Pillow（すべて `requirements.txt` にある）、標準ライブラリの unittest。MCP の通信は `harness/tools/p2l_mcp.py` の `Client` を使う。

**もとになる文書：** `docs/design/2026-12-05-recommended-workflow.md`（5 章）、`docs/design/2026-12-05-phase0-findings.md`。

**コミット：** 作者の OK が出るまでコミットしない（作業は git の staging まで）。各タスクの最後は「差分を確かめる」で止める。

---

## 前提（この PC での動かし方）

リポジトリ（`oss/one-image-vtuber/`）で作業する。Python とライブラリは作業用のものを使う。

```bash
PY="../../work/.uv-python/cpython-3.11-windows-x86_64-none/python.exe"
export PYTHONPATH="../../work/.pylib"
```

テストは標準の unittest：

```bash
$PY -m unittest discover -s tests -v
```

結合確認には、0 段目で作った 5 体のプロジェクト（`../../work/p0/proj/{tml,ds,star_lan,kirishima-mio,ours}.psd2live`、手元だけ）と、ヘッドレスの psd2live を「コンパクト」ツールセットで使う（GUI の初期設定と同じ）。

```bash
TOK=$(cat ../../work/p0/.mcp_token)
../../psd2live/app_391/PSD2Live.exe mcp --port 24391 --token "$TOK" --store ../../work/p0/mcp_store_finish --profile core &
```

終わったら必ずこのサーバーを止める（16 GB の PC なので）。

## psd2live の MCP について分かっていること（0 段目で確かめた）

- 引数は `{"request": {...}}`。書き換える操作は `state`（`workspace_inspect` の結果）と、フルのツールセットでは `project_id`・`request_id` も要る。操作ごとに受け付ける項目は `workspace_get_operation {"request": {"id": 操作名}}` の `request_schema.properties` で分かる。
- コンパクトでは、ツールとして出ていない操作を `workspace_call {"operation", "request", "wait_ms"}` で呼ぶ。結果は `structuredContent` の `{"ok", "operation", "data"}`。
- 時間のかかる操作は job を返す。`terminal` が false なら `job_wait {"id", "timeout_ms"}` で待つ。失敗は `status: failed` と `error`。
- 描画（`view_render_model`・`view_render_poses`・`view_render_layer`）は、結果の `content` に PNG（base64）が入る。`target_long_edge` は 128〜4096。
- レイヤーの `bounds` は `[x0, y0, x1, y1]`（キャンバスの画素）。役割は `role`（face・ears など）。
- 耳のメッシュの親は「Left/Right Ear Occlusion」ワープで、角度 X（9 段）・角度 Y（5 段）・体の傾き（3 段）のキーを持つ。`rig_deform` のキーは、そのワープの軸をすべて指定する。
- 顔のモディファイア `face/fitted` の `config.tuning.earFade`（初期値 48）が、45° での奥の耳の薄さ。100 で不透明度 0.11。ただしキーは 0° と 45° だけで、30° では 4 割ほど残る。なので v1 は使わず、耳のメッシュに不透明度キーを付ける（`keyform_apply`、キーは角度 X だけ。メッシュのキーはモディファイアの作り直しでも残る）。Ear Occlusion ワープの不透明度に角度 X だけのキーを入れると、不透明度のキーが消えて耳が不透明に戻る（使わない）。
- `view_render_layer` を元の大きさで描くと、レイヤーの元の画素が取れる（不透明な画素で差 0）。
- `layer_replace_image`（`png_base64`）は画素だけ差し替え、メッシュとキーは残る。
- `layer_import_images` は PNG を新しいレイヤーとして足す。`parent_deformer_id`（顔のメッシュの親）、`anchor_layer_id`（顔）、`in_front: true`、`at`（中心のキャンバス座標）。
- 新しいレイヤーの不透明度は `keyform_apply` の `{"op": "set", "target": "mesh:…", "key": {"ParamAngleX": x}, "channels": {"opacity": v}}` で付く。
- 描画で比べると、分けた線の縁の画素は、テクスチャをなめらかに読むために小さな差（最大 50/255 ほど）が出る。キーしか動かさない部位では差は出ない。

## ファイルの構成

| ファイル | 役目 |
|---|---|
| `finish/__init__.py` | パッケージの印（空） |
| `finish/p2l.py` | psd2live の MCP につなぐ。フルとコンパクトの違いを吸収する。描画を numpy の配列で返す |
| `finish/parts.py` | 部位さがし、描画の範囲、正面が変わっていないかの判定（どれも MCP を使わない計算だけ） |
| `finish/line.py` | 耳の横の輪郭線：顔から線を取り出す計算と、プロジェクトに足して不透明度キーを付ける手順 |
| `finish/ears.py` | 耳：奥の耳（不透明度キー）と手前の耳（ワープのキーを合わせ込む） |
| `finish/__main__.py` | 入口：つなぐ → 部位さがし → 仕上げ → 正面の確認（だめなら戻す）→ 比較画像 |
| `仕上げ.bat` | ダブルクリック用 |
| `tests/test_parts.py`・`tests/test_line.py`・`tests/test_ears.py` | 計算部分のテスト |
| `README.md` | 使い方を短く足す |

---

### Task 1: MCP への接続（`finish/p2l.py`）

**Files:**
- Create: `finish/__init__.py`（空）
- Create: `finish/p2l.py`

- [ ] **Step 1: `finish/__init__.py` を空で作る**

- [ ] **Step 2: `finish/p2l.py` を書く**

```python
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
```

- [ ] **Step 3: ヘッドレスのサーバー（コンパクト）で動くか確かめる**

前提の手順でサーバーを起動してから：

```bash
$PY -c "
import sys; sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
from finish.p2l import P2L
p = P2L(24391, Path('../../work/p0/.mcp_token').read_text().strip())
print('workspace_call' in p.tools, p.inspect().get('loaded'))
p.edit('project_open', {'path': str(Path('../../work/p0/proj/tml.psd2live').resolve()), 'discard_unsaved': True})
L = p.layers(); print(len(L), sorted({l.get('role') for l in L} - {None})[:6])
im = p.render((800, 150, 450, 450), [l['id'] for l in L], {'ParamAngleX': 30}, edge=450); print(im.shape, im[..., 3].max())
"
```

Expected: `True False`、`24 [...]`（役割の一覧）、`(450, 450, 4) 255`。

- [ ] **Step 4: 差分を確かめる**（`git status --short finish/`。コミットしない）

---

### Task 2: 部位さがしと正面の判定（`finish/parts.py`）

**Files:**
- Create: `finish/parts.py`
- Test: `tests/test_parts.py`

- [ ] **Step 1: 失敗するテストを書く**

```python
import unittest
import numpy as np
from finish.parts import find_parts, rect_of, rest_change


def L(name, role, bounds, i=None):
    return {"id": i or name, "name": name, "role": role, "bounds": list(map(float, bounds))}


class FindParts(unittest.TestCase):
    def test_see_through_names(self):   # tml: ears-l / ears-r, one face layer
        m = find_parts([L("face", "face", (872, 180, 1174, 512)), L("ears-r", "ears", (858, 357, 919, 445)),
                        L("ears-l", "ears", (1122, 356, 1184, 445)), L("front hair", "front_hair", (754, 68, 1292, 582))])
        self.assertEqual(m.face["name"], "face")
        self.assertEqual([e["name"] for e in m.ears], ["ears-r", "ears-l"])   # viewer left first
        self.assertEqual(m.lines, {})
        self.assertEqual(m.notes, [])

    def test_existing_lines_by_position(self):   # ours: the contour beside each ear is already its own layer
        m = find_parts([L("face", "face", (677, 295, 1442, 1234)), L("face line", "face", (697, 767, 1353, 1236)),
                        L("face line ear_r", "face", (701, 797, 820, 1018)), L("face line ear_l", "face", (1346, 767, 1425, 987)),
                        L("ear_r", "ears", (659, 796, 813, 1018)), L("ear_l", "ears", (1349, 741, 1492, 988))])
        self.assertEqual(m.lines["L"]["name"], "face line ear_r")
        self.assertEqual(m.lines["R"]["name"], "face line ear_l")

    def test_no_ears(self):   # kirishima-mio: ears are in the hair
        m = find_parts([L("face", "face", (827, 89, 1213, 482))])
        self.assertEqual(m.ears, [])
        self.assertTrue(any("耳" in n for n in m.notes))

    def test_one_merged_ear_layer(self):   # raw See-through: both ears in one layer
        m = find_parts([L("face", "face", (0, 0, 100, 100)), L("ears", "ears", (-10, 40, 110, 60))])
        self.assertEqual(m.ears, [])
        self.assertTrue(any("1 枚" in n for n in m.notes))

    def test_no_face(self):
        self.assertIsNone(find_parts([L("hair", "back_hair", (0, 0, 9, 9))]).face)


class RectOf(unittest.TestCase):
    def test_pads_and_rounds(self):
        self.assertEqual(rect_of([L("a", "face", (100, 200, 300, 400))], pad=0.5), (50, 150, 301, 301))


class RestChange(unittest.TestCase):
    def test_same_is_ok(self):
        a = np.zeros((10, 10, 4), np.uint8)
        self.assertEqual(rest_change(a, a.copy()), "")

    def test_change_outside_a_seam_fails(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 1
        self.assertIn("1 画素", rest_change(a, b))

    def test_small_change_on_a_seam_is_ok(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 40
        self.assertEqual(rest_change(a, b, seams=[(4, 4, 6, 6)]), "")

    def test_big_change_on_a_seam_fails(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 200
        self.assertIn("境目", rest_change(a, b, seams=[(4, 4, 6, 6)]))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 失敗を確かめる**

Run: `$PY -m unittest tests.test_parts -v`
Expected: `ModuleNotFoundError: No module named 'finish.parts'`

- [ ] **Step 3: `finish/parts.py` を書く**

```python
"""部位さがし、描画の範囲、正面が変わっていないかの判定。MCP を使わない計算だけ。"""
from types import SimpleNamespace

import numpy as np


def cx(layer):
    b = layer["bounds"]
    return (b[0] + b[2]) / 2


def area(layer):
    b = layer["bounds"]
    return (b[2] - b[0]) * (b[3] - b[1])


def find_parts(layers):
    """face: the face fill (the layer named "face", else the biggest face-role layer).
    ears: two ear layers, viewer left first, or [] (with a note). lines: the contour beside each ear when it is
    already its own layer ("…line…ear…", face role), keyed "L"/"R" by which side of the face it sits on."""
    faces = [l for l in layers if l.get("role") == "face"]
    face = next((l for l in faces if l["name"] == "face"), None) or max(faces, key=area, default=None)
    ears = sorted((l for l in layers if l.get("role") == "ears"), key=cx)
    notes = []
    if not ears:
        notes.append("耳のレイヤーが無い（髪の中など）ので、耳と輪郭線は飛ばします")
    elif len(ears) == 1:
        notes.append("耳が左右で 1 枚にまとまっているので、耳と輪郭線は飛ばします（PSD で左右に分けると直せます）")
        ears = []
    elif len(ears) > 2:
        notes.append(f"耳のレイヤーが {len(ears)} 枚あるので、耳と輪郭線は飛ばします")
        ears = []
    lines = {}
    if face is not None:
        for l in faces:
            n = l["name"].lower()
            if l is not face and "line" in n and "ear" in n:
                lines["L" if cx(l) < cx(face) else "R"] = l
    return SimpleNamespace(face=face, ears=ears, lines=lines, notes=notes)


def rect_of(layers, pad=0.35):
    """Canvas rect (left, top, width, height), whole pixels, around the layers' bounds, grown by `pad` of their size."""
    b = np.array([l["bounds"] for l in layers], float)
    x0, y0 = b[:, :2].min(0)
    x1, y1 = b[:, 2:].max(0)
    px, py = (x1 - x0) * pad / 2, (y1 - y0) * pad / 2
    return int(x0 - px), int(y0 - py), int(x1 - x0 + 2 * px) + 1, int(y1 - y0 + 2 * py) + 1


def rest_change(a, b, seams=(), tol=64):
    """'' when the front view did not change. Pixels inside a seam box (x0, y0, x1, y1 in image px: where a split line
    layer meets the face, grown by 1 px) may differ by up to `tol` (texture filtering at the seam); nothing else may."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(-1)
    seam = np.zeros(d.shape, bool)
    for x0, y0, x1, y1 in seams:
        seam[max(int(y0) - 1, 0):int(y1) + 1, max(int(x0) - 1, 0):int(x1) + 1] = True
    n = int((d[~seam] > 0).sum())
    if n:
        return f"正面の見た目が変わりました（{n} 画素）"
    if d.max(initial=0) > tol:
        return f"線の境目の差が大きすぎます（最大 {int(d.max())}）"
    return ""
```

- [ ] **Step 4: 通ることを確かめる**

Run: `$PY -m unittest tests.test_parts -v`
Expected: 10 tests OK

- [ ] **Step 5: 差分を確かめる**（コミットしない）

---

### Task 3: 輪郭線を取り出す計算（`finish/line.py` の前半）

**Files:**
- Create: `finish/line.py`
- Test: `tests/test_line.py`

- [ ] **Step 1: 失敗するテストを書く**

```python
import unittest
import numpy as np
from scipy import ndimage
from finish.line import split_line, opacity_at, LUMA

SKIN, INK = (230, 200, 190), (60, 40, 40)


def face_img():
    """An oval face: skin, a ~3 px dark contour, and a soft 1 px rim outside it (alpha 128)."""
    yy, xx = np.mgrid[:120, :120]
    r = np.hypot((xx - 60) / 45, (yy - 60) / 55)
    f = np.zeros((120, 120, 4), np.float32)
    f[r <= 1] = (*SKIN, 255)
    f[(r <= 1) & (r > 0.93)] = (*INK, 255)
    f[(r > 1) & (r <= 1.02)] = (*INK, 128)
    return f


class SplitLine(unittest.TestCase):
    def setUp(self):
        self.face = face_img()
        self.new, self.line = split_line(self.face, (50, 70), "L")
        self.take = self.line[..., 3] == 255
        self.changed = (self.new != self.face).any(-1)

    def test_line_over_new_face_gives_the_face_back_exactly(self):
        out = np.where(self.take[..., None], self.line, self.new)
        self.assertTrue(np.array_equal(out, self.face))

    def test_line_is_only_beside_the_ear_on_that_side(self):
        ys, xs = np.nonzero(self.take)
        self.assertGreater(len(ys), 20)
        self.assertTrue((ys >= 48).all() and (ys < 72).all() and (xs < 60).all())   # the ear's rows, plus the 2 px ring
        self.assertTrue(set(np.unique(self.line[..., 3])) <= {0.0, 255.0})

    def test_face_alone_shows_skin_there(self):
        self.assertGreater(self.changed.sum(), 20)
        self.assertTrue((self.new[self.changed, :3] @ LUMA > 150).all())

    def test_line_layer_edge_sits_over_untouched_pixels(self):
        # the renderer softens the line layer's edge; under that edge the face must still be the original
        ring = ndimage.binary_dilation(self.changed, iterations=2) & (self.face[..., 3] >= 255)
        self.assertTrue(self.take[ring].all())

    def test_other_side_and_soft_rim_untouched(self):
        self.assertTrue(np.array_equal(self.new[:, 61:], self.face[:, 61:]))
        rim = self.face[..., 3] == 128
        self.assertTrue(np.array_equal(self.new[rim], self.face[rim]))

    def test_right_side(self):
        new, line = split_line(self.face, (50, 70), "R")
        xs = np.nonzero(line[..., 3])[1]
        self.assertTrue(len(xs) > 20 and (xs > 60).all())


class OpacityAt(unittest.TestCase):
    def test_fades_on_the_near_side_only(self):
        self.assertEqual([opacity_at(x, 1) for x in (-45, -15, 0, 15, 30, 45)], [1.0, 1.0, 1.0, 0.5, 0.0, 0.0])
        self.assertEqual([opacity_at(x, -1) for x in (-30, -15, 15)], [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 失敗を確かめる**

Run: `$PY -m unittest tests.test_line -v`
Expected: `ModuleNotFoundError: No module named 'finish.line'`

- [ ] **Step 3: `finish/line.py` の前半を書く**

```python
"""耳の横の輪郭線：手前側で角度 X 15 で半分、30 で消す（顎の線が耳たぶで終わる）。
線が別のレイヤーに無いとき（See-through の顔は線と塗りが 1 枚）は、顔のレイヤーから取り出して足す。"""
import base64, io

import numpy as np
from PIL import Image
from scipy import ndimage

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
KEYS = (-45, -30, -15, 0, 15, 30, 45)
FADE = ((0, 1.0), (15, 0.5), (30, 0.0))


def split_line(face, rows, side, band=0.03):
    """face: the face layer's own pixels, (H, W, 4) float RGBA 0..255. rows: (y0, y1), the ear's rows in that image.
    side: "L" or "R", the half of the face (as seen). Returns (new_face, line):
    line = the contour there, copied as is and fully opaque, only where the face is fully opaque;
    new_face = the face with those pixels painted with the nearest skin.
    An opaque copy over anything gives the original back, so line over new_face == face, exactly."""
    H, W = face.shape[:2]
    fa = face[..., 3] > 128
    fx = np.nonzero(fa.any(0))[0]
    mid, fw = (fx[0] + fx[-1]) / 2, fx[-1] - fx[0]
    inside = ndimage.distance_transform_edt(fa)          # distance to the face's outer edge
    B = max(4.0, fw * band)                               # how far in from the edge the contour can be
    lum = face[..., :3] @ LUMA
    skin = np.median(lum[inside > 3 * B])
    zone = np.zeros((H, W), bool)
    zone[max(rows[0], 0):max(rows[1], 0)] = True
    if side == "L":
        zone[:, int(mid):] = False
    else:
        zone[:, :int(mid)] = False
    zone &= fa & (inside <= B)
    line = np.zeros_like(face)
    if not zone.any():
        return face.copy(), line
    dark = np.percentile(lum[zone], 5)
    ink = np.clip((skin - lum) / max(skin - dark, 1.0), 0, 1)        # how much of a line each pixel is
    take = (ink * zone > 0.2) & (face[..., 3] >= 255)     # clearly line (a faint blush stays in the face)
    # the line layer also carries a 2 px ring of untouched pixels: the renderer softens a layer's edge, and under
    # that soft edge the face must still be the original, or the repainted skin shows through at rest
    keep = ndimage.binary_dilation(take, iterations=2) & (face[..., 3] >= 255)
    line[keep] = face[keep]
    src = fa & (ink < 0.05) & (inside > 1)                # skin to borrow from: light pixels anywhere on the face
    _, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
    new = face.copy()
    new[take, :3] = face[iy, ix, :3][take]
    return new, line


def opacity_at(x, near_sign):
    """The contour line's opacity at AngleX key x: fades on the near side (x * near_sign > 0), 1 elsewhere."""
    if x * near_sign <= 0:
        return 1.0
    return float(np.interp(abs(x), [a for a, _ in FADE], [v for _, v in FADE]))


def fade(p, layer_id, sign, xmax):
    """Opacity keys on a layer's own mesh along AngleX: half at 15, gone at 30, where x * sign > 0.
    (Keys on the mesh survive a modifier rebuild; keys on psd2live's generated warps do not take.)"""
    p.edit("keyform_apply", {"changes": [
        {"op": "set", "target": p.mesh_of(layer_id), "key": {"ParamAngleX": float(x)},
         "channels": {"opacity": opacity_at(x, sign)}} for x in KEYS if abs(x) <= xmax]})


def png64(a):
    b = io.BytesIO()
    Image.fromarray(np.asarray(a).round().clip(0, 255).astype(np.uint8)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()
```

- [ ] **Step 4: 通ることを確かめる**

Run: `$PY -m unittest tests.test_line -v`
Expected: 6 tests OK

- [ ] **Step 5: 差分を確かめる**（コミットしない）

---

### Task 4: 輪郭線をプロジェクトに入れる（`finish/line.py` の後半）

**Files:**
- Modify: `finish/line.py`（末尾に足す）

- [ ] **Step 1: `apply_lines` を足す**

```python
def apply_lines(p, m, log, tmp):
    """Split the contour beside each ear out of the face (if it isn't its own layer yet) and key its fade.
    m: find_parts() result plus .near ({"L": ±1, "R": ±1}) and .xmax. tmp: a folder for the line PNGs.
    Returns the layers it added (for the front-view check)."""
    if not m.ears:
        return []
    added = []
    todo = [(s, e) for s, e in zip("LR", m.ears) if s not in m.lines]
    if todo:
        tex = p.call("layer_get_texture", {"layer_id": m.face["id"]})
        if tex["native_density"] != {"x": 1.0, "y": 1.0}:
            log("耳の横の輪郭線：顔のレイヤーの解像度がキャンバスと違うので飛ばしました")
            return []
        W, H = tex["raster"]["width"], tex["raster"]["height"]
        rx, ry = tex["canvas_rect"]["left"], tex["canvas_rect"]["top"]
        face = p.image("view_render_layer", {"layer_id": m.face["id"], "target_long_edge": max(W, H),
                                             "max_bytes": 16777216}).astype(np.float32)
        if face.shape[:2] != (H, W):
            log("耳の横の輪郭線：顔の画素を元の大きさで読めなかったので飛ばしました")
            return []
        new, lines = face, {}
        for side, ear in todo:
            new, lines[side] = split_line(new, (int(ear["bounds"][1] - ry), int(ear["bounds"][3] - ry)), side)
        lines = {s: a for s, a in lines.items() if (a[..., 3] > 0).any()}
        if not lines:
            log("耳の横の輪郭線：顔の縁に線が見つからなかったので飛ばしました")
            return []
        p.edit("layer_replace_image", {"layer_id": m.face["id"], "png_base64": png64(new)})
        parent = p.inspect(scope="objects", target=p.mesh_of(m.face["id"]))["parent"]
        for side, a in lines.items():
            ys, xs = np.nonzero(a[..., 3])
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            name = f"face line ear-{side.lower()}"
            f = tmp / f"{name}.png"
            Image.fromarray(a[y0:y1, x0:x1].astype(np.uint8)).save(f)
            p.edit("layer_import_images", {"paths": [str(f.resolve())], "parent_deformer_id": parent,
                                           "anchor_layer_id": m.face["id"], "in_front": True,
                                           "at": [rx + (x0 + x1) / 2, ry + (y0 + y1) / 2]})
            m.lines[side] = next(l for l in p.layers() if l["name"] == name)
            added.append(m.lines[side])
        log(f"耳の横の輪郭線：顔から線を取り出して {len(added)} 枚のレイヤーにしました")
    for side, lay in m.lines.items():
        fade(p, lay["id"], m.near[side], m.xmax)
    log("耳の横の輪郭線：手前側で角度 X 15 で半分、30 で消えるようにしました")
    return added
```

- [ ] **Step 2: 単体テストが今も通ることを確かめる**

Run: `$PY -m unittest discover -s tests -v`
Expected: 16 tests OK（動かす確認は Task 7 でまとめて）

- [ ] **Step 3: 差分を確かめる**（コミットしない）

---

### Task 5: 耳（`finish/ears.py`）

**Files:**
- Create: `finish/ears.py`
- Test: `tests/test_ears.py`

- [ ] **Step 1: 失敗するテストを書く**

```python
import unittest
import numpy as np
from finish.ears import visible_width


class VisibleWidth(unittest.TestCase):
    def test_mean_width_not_covered_by_the_face(self):
        ear = np.zeros((10, 20), bool); ear[2:8, 2:10] = True     # 6 rows, 8 px wide
        face = np.zeros((10, 20), bool); face[:, 6:] = True        # covers the inner 4 px
        self.assertEqual(visible_width(ear, face), 4.0)

    def test_hidden_or_missing_ear(self):
        ear = np.zeros((10, 20), bool); ear[2:8, 2:10] = True
        self.assertEqual(visible_width(ear, np.ones((10, 20), bool)), 0.0)
        self.assertEqual(visible_width(np.zeros((10, 20), bool), np.zeros((10, 20), bool)), 0.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: 失敗を確かめる**

Run: `$PY -m unittest tests.test_ears -v`
Expected: `ModuleNotFoundError: No module named 'finish.ears'`

- [ ] **Step 3: `finish/ears.py` を書く**

```python
"""耳：奥の耳は頬の裏へ隠す（不透明度のキー。15° で半分、30° で消える）。手前の耳は輪郭から離さず、見える幅を正面と同じに保つ
（耳ごとのワープを角度 X のキーで横に動かす）。3D どおりに耳を離すと「耳が顔から離れて見える」ので、そうしない。"""
import itertools

import numpy as np

from .line import fade
from .p2l import P2LError

TOL = 0.08            # while fitting one key: visible width within 8% of the front view
OK = (0.82, 1.18)     # what counts as fitted (the rule found on the first character)


def visible_width(ear, face):
    """Mean width (px) of the ear where the face does not cover it. ear, face: (H, W) bool masks."""
    rows = int(ear.any(1).sum())
    return float((ear & ~face).sum()) / rows if rows else 0.0


def near_signs(p, m):
    """Which ear comes forward for AngleX > 0. The face moves toward where it turns; the ear on the other side is near."""
    def cx(x):
        return np.nonzero(p.render(m.rect, [m.face["id"]], {"ParamAngleX": float(x)}, edge=512)[..., 3] > 128)[1].mean()
    left_near = cx(m.xmax) > cx(0)
    return {"L": 1 if left_near else -1, "R": -1 if left_near else 1}


def far_ear(p, m, log):
    """The far ear fades like the contour line. psd2live's own fade (earFade, keyed only at 0 and 45) still
    leaves the far ear at about 40 % at 30 degrees, even at earFade 100."""
    for side, ear in zip("LR", m.ears):
        fade(p, ear["id"], -m.near[side], m.xmax)
    log("奥の耳：角度 X 15 で半分、30 で消えるようにしました")


def ear_warp(p, ear_layer_id):
    """The warp the ear mesh hangs from, if it is keyed on AngleX (psd2live: "Left/Right Ear Occlusion")."""
    parent = p.inspect(scope="objects", target=p.mesh_of(ear_layer_id)).get("parent")
    if not parent:
        return None
    try:
        w = p.inspect(scope="objects", target="warp:" + parent)
    except P2LError:
        return None
    return w if "ParamAngleX" in (w.get("axes") or {}) else None


def near_ear(p, m, side, log):
    name = "画面の左の耳" if side == "L" else "画面の右の耳"
    ear = m.ears[0 if side == "L" else 1]
    w = ear_warp(p, ear["id"])
    if w is None:
        log(f"手前の耳（{name}）：耳を動かすワープが無いので飛ばしました")
        return

    def width(x):
        pose = {"ParamAngleX": float(x)}
        face = p.render(m.rect, [m.face["id"]], pose)[..., 3] > 128
        return visible_width(p.render(m.rect, [ear["id"]], pose)[..., 3] > 128, face)

    w0 = width(0)
    if w0 < 2:
        log(f"手前の耳（{name}）：正面で耳がほとんど見えていないので飛ばしました")
        return
    out = -1.0 if side == "L" else 1.0                    # outward on screen
    axes = w["axes"]
    others = [a for a in axes if a != "ParamAngleX"]
    combos = [dict(zip(others, v)) for v in itertools.product(*(axes[a] for a in others))]

    def move(x, d):   # the same sideways move at every AngleY / lean key of this AngleX key
        p.edit("rig_deform", {"changes": [{"target": w["target"], "key": {"ParamAngleX": float(x), **c},
                                           "operations": [{"type": "translate", "delta": [out * d, 0.0]}]}
                                          for c in combos]})

    report, bad = [], False
    for x in [x for x in axes["ParamAngleX"] if x * m.near[side] > 0]:
        cur = width(x)
        d = 0.02 if cur < w0 else -0.02                   # a small first step toward the front-view width
        for _ in range(6):
            if abs(cur / w0 - 1) <= TOL:
                break
            move(x, d)
            new = width(x)
            if abs(new - cur) > 0.5 and (new - cur) / d > 0:
                d = (w0 - new) / ((new - cur) / d)        # secant: the response to the last step
            else:
                d *= 2                                    # no measurable response yet (still hidden / detached)
            cur, d = new, float(np.clip(d, -0.3, 0.3))
        r = cur / w0
        bad |= not (OK[0] <= r <= OK[1])
        report.append(f"{x:+g}°:{r:.2f}")
    log(f"手前の耳（{name}）：見える幅（正面を 1）{' '.join(report)}"
        + ("  ← 0.82〜1.18 に入らなかった角度があります。比較画像で確かめてください" if bad else ""))
```

- [ ] **Step 4: 通ることを確かめる**

Run: `$PY -m unittest discover -s tests -v`
Expected: 18 tests OK

- [ ] **Step 5: 差分を確かめる**（コミットしない）

---

### Task 6: 入口（`finish/__main__.py` と `仕上げ.bat`）

**Files:**
- Create: `finish/__main__.py`
- Create: `仕上げ.bat`

- [ ] **Step 1: `windows-deliverable` スキルを読む**（.bat の文字コードとダブルクリックの落とし穴）

- [ ] **Step 2: `finish/__main__.py` を書く**

```python
"""仕上げツール v1：psd2live で開いているモデルの耳と、耳の横の輪郭線を、顔を回したときに自然に見えるように直す。
ダブルクリックは 仕上げ.bat。エージェントからは  python -m finish [--port 23871] [--token T] [--parts ears,line]"""
import argparse, os, sys, time, urllib.error
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .ears import far_ear, near_ear, near_signs
from .line import apply_lines
from .p2l import P2L, P2LError, ROOT
from .parts import find_parts, rect_of, rest_change

TOKEN_FILE = ROOT / ".mcp_token"      # .gitignore に入っている
NO_APP = ("psd2live につながりません。psd2live を開き、設定 → MCP で「MCP サービスを有効にする」に印を付けて"
          "「適用して再起動」を押してから、もう一度実行してください（ポートは 23871）。")


def token(arg):
    if arg:
        return arg
    if os.environ.get("P2L_TOKEN"):
        return os.environ["P2L_TOKEN"]
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    print("初回だけ：psd2live の 設定 → MCP にある「アクセストークン」をコピーして、ここに貼り付けて Enter を押してください。")
    try:
        t = input("トークン> ").strip()
    except EOFError:      # no console (an agent): --token or P2L_TOKEN is the way
        t = ""
    if not t:
        print("トークンが無いので終わります（--token か環境変数 P2L_TOKEN でも渡せます）。")
        sys.exit(2)
    TOKEN_FILE.write_text(t, encoding="utf-8")
    return t


def poses(xmax, ymax):
    xs = [-xmax, -xmax * 2 / 3, -xmax / 3, 0, xmax / 3, xmax * 2 / 3, xmax]
    return [{"ParamAngleX": x} for x in xs] + [{"ParamAngleX": -xmax, "ParamAngleY": ymax},
                                               {"ParamAngleX": xmax, "ParamAngleY": ymax}]


def compare(before, after, path):
    h = max(before.shape[0], after.shape[0])
    im = Image.new("RGB", (before.shape[1] + after.shape[1] + 20, h + 40), (30, 30, 30))
    for x, a, t in ((0, before, "BEFORE"), (before.shape[1] + 20, after, "AFTER")):
        im.paste(Image.fromarray(a).convert("RGB"), (x, 40))
        ImageDraw.Draw(im).text((x + 10, 12), t, fill=(255, 255, 255))
    im.save(path)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m finish", description="耳と、耳の横の輪郭線を仕上げる")
    ap.add_argument("--port", type=int, default=23871)
    ap.add_argument("--token", help="psd2live の MCP のアクセストークン（省くと保存したものか、聞く）")
    ap.add_argument("--parts", default="ears,line", help="ears（耳）と line（耳の横の輪郭線）。カンマ区切り")
    ap.add_argument("--out", help="比較画像の置き場所（省くと work/finish/<日時>）")
    ap.add_argument("--open", help="テスト用：このプロジェクトを開いてから仕上げる（保存していない変更は捨てる）")
    ap.add_argument("--no-view", action="store_true", help="終わったあと比較画像を開かない")
    a = ap.parse_args(argv)
    parts = set(a.parts.split(","))
    try:
        p = P2L(a.port, token(a.token))
    except urllib.error.HTTPError as e:
        if e.code == 401:
            TOKEN_FILE.unlink(missing_ok=True)
            print("トークンが違いました。もう一度実行して、psd2live の 設定 → MCP のトークンを貼り直してください。")
            return 2
        raise
    except OSError:
        print(NO_APP)
        return 2
    if a.open:
        p.edit("project_open", {"path": str(Path(a.open).resolve()), "discard_unsaved": True})
    ins = p.inspect()
    if not ins.get("loaded"):
        print("psd2live でモデルを開いてから、もう一度実行してください。")
        return 2
    L = p.layers()
    m = find_parts(L)
    for n in m.notes:
        print(n)
    if m.face is None:
        print("顔のレイヤー（役割 face）が見つからないので、何もしませんでした。")
        return 2
    if not m.ears:
        print("直せるところが無かったので、何も変えていません。")
        return 0
    params = {q["id"]: q for q in p.call("workspace_overview", {})["parameters"]["items"]}
    m.xmax = float(params.get("ParamAngleX", {}).get("max", 30.0))
    ymax = float(params.get("ParamAngleY", {}).get("max", 30.0))
    m.rect = rect_of([m.face] + m.ears)
    out = Path(a.out) if a.out else ROOT / "work/finish" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    ids = [l["id"] for l in L]
    start = ins["history_node_id"]
    p.edit("history_annotation_put", {"node_id": start, "title": "仕上げの前", "note": "", "hidden": False})
    before = p.sheet(m.rect, ids, poses(m.xmax, ymax))
    edge = max(m.rect[2], m.rect[3])                     # about 1 image px per canvas px
    rest0 = p.render(m.rect, ids, {}, edge=edge)
    added = []
    try:
        if m.ears:
            m.near = near_signs(p, m)
        if "ears" in parts and m.ears:
            far_ear(p, m, print)
            for side in "LR":
                near_ear(p, m, side, print)
        if "line" in parts and m.ears:
            added = apply_lines(p, m, print, out)
        rest1 = p.render(m.rect, ids + [l["id"] for l in added], {}, edge=edge)
        k = rest1.shape[1] / m.rect[2]
        seams = [((l["bounds"][0] - m.rect[0]) * k, (l["bounds"][1] - m.rect[1]) * k,
                  (l["bounds"][2] - m.rect[0]) * k, (l["bounds"][3] - m.rect[1]) * k) for l in added]
        bad = rest_change(rest0, rest1, seams)
        if bad:
            raise P2LError(bad)
    except Exception as e:
        p.edit("history_checkout", {"node_id": start})
        print(f"うまくいかなかったので、仕上げの前に戻しました：{e}")
        return 1
    after = p.sheet(m.rect, ids + [l["id"] for l in added], poses(m.xmax, ymax))
    compare(before, after, out / "compare.png")
    x = m.xmax
    print(f"比較画像：{out / 'compare.png'}（左が前、右が後。A〜G は角度 X {-x:g}〜{x:g}、H・I は上を向いて左右）")
    print("気に入ったら psd2live で保存してください（Ctrl+S）。戻すときは、psd2live の履歴で「仕上げの前」を選びます。")
    if not a.no_view and os.name == "nt":
        os.startfile(out / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 3: `仕上げ.bat` を書く**（中身は ASCII だけ。日本語の案内は Python が出す）

```bat
@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (py -3 -m finish %*) else (python -m finish %*)
pause
```

- [ ] **Step 4: ヘルプが出ることを確かめる**

Run: `$PY -m finish --help`
Expected: 使い方の一覧（`--port` `--token` `--parts` `--out` `--open` `--no-view`）

- [ ] **Step 5: 差分を確かめる**（コミットしない）

---

### Task 7: 5 体で動かして確かめる

**Files:**（直すところが出たら、そのファイル）

- [ ] **Step 1: ヘッドレスのサーバー（コンパクト）を起動する**（前提の手順）

- [ ] **Step 2: 5 体を順に仕上げる**

```bash
for n in tml ds star_lan kirishima-mio ours; do
  echo "=== $n"
  $PY -m finish --port 24391 --token "$TOK" --open "../../work/p0/proj/$n.psd2live" --out "../../work/finish/$n" --no-view
  echo "exit $?"
done
```

Expected:
- tml・ds・star_lan・ours：`exit 0`。奥の耳は 15° で半分・30° で消える、手前の耳は角度ごとの比が 0.82〜1.18、輪郭線（ours は「取り出し」なしでキーだけ）。
- kirishima-mio：「耳のレイヤーが無い…飛ばします」「何も変えていません」と出て `exit 0`、比較画像も作らない。
- 「仕上げの前に戻しました」が出たら、その原因を直してからやり直す（systematic-debugging スキル）。

- [ ] **Step 3: 比較画像を見る**（`../../work/finish/<名前>/compare.png`）

確かめること：
- 奥の耳が 30° から見えない。
- 手前の耳が顔の輪郭から離れず、隠れもしない。
- 耳の横の輪郭線が手前側で薄くなり、顎の線が耳たぶで終わって見える。線がその場に残る（顔について行かない）ことがない。
- 正面（D）が前後で同じ。

- [ ] **Step 4: 0 段目の測り方で数字を取り直す**（耳の見えている量。奥の耳が 45° で 0 近く、手前の耳が正面の量から大きく減らない）

- [ ] **Step 5: サーバーを止める**（自分で起動した PSD2Live.exe だけ）

- [ ] **Step 6: 差分を確かめる**（コミットしない）

---

### Task 8: README に使い方を足す

**Files:**
- Modify: `README.md`（「手順」の「S2」のあとに「仕上げ」の節を足す）

- [ ] **Step 1: 節を足す**

```markdown
### 仕上げ（耳と、耳の横の輪郭線）

psd2live の自動リグは、顔を回すと奥の耳が出てきて、手前の耳が隠れます（作例 4 体すべて。`docs/design/2026-12-05-phase0-findings.md`）。仕上げツールで、Live2D の定番の見え方に直せます。

1. psd2live でモデルを開く。
2. psd2live の 設定 → MCP で「MCP サービスを有効にする」に印を付け、「適用して再起動」を押す。
3. `仕上げ.bat` をダブルクリック。初回だけ、同じ画面の「アクセストークン」を貼り付ける。
4. 前後の比較画像が開く。気に入ったら psd2live で保存（Ctrl+S）。戻すときは psd2live の履歴で「仕上げの前」を選ぶ。

直すもの：奥の耳（頬の裏へ隠す）、手前の耳（輪郭から離さない）、耳の横の輪郭線（手前側で薄くする）。エージェントからは `python -m finish --help`。
```

- [ ] **Step 2: 公開してはいけない文字列が無いことを確かめる**

作者の名前・メール・PC のユーザー名・キャラ名を、リポジトリの外に置いた 1 行 1 語のファイル（例：`../private_words.txt`）に書いておき、それで探す。公開物には、探す文字列そのものを書かない。

Run: `grep -rnFf ../private_words.txt . || echo clean`
Expected: `clean`

- [ ] **Step 3: 差分を確かめる**（コミットしない。作者に見てもらう）
