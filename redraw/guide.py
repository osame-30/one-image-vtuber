"""下絵を作る：パーツごとのフォルダに、塗る範囲の画像（guide.png・guide_zoom.png）、マスク（mask.png）、
手順書（手順.txt。メモ帳で開ける）と、描いた絵を入れる in フォルダを作る。"""
import json

import numpy as np
from PIL import Image
from scipy import ndimage

from .masks import MAKERS

RED, BLUE = (255, 0, 0), (0, 90, 255)
PIXAI = "https://pixai.art/ja/generator/image/editor"
BASE = "元の絵.png"

# folder, title, mask, prompt, strength, checked on the author's character. One open mouth (あ) only: psd2live makes
# the vowels from it and has no use for more mouth pictures.
PARTS = [
    ("eyes_closed", "閉じ目", "eyes", "closed eyes, eyelashes, gentle smile, soft anime illustration", 0.8, False),
    ("mouth_a", "口「あ」", "mouth", "open mouth, smile, upper teeth, tongue, mouth interior, soft anime illustration", 0.8, True),
    ("forehead", "前髪の下のおでこ", "forehead",
     "forehead, hairline, hair pulled back, eyebrows fully visible, soft anime illustration", 0.85, True),
]
PICK = {
    "eyes": "目の位置と大きさが元の絵と同じで、閉じた線が目の下半分あたりにあるものを選びます。",
    "mouth": "口の真ん中が鼻の下にあり、横幅が元の閉じた口とだいたい同じものを選びます。",
    "forehead": "前髪が少し残っていても、おでこと眉が見えていれば使えます。完全に消えた 1 枚を探して粘らなくて大丈夫です。",
}
RULE, THIN = "=" * 70, "-" * 70


def card(title, kind, prompt, strength, checked):
    how = "作者のキャラで確かめた設定" if checked else "まだ確かめていない目安。うまくいかなければ「調整」を見てください"
    return f"""{RULE}
  {title} を PixAI で描き直す
{RULE}

やることは 4 つです。

  1. PixAI の「リペイント」の画面を開く
       {PIXAI}
  2. 絵を読み込む：ひとつ上のフォルダにある「{BASE}」
  3. guide.png（拡大したものは guide_zoom.png）の赤い所を、投げ縄ツールで
     なぞって塗る。青い所（塗ってはいけない所）は塗らない。
     赤より少しはみ出すのは大丈夫です
  4. 下の設定で描かせ、気に入った絵をこのフォルダの「in」に保存する
     何枚入れても大丈夫です。取り込むときに 1 枚ずつ比べられます

全部のパーツが終わったら、「描き直し2_取り込み.bat」をダブルクリックします。

{THIN}
  設定（{how}）
{THIN}
  プロンプト            : {prompt}
  強度                  : {strength}
  クリエイティブ度      : 0.38
  構造保持              : オフ
  元画像の色味に合わせる: オン
  ぼかし                : 最初のまま（8）
  大きさ                : 変えない（拡大や切り抜きはしない）

{THIN}
  選び方
{THIN}
  {PICK[kind]}

{THIN}
  気をつけること
{THIN}
- プロンプトには、描いてほしいものだけを書きます。「〜なし」と書くと、その物が
  描かれてしまいます。
- 毎回「{BASE}」から始めます。描き直した絵を、次の描き直しの元にしないでください。
- 1 回で約 1,800 クレジットを使います（2026 年 11 月に作者が使ったとき）。
  毎日のログインでたまるクレジットで描けます。

{THIN}
  調整
{THIN}
- 元の絵がそのまま残る（口が開かない、前髪が消えない）→ 強度を 0.05 上げる
- まわりと色や線が合わない、別人の顔になる → 強度を 0.05 下げる
- 気に入らなければ、まず同じ設定でもう 1 回。設定を変えるのはその後です。
"""


def overlay(img, mask, keep):
    a = img.astype(float).copy()
    for m, c in ((mask, RED), (keep, BLUE)):
        if m is None or not m.any():
            continue
        a[m] = a[m] * 0.62 + np.array(c) * 0.38
        a[ndimage.binary_dilation(m, iterations=3) & ~m] = c
    return a.astype(np.uint8)


def write(out, base, L, meta):
    """Writes the base picture, face mask, and one folder per part. Returns [(folder, title, note)] (note: why skipped)."""
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(base).save(out / BASE)
    face = L.get("face")
    Image.fromarray(((face > 127) if face is not None else np.zeros(base.shape[:2], bool)).astype(np.uint8) * 255).save(out / "face.png")
    glasses = "eyewear" in L and (L["eyewear"] > 127).sum() > 50
    made, cache, meta["prompts"] = [], {}, {}
    for folder, title, kind, prompt, strength, checked in PARTS:
        if kind not in cache:
            cache[kind] = MAKERS[kind](L)
        m, keep, note = cache[kind]
        if m is None:
            made.append((folder, title, note))
            continue
        if glasses and kind in ("eyes", "forehead"):
            prompt += ", glasses"
        d = out / folder
        (d / "in").mkdir(parents=True, exist_ok=True)
        Image.fromarray(m.astype(np.uint8) * 255).save(d / "mask.png")
        g = overlay(base, m, keep)
        Image.fromarray(g).save(d / "guide.png")      # no text drawn: fonts crash some Pillow builds; 手順.txt explains
        ys, xs = np.nonzero(m | (keep if keep is not None else False))
        pad = max(40, int(0.07 * max(base.shape[:2])))
        box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, base.shape[1]), min(ys.max() + pad, base.shape[0]))
        z = Image.fromarray(g).crop(box)
        s = max(1, min(4, 900 // max(z.size)))
        z.resize((z.width * s, z.height * s), Image.LANCZOS).save(d / "guide_zoom.png")
        (d / "手順.txt").write_text(card(title, kind, prompt, strength, checked), encoding="utf-8-sig", newline="\r\n")
        meta["prompts"][folder] = [prompt, strength]          # for the automatic redraw (redraw auto)
        made.append((folder, title, ""))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return made
