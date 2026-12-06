import base64, io, json, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from redraw import auto
from redraw.guide import BASE


class Size(unittest.TestCase):
    def test_wide_area_is_drawn_wide_in_multiples_of_64(self):
        m = np.zeros((1536, 1024), bool)
        m[500:620, 250:780] = True                    # both eyes: wide
        w, h = auto.size_for(m)
        self.assertEqual((w % 64, h % 64), (0, 0))
        self.assertGreater(w, h)
        self.assertLess(abs(w * h - auto.AREA) / auto.AREA, 0.15)


class Run(unittest.TestCase):
    def test_each_part_gets_n_pictures_in_its_in_folder(self):
        sent = []

        def fake(url, path, body=None, timeout=0):
            sent.append(body)
            im = Image.new("RGB", (64, 48), (1, 2, 3))     # the WebUI's answer, at another size
            buf = io.BytesIO(); im.save(buf, "PNG")
            return {"images": [base64.b64encode(buf.getvalue()).decode()]}

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            Image.new("RGB", (100, 80), (200, 180, 170)).save(out / BASE)
            for f in ("eyes_closed", "mouth_a"):
                (out / f).mkdir()
                m = np.zeros((80, 100), np.uint8); m[30:40, 20:80] = 255
                Image.fromarray(m).save(out / f / "mask.png")
            (out / "meta.json").write_text(json.dumps({"prompts": {"eyes_closed": ["closed eyes", 0.8],
                                                                   "mouth_a": ["open mouth", 0.8]}}), encoding="utf-8")
            with mock.patch.object(auto, "post", fake):
                made = auto.run(out, n=2, log=lambda *_: None)
            self.assertEqual(sorted({f.parent.parent.name for f in made}), ["eyes_closed", "mouth_a"])
            self.assertEqual(len(made), 4)
            self.assertEqual(Image.open(made[0]).size, (100, 80))       # back at the picture's size for the import
        self.assertTrue(all(b["inpaint_full_res"] and b["denoising_strength"] == 0.8 for b in sent))
        self.assertIn("closed eyes", sent[0]["prompt"])
        self.assertEqual(sent[0]["inpainting_fill"], 1)                 # eyes: start from the picture
        self.assertIn("tongue out", sent[-1]["negative_prompt"])        # mouth

    def test_forehead_starts_from_the_colour_around_it(self):
        mask = Image.fromarray(np.pad(np.full((10, 20), 255, np.uint8), 20))
        b = auto.body(Image.new("RGB", mask.size), mask, "forehead", 0.85, 1, folder="forehead")
        self.assertEqual((b["inpainting_fill"], b["denoising_strength"]), (0, 0.95))
        self.assertIn("bangs", b["negative_prompt"])


if __name__ == "__main__":
    unittest.main()
