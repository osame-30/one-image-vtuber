"""Build a self-contained Kaggle notebook that runs See-through at 1280 on a T4 for several seeds.

usage (from the repo root): python kaggle/make_notebook.py
writes kaggle/see-through_1280.ipynb (kept in the repo, so people without Python can upload it as it is).
Kaggle settings needed: Accelerator = GPU T4 x2, Internet = On, and the original image attached as a private input
(Input > Upload). Run with "Save Version > Save & Run All".
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [42, 1234, 2026]
RESOLUTION = 1280


cells = [
    ("markdown", "# See-through 1280 x 3 seeds (T4)\nSettings: **GPU T4 x2**, **Internet On**. Run via *Save Version → Save & Run All*. Output: `seethrough_out.zip`."),
    ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv\nimport sys, torch; print(sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"),
    ("code", """%%bash
set -e
cd /kaggle/working
git clone --depth 1 https://github.com/shitagaki-lab/see-through.git
cd see-through
pip install -q "diffusers==0.37.0" "transformers==5.0.0" "accelerate==1.13.0" "huggingface-hub==1.7.2" "tokenizers==0.22.2" \\
  "safetensors==0.7.0" einops==0.8.2 kornia==0.8.2 omegaconf==2.3.0 simple-parsing==0.1.8 "psd-tools[composite]==1.14.2" \\
  natsort==8.4.0 scikit-image opencv-python-headless pycocotools termcolor \\
  "timm @ git+https://github.com/huggingface/pytorch-image-models@6e3fdda39508db30766f9d9e6ec32380ebee8b8c"
pip install -q --no-deps -e ./common
ln -sf common/assets assets || true
pip list 2>/dev/null | grep -Ei '^(torch|diffusers|transformers|accelerate|huggingface-hub|psd-tools) '"""),
    ("code", """# T4 (Turing) has no native bf16: switch the pipeline to fp16 (same fix as the GMO write-up)
import re, pathlib
root = pathlib.Path('/kaggle/working/see-through')
changed = []
for p in root.rglob('*.py'):
    s = p.read_text(encoding='utf-8', errors='ignore')
    t = s.replace('torch.bfloat16', 'torch.float16').replace('"bf16"', '"fp16"').replace("'bf16'", "'fp16'")
    if t != s:
        p.write_text(t, encoding='utf-8'); changed.append(str(p.relative_to(root)))
print(len(changed), 'files patched'); print('\\n'.join(changed[:40]))"""),
    ("code", """# the image comes from a private Kaggle input (notebook > Input > Upload); kernel source must stay < 1 MB
import glob
from PIL import Image
src = sorted(f for e in ('webp', 'png', 'jpg', 'jpeg', 'WEBP', 'PNG', 'JPG', 'JPEG') for f in glob.glob(f'/kaggle/input/**/*.{e}', recursive=True))
print(src)
Image.open(src[0]).convert('RGB').save('/kaggle/working/input.png')
print(Image.open('/kaggle/working/input.png').size)"""),
    ("code", f"""import os, subprocess, time, json
os.chdir('/kaggle/working/see-through')
env = dict(os.environ, PYTHONPATH='/kaggle/working/see-through:/kaggle/working/see-through/common', CUDA_VISIBLE_DEVICES='0')
log = {{}}
for seed in {SEEDS}:
    t = time.time()
    out = f'/kaggle/working/out/seed{{seed}}'
    cmd = ['python', 'inference/scripts/inference_psd.py', '--srcp', '/kaggle/working/input.png', '--save_dir', out,
           '--seed', str(seed), '--resolution', '{RESOLUTION}', '--save_to_psd', '--group_offload', '--disable_progressbar']
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    log[seed] = {{'rc': r.returncode, 'sec': round(time.time() - t), 'tail': (r.stdout + r.stderr)[-3000:]}}
    print(seed, log[seed]['rc'], log[seed]['sec'], 's'); print(log[seed]['tail'][-1500:])
    if r.returncode != 0:
        break
json.dump(log, open('/kaggle/working/out/run_log.json', 'w'), indent=1)"""),
    ("code", """%%bash
cd /kaggle/working
find out -maxdepth 3 -name '*.psd' -o -maxdepth 1 -name 'run_log.json' | sort
zip -qr seethrough_out.zip out
ls -la seethrough_out.zip
rm -rf see-through"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
                 **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
out = HERE / "see-through_1280.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out, f"{out.stat().st_size / 1e6:.1f} MB")
