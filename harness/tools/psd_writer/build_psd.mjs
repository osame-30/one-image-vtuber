// Build a layered PSD (the form Photoshop writes, readable by Cubism / psd2live / Anime2.5DRig) from PNG layers.
//
// usage: node harness/tools/psd_writer/build_psd.mjs <layers.json> <out.psd>
// layers.json: { "width": W, "height": H,
//                "layers": [ { "name": "back hair", "file": "back_hair.png", "left": 0, "top": 0, "group": "Hair/Back", "hidden": false }, ... ] }
//   - order is back to front (first entry = bottom of the stack)
//   - "file" is relative to layers.json; the PNG may be full-canvas or cropped (place it with left/top)
//   - "group" nests with "/" (Cubism's face-deformer generation needs groups)
import fs from 'node:fs';
import path from 'node:path';
import { PNG } from 'pngjs';
import { writePsdBuffer } from 'ag-psd';

const [specPath, outPath] = process.argv.slice(2);
if (!specPath || !outPath) { console.error('usage: node build_psd.mjs <layers.json> <out.psd>'); process.exit(2); }
const spec = JSON.parse(fs.readFileSync(specPath, 'utf8'));
const base = path.dirname(specPath);
const W = spec.width, H = spec.height;

const comp = new Uint8ClampedArray(W * H * 4);              // straight-alpha "source over" composite
const root = { children: [] };
const groupOf = (p) => {
  let node = root;
  for (const name of (p || '').split('/').filter(Boolean)) {
    // reuse a group only while it is still the top of the stack; a later run with the same name gets its own
    // group, otherwise interleaved layers (Hair/Back ... Face ... Hair/Front) would all sink to the first run
    let g = node.children[node.children.length - 1];
    if (!(g && g.children && g.name === name)) { g = { name, children: [], opened: true }; node.children.push(g); }
    node = g;
  }
  return node;
};

let clipBase = new Float32Array(W * H);                     // alpha of the last non-clipping layer
for (const L of spec.layers) {
  const png = PNG.sync.read(fs.readFileSync(path.join(base, L.file)));
  const left = L.left ?? 0, top = L.top ?? 0;
  const imageData = { width: png.width, height: png.height, data: new Uint8ClampedArray(png.data) };
  // "clipping": true clips the layer to the one directly below, as Photoshop's clipping mask
  groupOf(L.group).children.push({ name: L.name, left, top, right: left + png.width, bottom: top + png.height,
                                   hidden: !!L.hidden, clipping: !!L.clipping, imageData });
  if (!L.clipping) clipBase.fill(0);
  if (L.hidden) continue;
  for (let y = 0; y < png.height; y++) {
    const cy = top + y; if (cy < 0 || cy >= H) continue;
    for (let x = 0; x < png.width; x++) {
      const cx = left + x; if (cx < 0 || cx >= W) continue;
      const s = (y * png.width + x) * 4, d = (cy * W + cx) * 4;
      let a = png.data[s + 3] / 255;
      if (L.clipping) a *= clipBase[cy * W + cx]; else clipBase[cy * W + cx] = a;
      if (a === 0) continue;
      const da = comp[d + 3] / 255, oa = a + da * (1 - a);
      for (let k = 0; k < 3; k++) comp[d + k] = (png.data[s + k] * a + comp[d + k] * da * (1 - a)) / oa;
      comp[d + 3] = oa * 255;
    }
  }
}

const psd = { width: W, height: H, children: root.children, imageData: { width: W, height: H, data: comp } };
const buf = writePsdBuffer(psd, { generateThumbnail: false });
const tmp = outPath + '.tmp';
fs.writeFileSync(tmp, buf);                                  // write-then-rename so a crash never leaves a half PSD
fs.renameSync(tmp, outPath);
console.log(`${outPath}: ${W}x${H}, ${spec.layers.length} layers, ${(buf.length / 1e6).toFixed(1)} MB`);
