// Self-check for voice.js: synthetic vowels registered at one pitch must be recognised at others.
import { analyze, average, classify, VOWELS } from "./voice.js";
import assert from "node:assert";
const SR = 48000, N = 2048;
const FORMANTS = { a: [750, 1180, 2600], i: [300, 2200, 3000], u: [350, 1250, 2300], e: [480, 1850, 2550], o: [500, 850, 2500] };
const BW = [80, 100, 150];
function vowel(v, f0, gain = 0.3, noise = 0, seed = 1) {
  let s = seed; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const out = new Float32Array(N), phase = rnd() * 3;
  for (let h = 1; h * f0 < 7500; h++) {
    const f = h * f0;
    let amp = 1 / h; // glottal tilt
    FORMANTS[v].forEach((F, j) => (amp *= 1 / Math.hypot(1 - (f / F) ** 2, (f * BW[j]) / F ** 2)));
    for (let t = 0; t < N; t++) out[t] += amp * Math.sin((2 * Math.PI * f * t) / SR + phase * h);
  }
  const peak = out.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  return out.map((x) => (x / peak) * gain + noise * rnd());
}
// loudness: a full-scale sine is -3 dBFS
const sine = Float32Array.from({ length: N }, (_, t) => Math.sin((2 * Math.PI * 440 * t) / SR));
assert(Math.abs(analyze(sine, SR).db + 3.01) < 0.1, "dB of a full-scale sine");
// register at ~120 Hz (several frames, slight pitch wobble)
const reg = Object.fromEntries(VOWELS.map((v) => [v, average([115, 120, 125].map((f0, k) => analyze(vowel(v, f0, 0.3, 0.002, k + 1), SR).print))]));
let fails = 0;
for (const [f0, gain, noise] of [[120, 0.3, 0.002], [150, 0.1, 0.003], [100, 0.6, 0.01], [180, 0.05, 0.002]]) {
  const row = VOWELS.map((v) => {
    const w = classify(analyze(vowel(v, f0, gain, noise, 99), SR).print, reg);
    const best = VOWELS.reduce((a, b) => (w[a] > w[b] ? a : b));
    if (best !== v) fails++;
    return `${v}->${best}(${w[best].toFixed(2)})`;
  });
  console.log(`f0 ${f0} gain ${gain} noise ${noise}: ${row.join("  ")}`);
}
console.log(fails ? `FAILED ${fails}` : "all vowels recognised");
process.exit(fails ? 1 : 0);
