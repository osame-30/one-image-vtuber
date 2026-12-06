// Voice -> mouth, the way VTube Studio's advanced lip sync (uLipSync) does it: every frame's MFCC
// "voice print" is compared with the owner's own registered あいうえお; loudness opens the mouth.
export const VOWELS = ["a", "i", "u", "e", "o"];
const N = 2048, HOP = N / 2, BANDS = 24, COEFFS = 12;
const HANN = Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)));

/** In-place radix-2 FFT of N complex values. */
function fft(re, im) {
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

const banks = new Map();
/** Triangular mel filters over 80-7000 Hz (where vowels live), as FFT bin positions [left, centre, right]. */
function melBank(sr) {
  if (!banks.has(sr)) {
    const mel = (f) => 2595 * Math.log10(1 + f / 700), hz = (m) => 700 * (10 ** (m / 2595) - 1);
    const lo = mel(80), hi = mel(7000);
    const bins = Array.from({ length: BANDS + 2 }, (_, i) => (hz(lo + ((hi - lo) * i) / (BANDS + 1)) * N) / sr);
    banks.set(sr, Array.from({ length: BANDS }, (_, b) => bins.slice(b, b + 3)));
  }
  return banks.get(sr);
}

/** Loudness (dBFS) and the length-1 MFCC voice print of one frame of N samples. */
export function analyze(frame, sr) {
  let power = 0;
  for (let i = 0; i < N; i++) power += frame[i] * frame[i];
  const re = Float32Array.from(frame, (x, i) => x * HANN[i]), im = new Float32Array(N);
  fft(re, im);
  const logE = melBank(sr).map(([l, c, r]) => {
    let e = 0;
    for (let k = Math.ceil(l); k < r; k++) e += (k < c ? (k - l) / (c - l) : (r - k) / (r - c)) * (re[k] * re[k] + im[k] * im[k]);
    return Math.log(e + 1e-12);
  });
  // DCT-II without c0 (overall loudness), so a print depends on the vowel, not on how loud it is.
  const mfcc = Array.from({ length: COEFFS }, (_, j) => logE.reduce((s, e, b) => s + e * Math.cos((Math.PI * (j + 1) * (b + 0.5)) / BANDS), 0));
  const norm = Math.hypot(...mfcc) || 1;
  return { db: 10 * Math.log10(power / N + 1e-12), print: mfcc.map((v) => v / norm) };
}

/** Mean of several prints, length 1 again: one registered vowel. */
export function average(prints) {
  const mean = prints[0].map((_, i) => prints.reduce((s, p) => s + p[i], 0) / prints.length);
  const norm = Math.hypot(...mean) || 1;
  return mean.map((v) => v / norm);
}

/** How much [print] sounds like each registered vowel; the weights sum to 1. */
export function classify(print, vowels) {
  const w = VOWELS.map((v) => {
    const d = Math.max(1e-3, 1 - vowels[v].reduce((s, x, i) => s + x * print[i], 0)); // cosine distance
    return 1 / (d * d);
  });
  const sum = w.reduce((a, b) => a + b, 0);
  return Object.fromEntries(VOWELS.map((v, i) => [v, w[i] / sum]));
}

// Collects HOP samples on the audio thread, which keeps running when the tab is in the background.
const TAP = `registerProcessor("tap", class extends AudioWorkletProcessor {
  buf = new Float32Array(${HOP}); n = 0;
  process([input]) {
    const ch = input[0];
    if (ch) for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === ${HOP}) { this.port.postMessage(this.buf); this.buf = new Float32Array(${HOP}); this.n = 0; }
    }
    return true;
  }
});`;

/** Calls onFrame(analysis) for every HOP samples of [source] (sample rate / 1024 times a second). */
export async function tapAudio(ctx, source, onFrame) {
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([TAP], { type: "text/javascript" })));
  const tap = new AudioWorkletNode(ctx, "tap");
  source.connect(tap).connect(ctx.destination); // the tap outputs silence
  const frame = new Float32Array(N);
  tap.port.onmessage = (e) => {
    frame.copyWithin(0, HOP);
    frame.set(e.data, HOP);
    onFrame(analyze(frame, ctx.sampleRate));
  };
}

/** Starts the mic; calls onFrame(analysis) about 47 times a second. Returns { stop }. */
export async function startMic(deviceId, onFrame) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { deviceId: deviceId ? { exact: deviceId } : undefined, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const ctx = new AudioContext();
  await tapAudio(ctx, ctx.createMediaStreamSource(stream), onFrame);
  return { stop: () => { stream.getTracks().forEach((t) => t.stop()); ctx.close(); } };
}
