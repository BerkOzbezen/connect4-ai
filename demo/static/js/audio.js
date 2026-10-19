// All sound is synthesized with WebAudio -- no audio files. The
// AudioContext is only created on the first user gesture (browsers refuse
// to start it earlier); main.js calls ensureStarted() from its first
// pointerdown/keydown listener.

let ctx = null;
let masterGain = null;
let enabled = true;

export function setEnabled(value) {
  enabled = value;
  if (masterGain) masterGain.gain.value = enabled ? 1 : 0;
}

export function isEnabled() {
  return enabled;
}

function startAmbientRoomTone() {
  // Brown noise (integrated white noise), heavily low-passed and very quiet
  // -- a barely-audible room hum, not a sound effect.
  const bufferSize = ctx.sampleRate * 2;
  const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  let last = 0;
  for (let i = 0; i < bufferSize; i++) {
    const white = Math.random() * 2 - 1;
    last = (last + 0.02 * white) / 1.02;
    data[i] = last * 3.5;
  }
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.loop = true;
  const filter = ctx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 280;
  const gain = ctx.createGain();
  gain.gain.value = 0.015;
  source.connect(filter).connect(gain).connect(masterGain);
  source.start();
}

export function ensureStarted() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    masterGain = ctx.createGain();
    masterGain.gain.value = enabled ? 1 : 0;
    masterGain.connect(ctx.destination);
    startAmbientRoomTone();
  } else if (ctx.state === "suspended") {
    ctx.resume();
  }
}

/** Short filtered noise burst for a piece touching down (bounce or final
 * landing). `intensity` is 0..1, roughly proportional to impact speed. */
export function playClick(intensity = 0.5) {
  if (!ctx) return;
  const dur = 0.04 + 0.03 * intensity;
  const n = Math.max(1, Math.floor(ctx.sampleRate * dur));
  const buffer = ctx.createBuffer(1, n, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < n; i++) {
    data[i] = (Math.random() * 2 - 1) * (1 - i / n);
  }
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  const filter = ctx.createBiquadFilter();
  filter.type = "bandpass";
  filter.frequency.value = 700 + 1400 * intensity;
  filter.Q.value = 1.1;
  const gain = ctx.createGain();
  gain.gain.value = 0.12 + 0.5 * intensity;
  source.connect(filter).connect(gain).connect(masterGain);
  source.start();
}

function playChord(freqs, duration) {
  if (!ctx) return;
  const t0 = ctx.currentTime;
  for (const freq of freqs) {
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.value = freq;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, t0);
    gain.gain.linearRampToValueAtTime(0.1, t0 + 0.04);
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + duration);
    osc.connect(gain).connect(masterGain);
    osc.start(t0);
    osc.stop(t0 + duration + 0.05);
  }
}

export function playWinChord() {
  playChord([261.63, 329.63, 392.0, 523.25], 1.1); // C major
}

export function playLoseChord() {
  playChord([220.0, 261.63, 311.13, 392.0], 1.3); // A minor-ish, a bit somber
}
