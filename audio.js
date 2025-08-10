// audio.js — Real-time /s/ detector for Snake game
// Exports: AudioSDetector with API start(), stop(), step() -> {state, moving}
//
// Design goals:
// - Detect correct /s/ (alveolar fricative) and reject interdental /s/ and /ʃ/.
// - Minimal external API; pure Web Audio + AnalyserNode.
// - Conservative thresholds; tuneable via constants below.

// ===== Constants you may tune =====
const HP_FREQ_HZ = 2000;     // high-pass to suppress voicing/low noise
const FFT_SIZE = 4096;       // freq resolution (4096 -> ~10.8 Hz @44.1k)
const SMOOTHING = 0.06;      // analyser smoothing (lower = faster)
const TARGET_BAND = [6500, 8000]; // "core" energy band for /s/
const AUX_BAND    = [4500, 6500]; // secondary highs
const MID_BAND    = [2000, 4500]; // where interdental /s/ and /ʃ/ dominate
const ROLLOFF_PCT = 0.85;         // spectral rolloff (85%)
const REQUIRED_MS_CORRECT = 70;   // temporal gate for stable "correct"
const DECAY_MS_AFTER_CORRECT = 120; // grace period snake keeps moving
const MIN_DB_OVER_NOISE = 12;     // demand this headroom above noise floor
const MIN_ZCR = 0.10;             // zero-crossing rate lower bound
const MAX_FLATNESS = 0.60;        // spectral flatness must be below this
const HI_CORE_SHARE_MIN = 0.45;   // share of energy in 6.5–8k within total
const HI_MID_RATIO_MIN  = 3.0;    // (hi core+aux) / mid must exceed this
const SH_MID_SHARE_MIN  = 0.50;   // mid share to call /ʃ/
const INTERDENTAL_MID_SHARE_MIN = 0.42;

// ===== Helper functions =====
function dbToLin(db) { return Math.pow(10, db / 10); }
function clamp(v, lo, hi){ return Math.max(lo, Math.min(hi, v)); }

export class AudioSDetector {
  constructor({ graceMs = DECAY_MS_AFTER_CORRECT, onState } = {}) {
    this.ctx = null;
    this.src = null;
    this.hp = null;
    this.an = null;
    this.freqDb = null;
    this.time = null;
    this.enabled = false;

    this.sampleRate = 44100;
    this._freqIdx = null;

    this.onState = onState || (()=>{});
    this.state = 'silence';
    this.graceMs = graceMs;

    this.noiseFloorDb = -60;
    this.lastHeardTs = 0;
    this.lastCorrectTs = -1e9;
    this.consecCorrectMs = 0;

    this._bandIdx = null;
  }

  async start() {
    if (this.enabled) return;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' });
    this.sampleRate = this.ctx.sampleRate;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: { ideal: 48000 },
        noiseSuppression: false,
        echoCancellation: false,
        autoGainControl: false
      }
    });

    this.src = this.ctx.createMediaStreamSource(stream);

    // High-pass filter
    this.hp = this.ctx.createBiquadFilter();
    this.hp.type = 'highpass';
    this.hp.frequency.value = HP_FREQ_HZ;
    this.hp.Q.value = 0.707;

    // Analyser setup
    this.an = this.ctx.createAnalyser();
    this.an.fftSize = FFT_SIZE;
    this.an.smoothingTimeConstant = SMOOTHING;

    this.freqDb = new Float32Array(this.an.frequencyBinCount);
    this.time = new Float32Array(this.an.fftSize);

    this.src.connect(this.hp);
    this.hp.connect(this.an);

    this._freqIdx = this._makeFreqIndexer();
    this._bandIdx = {
      hi_core: this._bandToIdx(TARGET_BAND[0], TARGET_BAND[1]),
      hi_low:  this._bandToIdx(AUX_BAND[0], AUX_BAND[1]),
      mid:     this._bandToIdx(MID_BAND[0], MID_BAND[1]),
      low:     this._bandToIdx(0, 2000),
      full:    this._bandToIdx(0, 10000)
    };

    this.enabled = true;
    this._setState('silence');

    await this._measureNoiseFloor();
  }

  stop() {
    if (!this.enabled) return;
    try {
      this.src.disconnect();
      this.hp.disconnect();
      this.an.disconnect();
    } catch {}
    if (this.ctx?.state !== 'closed') this.ctx.close();
    this.enabled = false;
  }

  // Call every animation frame
  step(nowMs = performance.now()) {
    if (!this.enabled) return { state: 'silence', moving: false };

    this.an.getFloatFrequencyData(this.freqDb);
    this.an.getFloatTimeDomainData(this.time);

    const rmsDb = this._rmsDb(this.time);
    const zcr = this._zcr(this.time, this.sampleRate);
    const centroid = this._spectralCentroid(this.freqDb, this.sampleRate);
    const rolloff85 = this._spectralRolloff(this.freqDb, this.sampleRate, ROLLOFF_PCT);

    const e_hi_core = this._bandMeanLin(this.freqDb, this._bandIdx.hi_core);
    const e_hi_low  = this._bandMeanLin(this.freqDb, this._bandIdx.hi_low);
    const e_mid     = this._bandMeanLin(this.freqDb, this._bandIdx.mid);
    const e_low     = this._bandMeanLin(this.freqDb, this._bandIdx.low);
    const totalE    = e_hi_core + e_hi_low + e_mid + e_low + 1e-12;

    const hiCoreShare = e_hi_core / totalE;
    const hiMidRatio  = (e_hi_core + e_hi_low) / (e_mid + 1e-12);
    const midShare    = e_mid / totalE;

    const flatnessHi  = this._spectralFlatness(this.freqDb, this._bandIdx.hi_core);

    // Classify
    let cls = 'noise';
    const audible = rmsDb > (this.noiseFloorDb + MIN_DB_OVER_NOISE);

    const isSh = (
      centroid >= 3000 && centroid <= 4800 &&
      rolloff85 < 6000 &&
      hiMidRatio < 1.8 &&
      midShare >= SH_MID_SHARE_MIN
    );

    const isInterdental = (
      midShare >= INTERDENTAL_MID_SHARE_MIN &&
      hiMidRatio < 1.6 &&
      rolloff85 < 5900
    );

    const isCorrect = (
      audible &&
      zcr >= MIN_ZCR &&
      flatnessHi < MAX_FLATNESS &&
      hiCoreShare >= HI_CORE_SHARE_MIN &&
      hiMidRatio  >= HI_MID_RATIO_MIN &&
      centroid >= 6500 &&
      rolloff85 >= 7200
    );

    if (!audible) cls = 'silence';
    else if (isSh) cls = 'sh';
    else if (isInterdental) cls = 'interdental';
    else if (isCorrect) cls = 'correct';
    else cls = 'noise';

    // temporal gating
    const frameMs = 1000 * (this.an.fftSize / this.sampleRate) * (1 - this.an.smoothingTimeConstant);
    if (isCorrect) {
      this.consecCorrectMs += frameMs;
      this.lastCorrectTs = nowMs;
    } else {
      this.consecCorrectMs = 0;
    }

    if (cls !== 'silence') this.lastHeardTs = nowMs;

    const stableCorrect = this.consecCorrectMs >= REQUIRED_MS_CORRECT;
    const moving = stableCorrect || (nowMs - this.lastCorrectTs) < this.graceMs;

    const displayState = moving ? 'correct' : cls;
    if (displayState !== this.state) this._setState(displayState);

    return { state: displayState, moving };
  }

  // ===== Private helpers =====
  _setState(s){ this.state = s; try { this.onState?.(s); } catch {} }

  async _measureNoiseFloor() {
    // gather ~800 ms of "silence" frames and take 10th-percentile mean
    const samples = [];
    const t0 = performance.now();
    while (performance.now() - t0 < 800) {
      this.an.getFloatTimeDomainData(this.time);
      samples.push(this._rmsDb(this.time));
      await new Promise(r => requestAnimationFrame(r));
    }
    samples.sort((a,b)=>a-b);
    const n = Math.max(1, Math.floor(samples.length * 0.1));
    const mean = samples.slice(0, n).reduce((s,v)=>s+v,0)/n;
    this.noiseFloorDb = mean;
  }

  _makeFreqIndexer(){
    const N = this.an.frequencyBinCount;
    const binHz = this.sampleRate / (2 * N);
    return (hz) => clamp(Math.floor(hz / binHz), 0, N - 1);
  }

  _bandToIdx(hz0, hz1){
    const i0 = this._freqIdx(hz0), i1 = this._freqIdx(hz1);
    return [Math.min(i0, i1), Math.max(i0, i1)];
  }

  _bandMeanLin(dbArr, [i0, i1]){
    let sum = 0;
    for (let i = i0; i <= i1; i++) sum += Math.max(1e-12, dbToLin(dbArr[i]));
    return sum / Math.max(1, (i1 - i0 + 1));
  }

  _spectralCentroid(dbArr, fs){
    let num = 0, den = 0;
    const N = dbArr.length;
    const binHz = fs / (2 * N);
    for (let i=0;i<N;i++){
      const a = Math.max(1e-12, dbToLin(dbArr[i]));
      num += a * (i * binHz); den += a;
    }
    return den > 0 ? (num/den) : 0;
  }

  _spectralRolloff(dbArr, fs, pct=0.85){
    const N = dbArr.length;
    const binHz = fs / (2 * N);
    let total = 0;
    const lin = new Float32Array(N);
    for (let i=0;i<N;i++){ const a = dbToLin(dbArr[i]); lin[i]=a; total+=a; }
    const target = total * pct;
    let acc = 0, idx = N-1;
    for (let i=0;i<N;i++){ acc += lin[i]; if (acc >= target){ idx=i; break; } }
    return idx * binHz;
  }

  _spectralFlatness(dbArr, [i0, i1]){
    let geo = 0, ar = 0, n = 0;
    for (let i=i0;i<=i1;i++){
      const lin = Math.max(1e-12, dbToLin(dbArr[i]));
      geo += Math.log(lin); ar += lin; n++;
    }
    const G = Math.exp(geo / n);
    const A = ar / n;
    return G / A;
  }

  _rmsDb(timeArr){
    let s=0;
    for (let i=0;i<timeArr.length;i++){ const v = timeArr[i]; s += v*v; }
    const rms = Math.sqrt(s / timeArr.length);
    const db = 20 * Math.log10(Math.max(1e-6, rms));
    return db;
  }

  _zcr(timeArr, fs){
    let crosses = 0;
    for (let i=1;i<timeArr.length;i++){
      if ((timeArr[i-1] >= 0 && timeArr[i] < 0) || (timeArr[i-1] < 0 && timeArr[i] >= 0)) crosses++;
    }
    const durSec = timeArr.length / fs;
    return crosses / Math.max(1e-6, (timeArr.length-1)) / durSec; // normalized rate
  }
}
