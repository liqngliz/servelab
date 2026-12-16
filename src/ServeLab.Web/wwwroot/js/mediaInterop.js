// Main-thread side of the media worker. Coarse calls only (one batch of frames, one audio track).
const sessions = new Map();
let nextSessionId = 1;

function call(session, op, payload = {}) {
    const id = session.nextMsg++;
    return new Promise((resolve, reject) => {
        session.pending.set(id, { resolve, reject });
        session.worker.postMessage({ id, op, ...payload });
    });
}

export async function openFile(inputId) {
    const el = document.getElementById(inputId);
    const file = el?.files?.[0];
    if (!file) return { sessionId: 0, info: { supported: false, error: 'Pick a video file first.' } };

    const worker = new Worker(new URL('./mediaWorker.js', import.meta.url), { type: 'module' });
    const session = { worker, pending: new Map(), nextMsg: 1, fileName: file.name, file, audioNote: null };
    worker.onmessage = (e) => {
        const p = session.pending.get(e.data.id);
        if (!p) return;
        session.pending.delete(e.data.id);
        if (e.data.ok) p.resolve(e.data.result);
        else p.reject(new Error(e.data.error));
    };
    worker.onerror = (err) => {
        for (const p of session.pending.values()) p.reject(new Error(err.message || 'Media worker failed.'));
        session.pending.clear();
    };

    const sessionId = nextSessionId++;
    sessions.set(sessionId, session);
    const info = await call(session, 'open', { file, maxFps: analysisFpsCap() });
    info.fileName = file.name;
    info.fileSizeBytes = file.size;
    return { sessionId, info };
}

// Phones and tablets analyse at most 30 fps: a 60 fps video runs the models half as often, which halves the time and
// the GPU work that Safari on iPhone ran out of memory on. ?fps=60 in the address (or localStorage servelab.maxFps)
// overrides it; 0 means no cap.
const PHONE_MAX_FPS = 30;

export function isPhoneOrTablet() {
    const ua = navigator.userAgent || '';
    return /iPhone|iPad|iPod|Android|Mobile/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
}

export function analysisFpsCap() {
    const fromUrl = new URLSearchParams(location.search).get('fps');
    const stored = getFlag('servelab.maxFps');
    const value = fromUrl ?? stored;
    if (value != null && /^\d+$/.test(value)) return Number(value);
    return isPhoneOrTablet() ? PHONE_MAX_FPS : 0;
}

export function beginRead(sessionId, start, end, targetFps, maxWidth, pixels) {
    return call(sessions.get(sessionId), 'beginRead', { start, end, targetFps, maxWidth, pixels });
}

export function beginReadAt(sessionId, timestamps, maxWidth) {
    return call(sessions.get(sessionId), 'beginReadAt', { timestamps, maxWidth });
}

// Returns frame metadata; the pixels of the batch are kept for takePixels (top-level byte[] interop).
export async function nextBatch(sessionId, readId, maxFrames) {
    const session = sessions.get(sessionId);
    const batch = await call(session, 'nextBatch', { readId, maxFrames });
    session.lastPixels = batch.pixels;
    return { frames: batch.frames, done: batch.done };
}

export function takePixels(sessionId) {
    const session = sessions.get(sessionId);
    const px = session.lastPixels ?? new Uint8Array(0);
    session.lastPixels = null;
    return px;
}

export function endRead(sessionId, readId) {
    return call(sessions.get(sessionId), 'endRead', { readId });
}

// Whole-file Web Audio decode reads the entire file and all its decoded channels into memory: only small files.
// Larger files go through aacAdtsChunks (audio bytes only, decoded 20 s at a time). Safari on iPhone killed the tab
// ("A problem repeatedly occurred") with the earlier 300 MB whole-file limit.
const AUDIO_WHOLE_FILE_MAX_BYTES = 25 * 1024 * 1024;
const AUDIO_CHUNK_SECONDS = 20;

// Crash breadcrumbs: Safari reloads a tab it killed, so the page records the stage it was in. The next analysis reads
// it (lastCrumb) and avoids that stage. 'audio-off' in localStorage skips audio entirely.
const CRUMB_KEY = 'servelab.crumb';
const AUDIO_MODE_KEY = 'servelab.audioMode';
export function setCrumb(name) {
    try { localStorage.setItem(CRUMB_KEY, JSON.stringify({ name, t: Date.now() })); } catch { /* private mode */ }
}
// A crumb older than CRUMB_MAX_AGE_MS is a tab the player closed, not a crash.
const CRUMB_MAX_AGE_MS = 30 * 60 * 1000;
export function lastCrumb() {
    try {
        const c = JSON.parse(localStorage.getItem(CRUMB_KEY) ?? 'null');
        return c && Date.now() - c.t < CRUMB_MAX_AGE_MS ? c.name : null;
    } catch { return null; }
}
// Persistent switches set after a crash: 'servelab.audioMode' = 'off', 'servelab.cpuModels' = '1'.
export function getFlag(key) {
    try { return localStorage.getItem(key); } catch { return null; }
}
export function setFlag(key, value) {
    try { if (value) localStorage.setItem(key, value); else localStorage.removeItem(key); } catch { /* private mode */ }
}
export function clearCrumb() {
    try { localStorage.removeItem(CRUMB_KEY); } catch { /* private mode */ }
}
export function setAudioMode(mode) {
    try { if (mode) localStorage.setItem(AUDIO_MODE_KEY, mode); else localStorage.removeItem(AUDIO_MODE_KEY); } catch { /* private mode */ }
}
function audioMode() {
    try { return localStorage.getItem(AUDIO_MODE_KEY); } catch { return null; }
}

// Mono float32 PCM at targetRate, as raw little-endian bytes (avoids per-sample JSON).
// Audio is optional: WebCodecs in the worker first, then Web Audio on AAC pieces (or the whole file when small), else
// empty (the analysis then times serves from the video alone). Never rejects; session.audioNote says what happened.
export async function readAudio(sessionId, targetRate) {
    const session = sessions.get(sessionId);
    if (audioMode() === 'off') {
        session.audioNote = 'audio not decoded (skipped after an earlier crash)';
        lastAudioNote = session.audioNote;
        return new Uint8Array(0);
    }
    const prevCrumb = lastCrumb();
    let decoded = null;
    try {
        if (audioBreakForTest) await call(session, 'breakAudioDecoderForTest');
        setCrumb('audio-webcodecs');
        decoded = await call(session, 'decodeAudio');
    } catch (e) {
        decoded = { failed: e?.message ?? String(e) };
    }
    if (decoded && !decoded.failed && decoded.pcm?.length > 0) {
        try {
            const pcm = decoded.sampleRate === targetRate ? decoded.pcm : await resample(decoded.pcm, decoded.sampleRate, targetRate);
            session.audioNote = null;
            lastAudioNote = 'webcodecs';
            restoreCrumb(prevCrumb);
            return toBytes(pcm);
        } catch (e) {
            decoded = { failed: `resample: ${e?.message ?? e}` };
        }
    }
    if (!decoded) {
        session.audioNote = 'no audio track';
        restoreCrumb(prevCrumb);
        return new Uint8Array(0);
    }

    setCrumb('audio-webaudio');
    let pcm = null;
    let how = '';
    if (audioBreakForTest !== 'all') {
        pcm = await decodeAdtsPieces(session, targetRate);
        how = 'Web Audio on AAC pieces';
        if (!pcm && session.file && session.file.size <= AUDIO_WHOLE_FILE_MAX_BYTES) {
            pcm = await decodeWithWebAudio(session.file, targetRate);
            how = 'Web Audio on the whole file';
        }
    }
    restoreCrumb(prevCrumb);
    session.audioNote = pcm ? `WebCodecs audio failed (${decoded.failed ?? 'empty'}); used ${how}` : `audio not decoded (${decoded.failed ?? 'empty'})`;
    lastAudioNote = session.audioNote;
    console.warn(`[media] ${session.audioNote}`);
    return pcm ? toBytes(pcm) : new Uint8Array(0);
}

function restoreCrumb(prev) {
    if (prev) setCrumb(prev); else clearCrumb();
}

// AAC pieces from the worker, each decoded on its own and placed by its presentation time.
let pieceDiffs = [];
// Test hook: decoded minus expected samples for each AAC piece of the last fallback decode.
export function pieceDiffsForTest() {
    return pieceDiffs;
}

async function decodeAdtsPieces(session, targetRate) {
    pieceDiffs = [];
    let pieces;
    try {
        pieces = await call(session, 'aacAdtsChunks', { chunkSeconds: AUDIO_CHUNK_SECONDS });
    } catch (e) {
        console.warn(`[media] AAC pieces unavailable: ${e?.message ?? e}`);
        return null;
    }
    if (!pieces || pieces.length === 0 || typeof OfflineAudioContext === 'undefined') return null;
    const last = pieces[pieces.length - 1];
    const total = Math.max(1, Math.round(((last.startUs + last.durationUs) / 1e6) * targetRate));
    const out = new Float32Array(total);
    let placed = 0;
    for (const p of pieces) {
        try {
            const ctx = new OfflineAudioContext(1, 1, targetRate);
            const buf = await ctx.decodeAudioData(p.bytes.buffer.slice(p.bytes.byteOffset, p.bytes.byteOffset + p.bytes.byteLength));
            const n = buf.length;
            const ch = buf.numberOfChannels;
            const mono = new Float32Array(n);
            for (let c = 0; c < ch; c++) {
                const d = buf.getChannelData(c);
                for (let i = 0; i < n; i++) mono[i] += d[i] / ch;
            }
            const rate = buf.sampleRate;
            const src = rate === targetRate ? mono : await resample(mono, rate, targetRate);
            const expected = Math.round((p.durationUs / 1e6) * targetRate);
            // Start-aligned like the WebCodecs path (encoder priming at the start, trimmed by the edit list in startUs).
            // Chrome's ADTS decode adds ~290 samples at the end (6 ms at 48 kHz); end alignment put the sound 6 ms early.
            const aligned = src.length > expected ? src.subarray(0, expected) : src;
            let at = Math.round((p.startUs / 1e6) * targetRate);
            let from = 0;
            if (at < 0) { from = -at; at = 0; }
            const n2 = Math.min(aligned.length - from, out.length - at);
            if (n2 > 0) out.set(aligned.subarray(from, from + n2), at);
            placed++;
            pieceDiffs.push(src.length - expected);
        } catch (e) {
            console.warn(`[media] AAC piece at ${(p.startUs / 1e6).toFixed(1)} s not decoded: ${e?.message ?? e}`);
        }
    }
    return placed > 0 ? out : null;
}

export function audioNote(sessionId) {
    return sessions.get(sessionId)?.audioNote ?? null;
}

function toBytes(pcm) {
    return new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
}

async function resample(pcm, fromRate, toRate) {
    const frames = Math.max(1, Math.round((pcm.length * toRate) / fromRate));
    const ctx = new OfflineAudioContext(1, frames, toRate);
    const buf = ctx.createBuffer(1, pcm.length, fromRate);
    buf.copyToChannel(pcm, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start();
    const rendered = await ctx.startRendering();
    return rendered.getChannelData(0);
}

// Whole-file decode at targetRate, mono. No edit-list trim (AAC priming, ~20-50 ms); the session A/V offset absorbs it.
async function decodeWithWebAudio(file, targetRate) {
    if (!file || file.size > AUDIO_WHOLE_FILE_MAX_BYTES || typeof OfflineAudioContext === 'undefined') return null;
    try {
        const ctx = new OfflineAudioContext(1, 1, targetRate);
        const audioBuffer = await ctx.decodeAudioData(await file.arrayBuffer());
        const n = audioBuffer.length;
        const ch = audioBuffer.numberOfChannels;
        if (n === 0 || ch === 0) return null;
        const mono = new Float32Array(n);
        for (let c = 0; c < ch; c++) {
            const data = audioBuffer.getChannelData(c);
            for (let i = 0; i < n; i++) mono[i] += data[i] / ch;
        }
        if (audioBuffer.sampleRate === targetRate) return mono;
        return await resample(mono, audioBuffer.sampleRate, targetRate);
    } catch (e) {
        console.warn(`[media] Web Audio decode failed: ${e?.message ?? e}`);
        return null;
    }
}

export function closeSession(sessionId) {
    const session = sessions.get(sessionId);
    if (!session) return;
    session.worker.terminate();
    sessions.delete(sessionId);
}

// Ball model passes; packed sparse heatmaps are fetched with takePixels.
export async function runWasb(sessionId, request) {
    const session = sessions.get(sessionId);
    const r = await call(session, 'runWasb', request);
    session.lastPixels = r.pixels;
    lastGpu = { gpuFailures: r.gpuFailures, gpuLost: r.gpuLost, decodeFailures: r.decodeFailures, decodeInSoftware: r.decodeInSoftware };
    return { inferenceMs: r.inferenceMs, wasbStats: r.wasbStats };
}

// Pose model, one output (6 x 56 floats) per frame; fetched with takePixels.
export async function runPose(sessionId, request) {
    const session = sessions.get(sessionId);
    const r = await call(session, 'runPose', request);
    session.lastPixels = r.pixels;
    lastGpu = { gpuFailures: r.gpuFailures, gpuLost: r.gpuLost, decodeFailures: r.decodeFailures, decodeInSoftware: r.decodeInSoftware };
    return { inferenceMs: r.inferenceMs };
}

// Test hooks: lose the WebGPU device in every open session's worker, and read the recovery state.
export async function loseGpuForTest() {
    return await Promise.all([...sessions.values()].map((s) => call(s, 'loseGpuForTest')));
}

// WebGPU and video-decode recovery state reported by the last model run (kept after the session closes).
let lastGpu = { gpuFailures: 0, gpuLost: false, decodeFailures: 0, decodeInSoftware: false };

export function gpuStatus() {
    return lastGpu;
}

// Test hook: the next hardware decode in every open session gets a corrupted chunk.
// Test hooks for the audio fallbacks: 'webcodecs' breaks the worker's AudioDecoder in every open and later session;
// 'all' also breaks the Web Audio fallback. Returns the number of sessions armed.
let audioBreakForTest = null;
export async function breakAudioForTest(mode) {
    audioBreakForTest = mode;
    await Promise.all([...sessions.values()].map((s) => call(s, 'breakAudioDecoderForTest')));
    return sessions.size;
}

export function lastAudioNoteForTest() {
    return lastAudioNote;
}
let lastAudioNote = null;

export async function failNextDecodeForTest() {
    return await Promise.all([...sessions.values()].map((s) => call(s, 'failNextDecodeForTest')));
}

// Device check before an analysis (see selfTest in the worker).
export async function selfTest(sessionId, backend) {
    const r = await call(sessions.get(sessionId), 'selfTest', { backend: backend ?? 'webgpu' });
    lastGpu = { ...lastGpu, gpuLost: r.gpuLost, decodeInSoftware: r.decodeInSoftware };
    return r;
}

// Serve clips cut from the picked file through a short-lived worker session: { url, offset } or null per window.
export async function clipsFromFile(inputId, windows) {
    const opened = await openFile(inputId);
    if (!opened.sessionId) return windows.map(() => null);
    try {
        const cut = await call(sessions.get(opened.sessionId), 'clips', { windows });
        return cut.map((c) => {
            if (!c) return null;
            const blob = new Blob([c.bytes], { type: 'video/mp4' });
            return { url: URL.createObjectURL(blob), offset: c.offset, blob };
        });
    } finally {
        closeSession(opened.sessionId);
    }
}

// Serve thumbnails from the picked file through a short-lived worker session: object URLs ('' when one failed).
// The images are copied into page-owned Blobs before the worker closes: iOS Safari drops a worker-made Blob's bytes
// once the worker ends, and an <img> that reloads it later (memory pressure, re-render) comes up empty.
export async function thumbnailsFromFile(inputId, times, width, crops = null) {
    const opened = await openFile(inputId);
    if (!opened.sessionId || !opened.info.supported) {
        if (opened.sessionId) closeSession(opened.sessionId);
        return times.map(() => '');
    }
    try {
        const blobs = await call(sessions.get(opened.sessionId), 'thumbnails', { times, width, crops });
        const own = await Promise.all(blobs.map(async (b) => (b ? new Blob([await b.arrayBuffer()], { type: 'image/jpeg' }) : null)));
        return own.map((b) => (b ? URL.createObjectURL(b) : ''));
    } finally {
        closeSession(opened.sessionId);
    }
}
