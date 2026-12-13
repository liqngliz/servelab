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
    const info = await call(session, 'open', { file });
    info.fileName = file.name;
    info.fileSizeBytes = file.size;
    return { sessionId, info };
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

// Largest file the Web Audio fallback reads whole (decodeAudioData needs the entire file in memory).
const AUDIO_FALLBACK_MAX_BYTES = 300 * 1024 * 1024;

// Mono float32 PCM at targetRate, as raw little-endian bytes (avoids per-sample JSON).
// Audio is optional: WebCodecs in the worker first, then Web Audio decodeAudioData on the main thread, else empty
// (the analysis then times serves from the video alone). Never rejects; session.audioNote says what happened.
export async function readAudio(sessionId, targetRate) {
    const session = sessions.get(sessionId);
    let decoded = null;
    try {
        if (audioBreakForTest) await call(session, 'breakAudioDecoderForTest');
        decoded = await call(session, 'decodeAudio');
    } catch (e) {
        decoded = { failed: e?.message ?? String(e) };
    }
    if (decoded && !decoded.failed && decoded.pcm?.length > 0) {
        try {
            const pcm = decoded.sampleRate === targetRate ? decoded.pcm : await resample(decoded.pcm, decoded.sampleRate, targetRate);
            session.audioNote = null;
            lastAudioNote = 'webcodecs';
            return toBytes(pcm);
        } catch (e) {
            decoded = { failed: `resample: ${e?.message ?? e}` };
        }
    }
    if (!decoded) {
        session.audioNote = 'no audio track';
        return new Uint8Array(0);
    }

    const pcm = audioBreakForTest === 'all' ? null : await decodeWithWebAudio(session.file, targetRate);
    session.audioNote = pcm ? `WebCodecs audio failed (${decoded.failed ?? 'empty'}); used Web Audio` : `audio not decoded (${decoded.failed ?? 'empty'})`;
    lastAudioNote = session.audioNote;
    console.warn(`[media] ${session.audioNote}`);
    return pcm ? toBytes(pcm) : new Uint8Array(0);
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
    if (!file || file.size > AUDIO_FALLBACK_MAX_BYTES || typeof OfflineAudioContext === 'undefined') return null;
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
    return { inferenceMs: r.inferenceMs };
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
export async function selfTest(sessionId) {
    const r = await call(sessions.get(sessionId), 'selfTest');
    lastGpu = { ...lastGpu, gpuLost: r.gpuLost, decodeInSoftware: r.decodeInSoftware };
    return r;
}

// Serve clips cut from the picked file through a short-lived worker session: { url, offset } or null per window.
export async function clipsFromFile(inputId, windows) {
    const opened = await openFile(inputId);
    if (!opened.sessionId) return windows.map(() => null);
    try {
        const cut = await call(sessions.get(opened.sessionId), 'clips', { windows });
        return cut.map((c) => (c ? { url: URL.createObjectURL(new Blob([c.bytes], { type: 'video/mp4' })), offset: c.offset } : null));
    } finally {
        closeSession(opened.sessionId);
    }
}

// Serve thumbnails from the picked file through a short-lived worker session: object URLs ('' when one failed).
export async function thumbnailsFromFile(inputId, times, width) {
    const opened = await openFile(inputId);
    if (!opened.sessionId || !opened.info.supported) {
        if (opened.sessionId) closeSession(opened.sessionId);
        return times.map(() => '');
    }
    try {
        const blobs = await call(sessions.get(opened.sessionId), 'thumbnails', { times, width });
        return blobs.map((b) => (b ? URL.createObjectURL(b) : ''));
    } finally {
        closeSession(opened.sessionId);
    }
}
