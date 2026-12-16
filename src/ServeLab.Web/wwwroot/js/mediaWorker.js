// Media worker: demux (mp4box.js), WebCodecs video/audio decode, frame selection by time.
// No analysis logic here (HANDOFF.md section 1): it only returns frames, timestamps and PCM.
import { createFile, DataStream, Endianness } from '../lib/mp4box/mp4box.all.mjs';
import { loadModelRuntime } from './modelRuntime.js';

// onnxruntime-web, loaded on first use. The WebGPU bundle carries a 28 MB asyncify build that cost WebKit about 400 MB
// before any analysis; CPU-only runs load the plain WebAssembly bundle (15 MB, same speed, about 240 MB less).
let ortGpu = null;
let ortCpu = null;
async function ortFor(ep) {
    if (ep !== 'webgpu' && !ortGpu) return (ortCpu ??= loadOrt(false));
    return (ortGpu ??= loadOrt(true));
}
async function loadOrt(useGpu) {
    try {
        return await withRetry(() => loadModelRuntime(useGpu));
    } catch (err) {
        if (useGpu) ortGpu = null; else ortCpu = null;
        throw downloadError('The analysis engine', err);
    }
}

// Downloads on a phone drop out (Safari reports "Load failed"): three tries, 1 s and 3 s apart.
async function withRetry(work) {
    let last;
    for (const wait of [0, 1000, 3000]) {
        if (wait) await new Promise((r) => setTimeout(r, wait));
        try {
            return await work();
        } catch (err) {
            last = err;
        }
    }
    throw last;
}

function downloadError(what, err) {
    const why = err instanceof Error ? err.message : String(err);
    const out = new Error(`${what} could not be downloaded (${why}). Check the connection and pick Analyse again`);
    out.download = true;
    return out;
}

const HEADER_CHUNK = 1 << 20;
const MAX_ANALYSIS_LONG_SIDE = 1920;
const FEED_AHEAD = 24;
// Decoded frames a read may hold before they reach its queue (converting to RGBA) plus the queue itself. Without this
// cap a fast hardware decoder outruns the JS conversion: WebKit grew to 2.9 GB on a 1080p60 video and Safari on
// iPhone killed the tab (14 Dec 2026). Chrome hid it by stalling decoder output when many frames are open.
const MAX_BUFFERED_FRAMES = 8;

let file = null;
let mp4 = null;
let info = null;
let video = null; // { track, samples (decode order), byPts (indices sorted by pts), ptsUs[], editUs, rotation, description }
let audio = null; // { track, samples, editUs, description }
const reads = new Map();
let nextReadId = 1;

function codecDescription(trackId) {
    const trak = mp4.getTrackById(trackId);
    for (const entry of trak?.mdia?.minf?.stbl?.stsd?.entries ?? []) {
        const box = entry.avcC || entry.hvcC || entry.vpcC || entry.av1C;
        if (box) {
            const stream = new DataStream(undefined, 0, Endianness.BIG_ENDIAN);
            box.write(stream);
            return new Uint8Array(stream.buffer, 8);
        }
        const esds = entry.esds;
        const dsi = esds?.esd?.descs?.[0]?.descs?.[0]?.data;
        if (dsi) return new Uint8Array(dsi);
    }
    return undefined;
}

// Presentation offset from the edit list, in microseconds, the way FFmpeg applies it:
// leading empty edits delay the track, media_time of the first real edit trims the start.
function editOffsetUs(trackId) {
    const trak = mp4.getTrackById(trackId);
    const entries = trak?.edts?.elst?.entries ?? [];
    const movieTimescale = info.timescale || 1000;
    const mediaTimescale = trak?.mdia?.mdhd?.timescale || 1;
    let delayUs = 0;
    for (const e of entries) {
        if (e.media_time === -1) {
            delayUs += (e.segment_duration / movieTimescale) * 1e6;
            continue;
        }
        return delayUs - (e.media_time / mediaTimescale) * 1e6;
    }
    return delayUs;
}

function rotationDegrees(track) {
    const m = track.matrix;
    if (!m || m.length < 5) return 0;
    const a = m[0] / 65536;
    const b = m[1] / 65536;
    const deg = Math.round((Math.atan2(b, a) * 180) / Math.PI);
    // FFmpeg reports the display-matrix rotation with the opposite sign (counter-clockwise positive).
    const ffmpeg = -deg;
    return ffmpeg === -180 ? 180 : ffmpeg;
}

async function openFile(f, maxFps) {
    file = f;
    wasbCache = new Map();
    Object.assign(wasbStats, { slots: 0, passes: 0, cachedSlots: 0 });
    mp4 = createFile();
    let ready = false;
    let error = null;
    mp4.onReady = (i) => { info = i; ready = true; };
    mp4.onError = (e) => { error = String(e); };

    let pos = 0;
    while (!ready && !error && pos < file.size) {
        const buf = await file.slice(pos, Math.min(file.size, pos + HEADER_CHUNK)).arrayBuffer();
        buf.fileStart = pos;
        const next = mp4.appendBuffer(buf);
        pos = typeof next === 'number' && next > pos ? next : pos + buf.byteLength;
    }
    if (!ready) {
        mp4.flush();
    }
    if (!info) {
        return { supported: false, error: error ?? 'Could not read the video container (MP4/MOV expected).' };
    }
    // Fragmented MP4: the moov holds no samples and the header duration is often 0. Parse every moof too;
    // mp4box skips mdat payloads (discardMdatData), so only the fragment headers are read.
    if (info.isFragmented) {
        while (!error && pos < file.size) {
            const buf = await file.slice(pos, Math.min(file.size, pos + HEADER_CHUNK)).arrayBuffer();
            buf.fileStart = pos;
            const next = mp4.appendBuffer(buf);
            pos = typeof next === 'number' && next > pos ? next : pos + buf.byteLength;
        }
        mp4.flush();
    }

    const vt = info.videoTracks?.[0];
    if (!vt) return { supported: false, error: 'No video track found.' };

    const vtrak = mp4.getTrackById(vt.id);
    const vsamples = vtrak.samples;
    const vEdit = editOffsetUs(vt.id);
    const ptsUs = vsamples.map((s) => Math.round((s.cts / s.timescale) * 1e6 + vEdit));
    const byPts = vsamples.map((_, i) => i).sort((x, y) => ptsUs[x] - ptsUs[y]);
    video = {
        track: vt,
        samples: vsamples,
        ptsUs,
        byPts,
        rotation: rotationDegrees(vt),
        description: codecDescription(vt.id),
        config: null
    };

    const config = {
        codec: vt.codec,
        codedWidth: vt.video?.width || vt.track_width,
        codedHeight: vt.video?.height || vt.track_height
    };
    if (video.description) config.description = video.description;
    let supported = false;
    try {
        const support = await VideoDecoder.isConfigSupported(config);
        supported = support.supported === true;
        video.config = support.config ?? config;
    } catch {
        supported = false;
    }

    const at = info.audioTracks?.[0];
    audio = null;
    if (at) {
        const atrak = mp4.getTrackById(at.id);
        audio = {
            track: at,
            samples: atrak.samples,
            editUs: editOffsetUs(at.id),
            description: codecDescription(at.id)
        };
    }

    const n = byPts.length;
    const firstUs = n > 0 ? ptsUs[byPts[0]] : 0;
    const lastUs = n > 0 ? ptsUs[byPts[n - 1]] : 0;
    const sourceFps = n > 1 && lastUs > firstUs ? ((n - 1) * 1e6) / (lastUs - firstUs) : 0;
    // Frame-rate cap (phones): every k-th frame in presentation order is the video the analysis sees, so 60 fps runs
    // the models half as often. Decoding still covers every frame (P/B frames depend on them).
    const step = maxFps > 0 && sourceFps > maxFps * 1.4 ? Math.round(sourceFps / maxFps) : 1;
    video.step = step;
    video.selectable = step > 1 ? byPts.filter((_, k) => k % step === 0) : byPts;
    const lastSample = n > 0 ? vsamples[byPts[n - 1]] : null;
    const samplesEndSeconds = lastSample ? (lastUs + Math.round((lastSample.duration / lastSample.timescale) * 1e6)) / 1e6 : 0;
    const headerSeconds = vt.timescale > 0 && vt.duration > 0
        ? vt.duration / vt.timescale
        : (info.duration && info.timescale ? info.duration / info.timescale : 0);
    // Fragmented files report 0 in the header; fall back to the end of the last frame.
    const durationSeconds = headerSeconds > 0 ? headerSeconds : samplesEndSeconds;
    const rot90 = Math.abs(video.rotation) % 180 === 90;
    // Analysis size: the long side capped at MAX_ANALYSIS_LONG_SIDE. Every frame read is scaled to it, so a 4K video
    // is analysed like the validated 1080p case at a quarter of the memory per frame (Safari on iPhone killed tabs).
    video.analysisScale = Math.min(1, MAX_ANALYSIS_LONG_SIDE / Math.max(1, config.codedWidth, config.codedHeight));
    const codedW = Math.round(config.codedWidth * video.analysisScale);
    const codedH = Math.round(config.codedHeight * video.analysisScale);
    video.displayWidth = rot90 ? codedH : codedW;
    video.displayHeight = rot90 ? codedW : codedH;
    return {
        supported,
        error: supported ? null : `Video codec ${vt.codec} cannot be decoded by this browser.`,
        codec: vt.codec,
        width: codedW,
        height: codedH,
        displayWidth: video.displayWidth,
        displayHeight: video.displayHeight,
        sourceWidth: config.codedWidth,
        sourceHeight: config.codedHeight,
        rotationDegrees: video.rotation,
        frameCount: video.selectable.length,
        nominalFps: sourceFps / step,
        sourceFps,
        durationSeconds,
        audioSampleRateHz: at?.audio?.sample_rate ?? 0,
        audioChannels: at?.audio?.channel_count ?? 0,
        audioCodec: at?.codec ?? null
    };
}

// Reads the bytes of decode-order samples [from, to] in one file slice.
async function readSampleData(samples, from, to) {
    let lo = Infinity;
    let hi = 0;
    for (let i = from; i <= to; i++) {
        lo = Math.min(lo, samples[i].offset);
        hi = Math.max(hi, samples[i].offset + samples[i].size);
    }
    const buf = new Uint8Array(await file.slice(lo, hi).arrayBuffer());
    const out = [];
    for (let i = from; i <= to; i++) {
        const s = samples[i];
        out.push(buf.subarray(s.offset - lo, s.offset - lo + s.size));
    }
    return out;
}

// Chooses the frames a read returns, by presentation time, in presentation order.
// Native rate: every frame with start <= t < end.
// Target fps: FFmpeg's fps filter (verified frame for frame against FFmpeg 9 on all presets, VFR included):
// slot k covers the frames with round((t - origin) * fps) == k (half away from zero) and takes the last of them;
// origin is the read start, or time zero for a whole-file read; slots run while k < round((end - origin) * fps),
// end being the last frame's end time for a whole-file read. Empty slots (VFR gaps) are skipped, where FFmpeg
// repeats the previous frame. Frames keep their own presentation time.
function selectFrames(startUs, endUs, targetFps, originUs) {
    const { selectable: byPts, ptsUs } = video;
    if (!targetFps || targetFps <= 0) return byPts.filter((i) => ptsUs[i] >= startUs && ptsUs[i] < endUs);
    const roundAway = (x) => Math.sign(x) * Math.floor(Math.abs(x) + 0.5);
    const slotEnd = roundAway(((endUs - originUs) * targetFps) / 1e6);
    const lastOfSlot = new Map();
    for (const i of byPts) {
        if (ptsUs[i] < startUs) continue;
        const k = roundAway(((ptsUs[i] - originUs) * targetFps) / 1e6);
        if (k >= 0 && k < slotEnd) lastOfSlot.set(k, i);
    }
    return [...lastOfSlot.keys()].sort((a, b) => a - b).map((k) => lastOfSlot.get(k));
}

// pixels false: frame handles only (index, time, display size), nothing is decoded; the detectors and
// readAt decode the frames they need by time.
function beginRead(startSeconds, endSeconds, targetFps, maxWidth, pixels) {
    const n = video.byPts.length;
    const firstUs = n > 0 ? video.ptsUs[video.byPts[0]] : 0;
    const lastUs = n > 0 ? video.ptsUs[video.byPts[n - 1]] : 0;
    const startUs = startSeconds == null ? firstUs : Math.round(startSeconds * 1e6);
    let endUs = endSeconds == null ? lastUs + 1 : Math.round(endSeconds * 1e6);
    if (endSeconds == null && targetFps > 0 && n > 0) {
        const last = video.samples[video.byPts[n - 1]];
        endUs = lastUs + Math.round((last.duration / last.timescale) * 1e6);
    }
    const originUs = startSeconds == null ? 0 : startUs;
    const wanted = selectFrames(startUs, endUs, targetFps, originUs);
    return pixels === false ? createHandleRead(wanted) : createRead(wanted, maxWidth);
}

function createHandleRead(wanted) {
    const id = nextReadId++;
    const queue = wanted.map((i) => ({ t: video.ptsUs[i] / 1e6, w: 0, h: 0, pixels: null }));
    reads.set(id, { id, queue, finished: true, error: null, index: 0, decoder: null });
    return { readId: id, frameCount: wanted.length };
}

// Frames at the given presentation times (seconds, as earlier reads returned them), in presentation order.
function beginReadAt(timestamps, maxWidth) {
    return createRead(indicesAt(timestamps.map((t) => Math.round(t * 1e6))), maxWidth);
}

function indicesAt(ptsList) {
    if (!video.indexByPts) {
        video.indexByPts = new Map();
        video.ptsUs.forEach((t, i) => video.indexByPts.set(t, i));
    }
    const wanted = [];
    for (const t of ptsList) {
        const i = video.indexByPts.get(t);
        if (i === undefined) throw new Error(`No frame at ${t / 1e6} s.`);
        wanted.push(i);
    }
    return [...new Set(wanted)].sort((a, b) => video.ptsUs[a] - video.ptsUs[b]);
}

// Decode start for a read: the last sync sample at or before the first wanted sample (decode order) that is also shown
// no later than the earliest wanted frame. HEVC open-GOP streams (iPhone exports) put leading pictures after a CRA
// sync sample in decode order but before it on screen; they reference the previous group and the decoder drops them
// when decoding starts at that CRA (14 Dec 2026: every read lost its first frame, "Only 0/10 ball passes ran").
// HEVC RASL pictures (NAL types 8, 9) after a CRA start reference frames before it. Chrome drops them; WebKit and
// Safari fail the whole decode ("Decoder failure", 14 Dec 2026, iPhone HEVC exported by the other app: only the first
// frame is IDR, every later key frame is a CRA). They are never wanted: startKey begins at or before the first
// wanted frame on screen. H.264 and other codecs: nothing is skipped.
const HEVC = () => String(video.track.codec).startsWith('hvc1') || String(video.track.codec).startsWith('hev1');
function hevcLengthSize() {
    const d = video.description;
    return d && d.length > 21 ? (d[21] & 3) + 1 : 4;
}
function isSkippedLeading(data) {
    if (!HEVC()) return false;
    const ls = hevcLengthSize();
    let i = 0;
    while (i + ls < data.length) {
        let n = 0;
        for (let k = 0; k < ls; k++) n = n * 256 + data[i + k];
        const type = (data[i + ls] >> 1) & 0x3f;
        if (type < 32) return type === 8 || type === 9; // first VCL NAL decides
        i += ls + n;
    }
    return false;
}

function startKey(firstDecodeIndex, firstPtsUs) {
    let key = firstDecodeIndex;
    while (key > 0 && !(video.samples[key].is_sync && video.ptsUs[key] <= firstPtsUs)) key--;
    return key;
}

function createRead(wanted, maxWidth) {
    const id = nextReadId++;
    const rs = {
        id,
        wanted: new Set(wanted.map((i) => video.ptsUs[i])),
        remaining: wanted.length,
        queue: [],
        error: null,
        finished: wanted.length === 0,
        // Width in display orientation; 0 = native. Never above the analysis size (see openFile).
        maxWidth: video.analysisScale < 1
            ? (maxWidth > 0 ? Math.min(maxWidth, video.displayWidth) : video.displayWidth)
            : (maxWidth > 0 ? maxWidth : 0),
        decoder: null,
        nextSample: 0,
        lastSample: -1,
        index: 0,
        waiters: []
    };
    if (wanted.length > 0) {
        // Decode from a key frame before the first wanted frame (startKey) through the last wanted frame in decode order.
        rs.nextSample = startKey(Math.min(...wanted), Math.min(...wanted.map((i) => video.ptsUs[i])));
        rs.lastSample = Math.max(...wanted);
        openDecoder(rs);
    }
    reads.set(id, rs);
    return { readId: id, frameCount: wanted.length };
}

// Hardware decoders on phones fail now and then (resource limits, reclaimed codecs, streams they cannot take).
// After the first decode error a read reopens in software from the key frame before the first frame it still
// needs, and every later read in this worker decodes in software.
let decodeInSoftware = false;
let decodeFailures = 0;
let failNextDecodeForTest = false;
// Test hook: every WebCodecs audio decode fails as Safari on iPhone did ("AudioDecoder is not configured").
let breakAudioDecoderForTest = false;

function decoderConfig() {
    return decodeInSoftware ? { ...video.config, hardwareAcceleration: 'prefer-software' } : video.config;
}

function openDecoder(rs) {
    const decoder = new VideoDecoder({
        output: (frame) => onFrame(rs, frame),
        error: (e) => {
            if (rs.decoder !== decoder) return;
            rs.decodeError = e instanceof Error ? e.message : String(e);
            wake(rs);
        }
    });
    // Leading pictures of the start key frame (pts before it) are skipped when they are RASL (see isSkippedLeading).
    rs.startSample = rs.nextSample;
    rs.startPts = video.ptsUs[rs.nextSample];
    decoder.configure(decoderConfig());
    rs.decoder = decoder;
    rs.decodeError = null;
}

/** Restarts a read's decoding in software after a decode error; false when it already did. */
async function recoverDecode(rs) {
    if (rs.softwareRetry || rs.wanted.size === 0) return false;
    rs.softwareRetry = true;
    decodeFailures++;
    console.warn(`Video decode failed (${rs.decodeError}); retrying in software.`);
    const software = { ...video.config, hardwareAcceleration: 'prefer-software' };
    try {
        if (!(await VideoDecoder.isConfigSupported(software)).supported) return false;
    } catch {
        return false;
    }
    decodeInSoftware = true;
    if (rs.decoder && rs.decoder.state !== 'closed') rs.decoder.close();
    if (!video.indexByPts) {
        video.indexByPts = new Map();
        video.ptsUs.forEach((pts, i) => video.indexByPts.set(pts, i));
    }
    let first = Infinity;
    let firstPts = Infinity;
    for (const pts of rs.wanted) { first = Math.min(first, video.indexByPts.get(pts)); firstPts = Math.min(firstPts, pts); }
    rs.nextSample = startKey(first, firstPts);
    openDecoder(rs);
    return true;
}

function wake(rs) {
    const w = rs.waiters;
    rs.waiters = [];
    for (const r of w) r();
}

// Full-size frames: YUV to RGBA the way FFmpeg's '-pix_fmt rgba' does it (nearest chroma, matrix from the
// stream's colour tags, 11-bit fixed point; within 1 level of FFmpeg 9 per channel), so the detectors see the
// pixels the native runner sees. Downscaled frames go through the canvas.
// Decoder output formats seen in this worker ('opaque' = not CPU-readable, drawn through a canvas).
const frameFormats = new Set();

function onFrame(rs, frame) {
    frameFormats.add(frame.format ?? 'opaque');
    const t = frame.timestamp;
    if (!rs.wanted.has(t)) {
        frame.close();
        return;
    }
    rs.wanted.delete(t);
    const rot = video.rotation;
    const rot90 = Math.abs(rot) % 180 === 90;
    const fullSize = rs.maxWidth === 0 || (rot90 ? frame.displayHeight : frame.displayWidth) <= rs.maxWidth;
    if (fullSize && (frame.format === 'I420' || frame.format === 'NV12')
        && frame.visibleRect.width === frame.displayWidth && frame.visibleRect.height === frame.displayHeight) {
        rs.inflight = (rs.inflight ?? 0) + 1;
        rs.convert = (rs.convert ?? Promise.resolve())
            .then(() => yuvFrameToRgba(frame, rot))
            .then((out) => { rs.queue.push({ t: t / 1e6, ...out }); rs.remaining--; })
            .catch((e) => { rs.error = e instanceof Error ? e.message : String(e); })
            .finally(() => { frame.close(); rs.inflight--; wake(rs); });
        return;
    }
    rs.remaining--;
    canvasFrame(rs, frame, t, rot);
}

// Frame buffer pool. Each full-size frame needs an 8 MB RGBA buffer and a ~3 MB YUV copy; allocating them per frame
// made gigabytes of short-lived buffers while finding serves, and WebKit's collector fell behind (2.8 GB page process
// on a 1080p60 video, tab killed on iPhone, 14 Dec 2026). Buffers go back here when their frame is consumed.
const POOL_PER_SIZE = 12;
const bufferPool = new Map();
function takeBuffer(Ctor, size) {
    const list = bufferPool.get(`${Ctor.name}:${size}`);
    return list && list.length > 0 ? list.pop() : new Ctor(size);
}
function giveBuffer(buf) {
    if (!buf || buf.byteOffset !== 0 || buf.byteLength !== buf.buffer.byteLength || buf.buffer.byteLength === 0) return;
    const key = `${buf.constructor.name}:${buf.length}`;
    let list = bufferPool.get(key);
    if (!list) bufferPool.set(key, (list = []));
    if (list.length < POOL_PER_SIZE && !list.includes(buf)) list.push(buf);
}

const YUV_SHIFT = 11;

function yuvCoefficients(colorSpace) {
    const m = colorSpace?.matrix;
    const [kr, kb] = m === 'bt709' ? [0.2126, 0.0722] : m === 'bt2020-ncl' ? [0.2627, 0.0593] : [0.299, 0.114];
    const kg = 1 - kr - kb;
    const full = colorSpace?.fullRange === true;
    const ky = full ? 1 : 255 / 219;
    const kc = full ? 1 : 255 / 224;
    const S = 1 << YUV_SHIFT;
    return {
        yOff: full ? 0 : 16,
        cy: Math.round(ky * S),
        crv: Math.round(2 * (1 - kr) * kc * S),
        cbu: Math.round(2 * (1 - kb) * kc * S),
        cgu: Math.round((-2 * (1 - kb) * kb / kg) * kc * S),
        cgv: Math.round((-2 * (1 - kr) * kr / kg) * kc * S)
    };
}

async function yuvFrameToRgba(frame, rot) {
    const rect = frame.visibleRect;
    const W = rect.width;
    const H = rect.height;
    const buf = takeBuffer(Uint8Array, frame.allocationSize({ rect }));
    let layout;
    try {
        layout = await frame.copyTo(buf, { rect });
    } catch (e) {
        giveBuffer(buf);
        throw e;
    }
    const nv12 = frame.format === 'NV12';
    const c = yuvCoefficients(frame.colorSpace);
    const r90 = Math.abs(rot) % 180 === 90;
    const outW = r90 ? H : W;
    const outH = r90 ? W : H;
    const out = takeBuffer(Uint8ClampedArray, outW * outH * 4);
    // Destination of source pixel (x, y): FFmpeg rotation is counter-clockwise positive.
    const q = ((Math.round(-rot / 90) % 4) + 4) % 4; // clockwise quarter turns
    const yP = layout[0];
    const uP = layout[1];
    const vP = nv12 ? null : layout[2];
    for (let y = 0; y < H; y++) {
        const yRow = yP.offset + y * yP.stride;
        const cRow = (y >> 1);
        for (let x = 0; x < W; x++) {
            const cx = x >> 1;
            let u, v;
            if (nv12) {
                const o = uP.offset + cRow * uP.stride + cx * 2;
                u = buf[o];
                v = buf[o + 1];
            } else {
                u = buf[uP.offset + cRow * uP.stride + cx];
                v = buf[vP.offset + cRow * vP.stride + cx];
            }
            const yy = c.cy * (buf[yRow + x] - c.yOff);
            const du = u - 128;
            const dv = v - 128;
            let dx, dy;
            if (q === 0) { dx = x; dy = y; }
            else if (q === 1) { dx = H - 1 - y; dy = x; }
            else if (q === 2) { dx = W - 1 - x; dy = H - 1 - y; }
            else { dx = y; dy = W - 1 - x; }
            const o = (dy * outW + dx) * 4;
            out[o] = (yy + c.crv * dv) >> YUV_SHIFT;
            out[o + 1] = (yy + c.cgu * du + c.cgv * dv) >> YUV_SHIFT;
            out[o + 2] = (yy + c.cbu * du) >> YUV_SHIFT;
            out[o + 3] = 255;
        }
    }
    giveBuffer(buf);
    return { w: outW, h: outH, pixels: out };
}

function canvasFrame(rs, frame, t, rot) {
    const rot90 = Math.abs(rot) % 180 === 90;
    const srcW = frame.displayWidth;
    const srcH = frame.displayHeight;
    const dispW = rot90 ? srcH : srcW;
    const dispH = rot90 ? srcW : srcH;
    const scale = rs.maxWidth > 0 && dispW > rs.maxWidth ? rs.maxWidth / dispW : 1;
    const outW = Math.max(1, Math.round(dispW * scale));
    const outH = Math.max(1, Math.round(dispH * scale));
    const canvas = new OffscreenCanvas(outW, outH);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.save();
    ctx.translate(outW / 2, outH / 2);
    // FFmpeg rotation is counter-clockwise positive; the canvas rotates clockwise.
    ctx.rotate((-rot * Math.PI) / 180);
    const drawW = (rot90 ? outH : outW);
    const drawH = (rot90 ? outW : outH);
    ctx.drawImage(frame, -drawW / 2, -drawH / 2, drawW, drawH);
    ctx.restore();
    frame.close();
    const pixels = ctx.getImageData(0, 0, outW, outH).data;
    rs.queue.push({ t: t / 1e6, w: outW, h: outH, pixels });
    wake(rs);
}

async function pump(rs, want) {
    while (!rs.error && !rs.finished && rs.queue.length < want) {
        if (rs.decodeError) {
            if (!(await recoverDecode(rs))) rs.error = rs.decodeError;
            continue;
        }
        if (rs.nextSample <= rs.lastSample) {
            // The cap is at least the batch the caller asked for, or a batch larger than the cap would never fill.
            const cap = Math.max(MAX_BUFFERED_FRAMES, want);
            if (rs.decoder.decodeQueueSize < FEED_AHEAD && (rs.inflight ?? 0) + rs.queue.length < cap) {
                const room = cap - (rs.inflight ?? 0) - rs.queue.length;
                const to = Math.min(rs.lastSample, rs.nextSample + Math.max(1, Math.min(FEED_AHEAD, room)) - 1);
                const data = await readSampleData(video.samples, rs.nextSample, to);
                if (rs.decodeError) continue;
                try {
                for (let i = rs.nextSample; i <= to; i++) {
                    const s = video.samples[i];
                    let chunkData = data[i - rs.nextSample];
                    if (i > rs.startSample && video.ptsUs[i] < rs.startPts && isSkippedLeading(chunkData)) continue;
                    if (failNextDecodeForTest && !decodeInSoftware) {
                        failNextDecodeForTest = false;
                        chunkData = new Uint8Array(chunkData.length).fill(0xff);
                    }
                    rs.decoder.decode(new EncodedVideoChunk({
                        type: s.is_sync ? 'key' : 'delta',
                        timestamp: video.ptsUs[i],
                        duration: Math.round((s.duration / s.timescale) * 1e6),
                        data: chunkData
                    }));
                }
                } catch (err) {
                    // decode() throws when the decoder closed after an error, or when it rejects a chunk outright
                    // (for example a key frame it cannot parse): both are decode errors.
                    rs.decodeError ??= err instanceof Error ? err.message : String(err);
                    continue;
                }
                rs.nextSample = to + 1;
            } else {
                await new Promise((r) => { rs.waiters.push(r); setTimeout(r, 5); });
            }
        } else if (rs.remaining > 0) {
            try {
                await rs.decoder.flush();
            } catch (err) {
                if (rs.decodeError) continue;
                rs.decodeError = err instanceof Error ? err.message : String(err);
                continue;
            }
            await rs.convert;
            if (rs.decodeError) continue;
            rs.finished = true;
        } else {
            rs.finished = true;
        }
    }
    if (rs.finished && rs.decoder && rs.decoder.state !== 'closed') {
        rs.decoder.close();
    }
}

async function nextBatch(readId, maxFrames) {
    const rs = reads.get(readId);
    if (!rs) throw new Error(`Unknown read ${readId}`);
    if (rs.decoder) await pump(rs, maxFrames);
    if (rs.error) throw new Error(rs.error);
    const batch = rs.queue.splice(0, maxFrames);
    let total = 0;
    for (const f of batch) total += f.pixels?.length ?? 0;
    const pixels = new Uint8Array(total);
    const frames = [];
    let off = 0;
    for (const f of batch) {
        if (f.pixels) {
            pixels.set(f.pixels, off);
            off += f.pixels.length;
            giveBuffer(f.pixels);
        }
        frames.push({
            index: rs.index++,
            timestampSeconds: f.t,
            width: video.displayWidth,
            height: video.displayHeight,
            pixelWidth: f.w,
            pixelHeight: f.h
        });
    }
    const done = rs.finished && rs.queue.length === 0;
    if (done) reads.delete(readId);
    return { frames, pixels, done };
}

function endRead(readId) {
    const rs = reads.get(readId);
    if (rs?.decoder && rs.decoder.state !== 'closed') rs.decoder.close();
    reads.delete(readId);
}

// Decodes the first audio track to PCM at the source rate. Mono downmix and resampling happen on the
// main thread (OfflineAudioContext). The edit list start trim (AAC priming) is applied here.
// Never throws: audio is optional. Returns { failed: reason } when WebCodecs cannot decode the track (Safari on
// iPhone reported "AudioDecoder is not configured" after isConfigSupported passed), so the caller can fall back.
async function decodeAudio() {
    if (!audio) return null;
    if (typeof AudioDecoder === 'undefined') return { failed: 'AudioDecoder unavailable' };
    const at = audio.track;
    const base = { codec: at.codec, sampleRate: at.audio.sample_rate, numberOfChannels: at.audio.channel_count };
    // With the codec description first (AAC needs it in most browsers), then without (some decoders reject it).
    const configs = audio.description ? [{ ...base, description: audio.description }, base] : [base];
    let lastError = 'no supported audio config';
    for (const config of configs) {
        try {
            const pcm = await decodeAudioWith(config);
            if (pcm) return pcm;
        } catch (e) {
            lastError = e instanceof Error ? e.message : String(e);
        }
    }
    return { failed: lastError };
}

// Last audio sample of a read starting at `from`: at most 512 samples and AUDIO_SPAN_MAX_BYTES of file. Audio is
// interleaved with video, so a span over many samples also pulls in the video between them (tens of MB at 4K,
// enough to kill a phone tab).
const AUDIO_SPAN_MAX_BYTES = 2 * 1024 * 1024;
function audioSpanEnd(samples, from) {
    let lo = samples[from].offset;
    let hi = lo + samples[from].size;
    let to = from;
    while (to + 1 < samples.length && to + 1 - from < 512) {
        const s = samples[to + 1];
        const nlo = Math.min(lo, s.offset);
        const nhi = Math.max(hi, s.offset + s.size);
        if (nhi - nlo > AUDIO_SPAN_MAX_BYTES) break;
        lo = nlo; hi = nhi; to++;
    }
    return to;
}

// AAC-LC frames wrapped as ADTS, in pieces of about `chunkSeconds`, for the main thread's Web Audio fallback.
// Only the audio bytes leave the file (no whole-file read). Returns null for codecs other than AAC-LC/Main/SSR/LTP.
// Each piece: { startUs (presentation, edit list applied), durationUs, bytes }.
async function aacAdtsChunks(chunkSeconds) {
    if (!audio || !audio.description || !String(audio.track.codec).startsWith('mp4a.40')) return null;
    const asc = audio.description;
    const objectType = asc[0] >> 3;
    const freqIndex = ((asc[0] & 7) << 1) | (asc[1] >> 7);
    const channels = (asc[1] >> 3) & 0xf;
    if (objectType < 1 || objectType > 4 || freqIndex > 12 || channels < 1 || channels > 7) return null;
    const samples = audio.samples;
    const out = [];
    let piece = [];
    let pieceBytes = 0;
    let pieceStartUs = null;
    let pieceDurUs = 0;
    const flush = () => {
        if (piece.length === 0) return;
        const bytes = new Uint8Array(pieceBytes);
        let off = 0;
        for (const f of piece) { bytes.set(f, off); off += f.length; }
        out.push({ startUs: pieceStartUs + audio.editUs, durationUs: pieceDurUs, bytes });
        piece = []; pieceBytes = 0; pieceStartUs = null; pieceDurUs = 0;
    };
    for (let from = 0; from < samples.length;) {
        const to = audioSpanEnd(samples, from);
        const data = await readSampleData(samples, from, to);
        for (let i = from; i <= to; i++) {
            const s = samples[i];
            const raw = data[i - from];
            const len = raw.length + 7;
            const frame = new Uint8Array(len);
            frame[0] = 0xff;
            frame[1] = 0xf1;
            frame[2] = ((objectType - 1) << 6) | (freqIndex << 2) | (channels >> 2);
            frame[3] = ((channels & 3) << 6) | (len >> 11);
            frame[4] = (len >> 3) & 0xff;
            frame[5] = ((len & 7) << 5) | 0x1f;
            frame[6] = 0xfc;
            frame.set(raw, 7);
            if (pieceStartUs === null) pieceStartUs = Math.round((s.cts / s.timescale) * 1e6);
            piece.push(frame);
            pieceBytes += len;
            pieceDurUs += Math.round((s.duration / s.timescale) * 1e6);
            if (pieceDurUs >= chunkSeconds * 1e6) flush();
        }
        from = to + 1;
    }
    flush();
    return out;
}

async function decodeAudioWith(config) {
    const at = audio.track;
    if (breakAudioDecoderForTest) throw new Error("Failed to execute 'decode' on 'AudioDecoder': AudioDecoder is not configured (test)");
    let support;
    try {
        support = await AudioDecoder.isConfigSupported(config);
    } catch (e) {
        throw new Error(`isConfigSupported: ${e?.message ?? e}`);
    }
    if (!support.supported) return null;

    const chunks = [];
    let error = null;
    const decoder = new AudioDecoder({
        output: (data) => {
            try {
                const n = data.numberOfFrames;
                const ch = data.numberOfChannels;
                const mono = new Float32Array(n);
                const tmp = new Float32Array(n);
                for (let c = 0; c < ch; c++) {
                    data.copyTo(tmp, { planeIndex: c, format: 'f32-planar' });
                    for (let i = 0; i < n; i++) mono[i] += tmp[i] / ch;
                }
                chunks.push({ t: data.timestamp, mono });
            } catch (e) {
                error = error ?? `copyTo: ${e?.message ?? e}`;
            } finally {
                data.close();
            }
        },
        error: (e) => { error = error ?? (e instanceof Error ? e.message : String(e)); }
    });
    try {
        decoder.configure(support.config ?? config);
        const samples = audio.samples;
        for (let from = 0; from < samples.length && !error;) {
            const to = audioSpanEnd(samples, from);
            const data = await readSampleData(samples, from, to);
            for (let i = from; i <= to && !error; i++) {
                // configure() can fail asynchronously: the decoder then closes and decode() would throw.
                if (decoder.state !== 'configured') { error = error ?? `decoder ${decoder.state}`; break; }
                const s = samples[i];
                decoder.decode(new EncodedAudioChunk({
                    type: 'key',
                    timestamp: Math.round((s.cts / s.timescale) * 1e6),
                    duration: Math.round((s.duration / s.timescale) * 1e6),
                    data: data[i - from]
                }));
            }
            while (!error && decoder.decodeQueueSize > 64) await new Promise((r) => setTimeout(r, 1));
            from = to + 1;
        }
        if (!error && decoder.state === 'configured') await decoder.flush();
    } catch (e) {
        error = error ?? (e instanceof Error ? e.message : String(e));
    } finally {
        if (decoder.state !== 'closed') decoder.close();
    }
    if (error) throw new Error(error);
    if (chunks.length === 0) return null;

    chunks.sort((a, b) => a.t - b.t);
    const rate = at.audio.sample_rate;
    let total = 0;
    for (const c of chunks) total += c.mono.length;
    const pcm = new Float32Array(total);
    let off = 0;
    for (const c of chunks) { pcm.set(c.mono, off); off += c.mono.length; }

    // Edit list: positive offset delays (pad zeros), negative trims the start (encoder priming).
    const shift = Math.round((audio.editUs / 1e6) * rate);
    let out = pcm;
    if (shift < 0) out = pcm.subarray(Math.min(pcm.length, -shift));
    else if (shift > 0) { out = new Float32Array(pcm.length + shift); out.set(pcm, shift); }
    return { sampleRate: rate, pcm: out };
}


// ---------------------------------------------------------------------------------------------
// Inference (WASB ball, MoveNet pose). The input steps are line-for-line ports of
// ServeLab.Core WasbBallCodec.FillSingleFrame and MoveNetCodec.FillInputTensor; decoding of the
// outputs stays in C# (ExtractCandidates, DecodeOutput). Only heatmap pixels above the caller's
// threshold leave the worker: ExtractCandidates reads nothing else.

const WASB_W = 512;
const WASB_H = 288;
const WASB_PLANE = WASB_W * WASB_H;
const MEAN = [0.485, 0.456, 0.406];
const INV_STD = [1 / 0.229, 1 / 0.224, 1 / 0.225];
const models = new Map();

// WebGPU device loss (GPU reset, driver timeout, memory pressure; common on phones): drop the WebGPU sessions and
// retry once on a fresh one; on a second loss, run every model on WebAssembly for the rest of this worker.
let gpuLost = false;
let gpuFailures = 0;

function isGpuFailure(err) {
    return /device.*lost|lost.*device|mapAsync|GPUBuffer|webgpu/i.test(String(err?.message ?? err));
}

function effectiveBackend(backend) {
    return gpuLost && backend.startsWith('webgpu') ? 'wasm' : backend;
}

/** Runs one inference and returns the first output's data, recovering from a lost WebGPU device. */
async function runModel(name, backend, makeFeeds) {
    for (;;) {
        const b = effectiveBackend(backend);
        try {
            const sess = await session(name, b);
            const out = await sess.run(makeFeeds(sess, await ortFor(b.split('-')[0])));
            const tensor = out[sess.outputNames[0]];
            const data = await tensor.getData();
            tensor.dispose?.();
            return data;
        } catch (err) {
            if (!b.startsWith('webgpu') || !isGpuFailure(err)) throw err;
            for (const k of [...models.keys()]) if (k.includes('|webgpu')) models.delete(k);
            gpuFailures++;
            if (gpuFailures >= 2) gpuLost = true;
            console.warn(`WebGPU failed (${gpuFailures}); ${gpuLost ? 'continuing on WebAssembly' : 'retrying on a new session'}.`, err);
        }
    }
}

async function session(name, backend) {
    const key = `${name}|${backend}`;
    if (!models.has(key)) {
        const url = new URL(`../models/${name}`, import.meta.url);
        models.set(key, (async () => {
            // backend: "webgpu" | "wasm", optional suffixes "-nchw" (WebGPU layout) and "-basic" (graph optimisation).
            const [ep, ...flags] = backend.split('-');
            const ort = await ortFor(ep);
            let bytes;
            try {
                bytes = await withRetry(async () => {
                    const res = await fetch(url);
                    if (!res.ok) throw new Error(`HTTP ${res.status}`);
                    return new Uint8Array(await res.arrayBuffer());
                });
            } catch (err) {
                throw downloadError(name.startsWith('wasb') ? 'The ball model' : 'The pose model', err);
            }
            const provider = ep === 'webgpu' && flags.includes('nchw') ? { name: 'webgpu', preferredLayout: 'NCHW' } : ep;
            try {
                return await ort.InferenceSession.create(bytes, {
                    executionProviders: [provider],
                    graphOptimizationLevel: flags.includes('basic') ? 'basic' : 'all'
                });
            } catch (err) {
                // ORT downloads its WebAssembly here; a dropped download fails the engine for this worker, and the
                // next analysis starts a new worker.
                if (/load failed|failed to fetch|networkerror|network error/i.test(String(err?.message ?? err))) throw downloadError('The analysis engine', err);
                throw err;
            }
        })());
    }
    try {
        return await models.get(key);
    } catch (err) {
        models.delete(key); // do not cache a failed load
        throw err;
    }
}

async function releaseModel(key) {
    const pending = models.get(key);
    models.delete(key);
    try {
        await (await pending)?.release?.();
    } catch {
        // a failed load has nothing to release
    }
}

function isMasked(nx, ny, masks) {
    for (const m of masks) {
        if (nx >= m.x && nx <= m.x + m.width && ny >= m.y && ny <= m.y + m.height) return true;
    }
    return false;
}

function wasbTransform(w, h, crop) {
    if (crop && crop.width > 1e-4 && crop.height > 1e-4) {
        const cropW = crop.width * w;
        const cropH = crop.height * h;
        const inv = 1 / Math.min(WASB_W / cropW, WASB_H / cropH);
        const cx = (crop.x + crop.width * 0.5) * w;
        const cy = (crop.y + crop.height * 0.5) * h;
        return [cx - WASB_W * 0.5 * inv, cy - WASB_H * 0.5 * inv, inv, inv];
    }
    const inv = 1 / (WASB_W / Math.max(w, h));
    return [w * 0.5 - WASB_W * 0.5 * inv, h * 0.5 - WASB_H * 0.5 * inv, inv, inv];
}

function fillWasbFrame(rgba, w, h, dst, offset, masks, crop) {
    const [ox, oy, stepX, stepY] = wasbTransform(w, h, crop);
    const zero = [-MEAN[0] * INV_STD[0], -MEAN[1] * INV_STD[1], -MEAN[2] * INV_STD[2]];
    const rP = offset;
    const gP = offset + WASB_PLANE;
    const bP = offset + 2 * WASB_PLANE;
    const hasMasks = masks.length > 0;
    for (let dy = 0; dy < WASB_H; dy++) {
        const sy = oy + dy * stepY;
        const rowBase = dy * WASB_W;
        if (sy < 0 || sy >= h) {
            for (let dx = 0; dx < WASB_W; dx++) {
                dst[rP + rowBase + dx] = zero[0]; dst[gP + rowBase + dx] = zero[1]; dst[bP + rowBase + dx] = zero[2];
            }
            continue;
        }
        const y0 = Math.trunc(sy);
        const y1 = Math.min(y0 + 1, h - 1);
        const fy = Math.fround(sy - y0);
        const wy0 = Math.fround(1 - fy);
        const row0 = y0 * w * 4;
        const row1 = y1 * w * 4;
        const ny = sy / h;
        for (let dx = 0; dx < WASB_W; dx++) {
            const sx = ox + dx * stepX;
            const idx = rowBase + dx;
            if (sx < 0 || sx >= w || (hasMasks && isMasked(sx / w, ny, masks))) {
                dst[rP + idx] = zero[0]; dst[gP + idx] = zero[1]; dst[bP + idx] = zero[2];
                continue;
            }
            const x0 = Math.trunc(sx);
            const x1 = Math.min(x0 + 1, w - 1);
            const fx = Math.fround(sx - x0);
            const wx0 = Math.fround(1 - fx);
            const p00 = row0 + x0 * 4, p10 = row0 + x1 * 4, p01 = row1 + x0 * 4, p11 = row1 + x1 * 4;
            const w00 = Math.fround(wx0 * wy0), w10 = Math.fround(fx * wy0), w01 = Math.fround(wx0 * fy), w11 = Math.fround(fx * fy);
            for (let c = 0; c < 3; c++) {
                const v = (rgba[p00 + c] * w00 + rgba[p10 + c] * w10 + rgba[p01 + c] * w01 + rgba[p11 + c] * w11) / 255;
                dst[(c === 0 ? rP : c === 1 ? gP : bP) + idx] = (v - MEAN[c]) * INV_STD[c];
            }
        }
    }
}

function roundHalfEven(v) {
    const f = Math.floor(v);
    const d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
}

function moveNetGeometry(w, h, maxSide) {
    const scale = maxSide / Math.max(w, h);
    const sw = w * scale;
    const sh = h * scale;
    const tw = Math.ceil(Math.ceil(sw) / 32) * 32;
    const th = Math.ceil(Math.ceil(sh) / 32) * 32;
    return { scale, tw, th, padX: (tw - sw) * 0.5, padY: (th - sh) * 0.5 };
}

function fillMoveNet(rgba, w, h, g, dst, masks) {
    const inv = 1 / g.scale;
    const hasMasks = masks.length > 0;
    for (let dy = 0; dy < g.th; dy++) {
        const sy = (dy + 0.5 - g.padY) * inv - 0.5;
        const dstRow = dy * g.tw * 3;
        if (sy < -0.5 || sy >= h - 0.5) {
            dst.fill(0, dstRow, dstRow + g.tw * 3);
            continue;
        }
        const syc = Math.min(Math.max(sy, 0), h - 1);
        const y0 = Math.trunc(syc);
        const y1 = Math.min(y0 + 1, h - 1);
        const fy = syc - y0;
        const wy0 = 1 - fy;
        const row0 = y0 * w * 4;
        const row1 = y1 * w * 4;
        const ny = (syc + 0.5) / h;
        for (let dx = 0; dx < g.tw; dx++) {
            const sx = (dx + 0.5 - g.padX) * inv - 0.5;
            const di = dstRow + dx * 3;
            if (sx < -0.5 || sx >= w - 0.5) { dst[di] = 0; dst[di + 1] = 0; dst[di + 2] = 0; continue; }
            const sxc = Math.min(Math.max(sx, 0), w - 1);
            if (hasMasks && isMasked((sxc + 0.5) / w, ny, masks)) { dst[di] = 0; dst[di + 1] = 0; dst[di + 2] = 0; continue; }
            const x0 = Math.trunc(sxc);
            const x1 = Math.min(x0 + 1, w - 1);
            const fx = sxc - x0;
            const wx0 = 1 - fx;
            const p00 = row0 + x0 * 4, p10 = row0 + x1 * 4, p01 = row1 + x0 * 4, p11 = row1 + x1 * 4;
            const w00 = wx0 * wy0, w10 = fx * wy0, w01 = wx0 * fy, w11 = fx * fy;
            for (let c = 0; c < 3; c++) {
                dst[di + c] = roundHalfEven(rgba[p00 + c] * w00 + rgba[p10 + c] * w10 + rgba[p01 + c] * w01 + rgba[p11 + c] * w11);
            }
        }
    }
}

// Decodes the frames with the given presentation times (microseconds) at full display size and calls
// consume(ptsUs, rgba, w, h) in presentation order.
async function forEachFullFrame(ptsList, consume) {
    const { readId } = createRead(indicesAt(ptsList), 0);
    const rs = reads.get(readId);

    try {
        while (true) {
            await pump(rs, 1);
            if (rs.error) throw new Error(rs.error);
            const f = rs.queue.shift();
            if (!f) break;
            // consume returns 'keep' when it holds the pixels (it gives them back itself); otherwise they are reused.
            if ((await consume(Math.round(f.t * 1e6), f.pixels, f.w, f.h)) !== 'keep') giveBuffer(f.pixels);
        }
    } finally {
        endRead(readId);
    }
}

// Ball-pass reuse (HANDOFF.md 1B.3). Every requested frame runs in the triple that a fixed grid over the analysed
// frame sequence assigns to it (position / step, grouped by 3), so overlapping requests from the candidate check
// and the measuring stage ask for identical triples. Results (pixels above threshold) are cached per triple by exact
// frame times, crop, masks and backend; a cached entry serves any request at or above its threshold.
const WASB_FULL_STORE_THRESHOLD = 0.42; // lowest full-frame threshold the pipeline asks for
let wasbCache = new Map();
let wasbCalls = 0;
const wasbStats = { slots: 0, passes: 0, cachedSlots: 0 };

function selectablePos(ptsUs) {
    if (!video.selPos) {
        video.selPos = new Map();
        video.selectable.forEach((i, k) => video.selPos.set(video.ptsUs[i], k));
    }
    return video.selPos.get(ptsUs);
}

// Maps each emitted slot of the caller's triples to { pts: aligned triple, slot }. Falls back to the caller's own
// triple when a frame is not in the analysed sequence or the grid triple runs past either end of the video.
function alignTriples(triples) {
    const positions = [...new Set(triples.flatMap((tr) => tr.pts.map(selectablePos)))].filter((q) => q !== undefined).sort((a, b) => a - b);
    const gaps = [];
    for (let k = 1; k < positions.length; k++) gaps.push(positions[k] - positions[k - 1]);
    gaps.sort((a, b) => a - b);
    const step = Math.max(1, gaps.length ? gaps[gaps.length >> 1] : 1);
    const sel = video.selectable;
    const out = [];
    for (const tr of triples) {
        for (let slot = tr.from; slot < tr.to; slot++) {
            const q = selectablePos(tr.pts[slot]);
            if (q !== undefined) {
                const r = q % step, p = Math.floor(q / step), p0 = p - (p % 3);
                const qs = [p0, p0 + 1, p0 + 2].map((x) => x * step + r);
                if (qs[2] < sel.length) { out.push({ pts: qs.map((x) => video.ptsUs[sel[x]]), slot: p - p0 }); continue; }
            }
            out.push({ pts: tr.pts, slot });
        }
    }
    return out;
}

// Reuse must never fail an analysis: on any error but a download error, clear the cache and run this request
// the old way (the caller's own triples).
async function runWasb(m) {
    if (m.reuse === false) return runWasbOnce(m);
    try {
        return await runWasbOnce(m);
    } catch (err) {
        if (err?.download) throw err;
        wasbCache = new Map();
        return runWasbOnce({ ...m, reuse: false });
    }
}

async function runWasbOnce(m) {
    // onnxruntime-web 1.31.1: the WebGPU NHWC layout conversion gives wrong WASB heatmaps (max ~0.06 instead of
    // ~0.86 on the same frames); the NCHW layout matches the WASM and native results.
    const wasbBackend = m.backend === 'webgpu' ? 'webgpu-nchw' : m.backend;
    const requested = m.triples.map((tr) => ({ pts: tr.timestamps.map((t) => Math.round(t * 1e6)), from: tr.emitFrom, to: tr.emitTo }));
    // reuse false (diagnostics baseline): the caller's own triples, nothing shared between calls.
    const wanted = m.reuse === false
        ? requested.flatMap((tr) => Array.from({ length: tr.to - tr.from }, (_, k) => ({ pts: tr.pts, slot: tr.from + k })))
        : alignTriples(requested);
    const scope = `|${JSON.stringify(m.crop)}|${JSON.stringify(m.masks)}|${wasbBackend}` + (m.reuse === false ? `|call${++wasbCalls}` : '');
    const storeThreshold = m.crop ? m.threshold : Math.min(m.threshold, WASB_FULL_STORE_THRESHOLD);
    const usable = (key) => { const c = wasbCache.get(key); return c && c.threshold <= m.threshold ? c : null; };
    const triples = [];
    const queued = new Set();
    for (const w of wanted) {
        const key = w.pts.join(',') + scope;
        if (usable(key)) { wasbStats.cachedSlots++; continue; }
        if (queued.has(key)) continue;
        queued.add(key);
        triples.push({ pts: w.pts, key, from: 0, to: 3 });
    }
    wasbStats.slots += wanted.length;
    wasbStats.passes += triples.length;
    const uses = new Map();
    for (const tr of triples) for (const t of tr.pts) uses.set(t, (uses.get(t) ?? 0) + 1);
    const frames = new Map();
    const input = new Float32Array(9 * WASB_PLANE);
    const parts = [];
    let next = 0;
    let ms = 0;

    const runReady = async () => {
        while (next < triples.length && triples[next].pts.every((t) => frames.has(t))) {
            const tr = triples[next++];
            for (let k = 0; k < 3; k++) {
                const f = frames.get(tr.pts[k]);
                fillWasbFrame(f.rgba, f.w, f.h, input, k * 3 * WASB_PLANE, m.masks, m.crop);
            }
            const t0 = performance.now();
            const heat = await runModel('wasb_tennis.onnx', wasbBackend,
                (sess, ort) => ({ [sess.inputNames[0]]: new ort.Tensor('float32', input, [1, 9, WASB_H, WASB_W]) }));
            ms += performance.now() - t0;
            const slots = [];
            for (let slot = 0; slot < 3; slot++) {
                const idx = [];
                const val = [];
                const base = slot * WASB_PLANE;
                for (let i = 0; i < WASB_PLANE; i++) {
                    const v = heat[base + i];
                    if (v > storeThreshold) { idx.push(i); val.push(v); }
                }
                slots.push({ idx: Int32Array.from(idx), val: Float32Array.from(val) });
            }
            wasbCache.set(tr.key, { threshold: storeThreshold, slots });
            for (const t of tr.pts) {
                const left = uses.get(t) - 1;
                uses.set(t, left);
                if (left === 0) { giveBuffer(frames.get(t)?.rgba); frames.delete(t); }
            }
        }
    };

    await forEachFullFrame([...uses.keys()], async (t, rgba, w, h) => {
        frames.set(t, { rgba, w, h });
        await runReady();
        return 'keep';
    });
    await runReady();
    if (next < triples.length) throw new Error(`Only ${next}/${triples.length} ball passes ran: frames missing.`);

    for (const w of wanted) {
        const c = usable(w.pts.join(',') + scope);
        if (!c) throw new Error('Ball pass result missing.');
        const { idx, val } = c.slots[w.slot];
        const keep = [];
        for (let k = 0; k < val.length; k++) if (val[k] > m.threshold) keep.push(k);
        parts.push(Int32Array.of(keep.length), Int32Array.from(keep, (k) => idx[k]), Float32Array.from(keep, (k) => val[k]));
    }

    let total = 0;
    for (const p of parts) total += p.byteLength;
    const packed = new Uint8Array(total);
    let off = 0;
    for (const p of parts) { packed.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), off); off += p.byteLength; }
    return { pixels: packed, inferenceMs: ms, gpuFailures, gpuLost, decodeFailures, decodeInSoftware, wasbStats };
}

async function runPose(m) {
    const pts = m.timestamps.map((t) => Math.round(t * 1e6));
    const results = new Map();
    let ms = 0;
    await forEachFullFrame(pts, async (t, rgba, w, h) => {
        const g = moveNetGeometry(w, h, m.maxSide);
        const input = new Int32Array(g.tw * g.th * 3);
        fillMoveNet(rgba, w, h, g, input, m.masks);
        const t0 = performance.now();
        const data = await runModel('movenet_multipose_lightning.onnx', m.backend,
            (sess, ort) => ({ [sess.inputNames[0]]: new ort.Tensor('int32', input, [1, g.th, g.tw, 3]) }));
        results.set(t, Float32Array.from(data));
        ms += performance.now() - t0;
    });
    const per = 6 * 56;
    const packed = new Float32Array(pts.length * per);
    pts.forEach((t, k) => { const r = results.get(t); if (r) packed.set(r.subarray(0, per), k * per); });
    return { pixels: new Uint8Array(packed.buffer), inferenceMs: ms, gpuFailures, gpuLost, decodeFailures, decodeInSoftware };
}

// Thumbnails: the frame nearest each time, downscaled to `width`, as JPEG blobs (null when a frame failed).
// Uses the same decoder as the analysis, so it works where a hidden <video> element does not load frames.
function nearestPts(tUs) {
    const order = video.byPts;
    let lo = 0;
    let hi = order.length - 1;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (video.ptsUs[order[mid]] < tUs) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0 && Math.abs(video.ptsUs[order[lo - 1]] - tUs) <= Math.abs(video.ptsUs[order[lo]] - tUs)) lo--;
    return video.ptsUs[order[lo]];
}

// crops[i]: [x, y, w, h] normalised (null = whole frame). The frame is decoded at analysis size, then the crop is
// scaled to `width` pixels wide, so a crop around the contact keeps its detail.
async function thumbnails(times, width, crops) {
    if (video.byPts.length === 0) return times.map(() => null);
    const pts = times.map((t) => nearestPts(Math.round(t * 1e6)));
    const anyCrop = (crops ?? []).some(Boolean);
    const { readId } = createRead(indicesAt([...new Set(pts)]), anyCrop ? 0 : width);
    const rs = reads.get(readId);
    const out = times.map(() => null);
    try {
        while (true) {
            await pump(rs, 1);
            if (rs.error) throw new Error(rs.error);
            const f = rs.queue.shift();
            if (!f) break;
            const t = Math.round(f.t * 1e6);
            const frame = new OffscreenCanvas(f.w, f.h);
            const data = new Uint8ClampedArray(f.pixels.buffer, f.pixels.byteOffset, f.pixels.length);
            frame.getContext('2d').putImageData(new ImageData(data, f.w, f.h), 0, 0);
            giveBuffer(f.pixels);
            for (let i = 0; i < times.length; i++) {
                if (pts[i] !== t) continue;
                const c = crops?.[i];
                const [sx, sy, sw, sh] = c ? [c[0] * f.w, c[1] * f.h, c[2] * f.w, c[3] * f.h] : [0, 0, f.w, f.h];
                const w = Math.max(1, Math.round(width));
                const h = Math.max(1, Math.round((width * sh) / Math.max(1, sw)));
                const thumb = new OffscreenCanvas(w, h);
                thumb.getContext('2d').drawImage(frame, sx, sy, sw, sh, 0, 0, w, h);
                out[i] = await thumb.convertToBlob({ type: 'image/jpeg', quality: 0.8 });
            }
        }
    } finally {
        endRead(readId);
    }
    return out;
}

// Cuts each serve window [start, end] (seconds on the analysis timeline) into its own MP4: the compressed video
// samples from the keyframe before `start` to the last frame shown by `end`, copied without re-encoding.
// Returns per window { bytes, offset } where source time = clip time + offset, or null when the codec has no
// H.264/HEVC record to copy (the player then falls back to the whole file).
async function clips(windows) {
    const trak = mp4.getTrackById(video.track.id);
    const entry = trak.mdia.minf.stbl.stsd.entries[0];
    const record = entry.avcC ? 'avcDecoderConfigRecord' : entry.hvcC ? 'hevcDecoderConfigRecord' : null;
    const n = video.samples.length;
    const editUs = editOffsetUs(video.track.id);
    const out = [];
    for (const w of windows) {
        const startUs = Math.round(w.start * 1e6);
        const endUs = Math.round(w.end * 1e6);
        let first = n;
        let last = -1;
        for (let i = 0; i < n; i++) {
            const t = video.ptsUs[i];
            if (t + 1 >= startUs && t <= endUs) {
                if (i < first) first = i;
                if (i > last) last = i;
            }
        }
        if (!record || !video.description || last < first) {
            out.push(null);
            continue;
        }
        first = startKey(first, Math.max(0, startUs - 1));
        const samples = video.samples;
        const timescale = samples[first].timescale;
        const dts0 = samples[first].dts;
        const data = await readSampleData(samples, first, last);
        const clip = createFile();
        const id = clip.addTrack({
            timescale,
            width: video.track.track_width || video.track.video?.width,
            height: video.track.track_height || video.track.video?.height,
            type: entry.type,
            [record]: video.description.slice().buffer,
            duration: samples[last].dts + samples[last].duration - dts0,
            media_duration: samples[last].dts + samples[last].duration - dts0
        });
        clip.getTrackById(id).tkhd.matrix = trak.tkhd.matrix;
        for (let i = first; i <= last; i++) {
            const smp = samples[i];
            clip.addSample(id, data[i - first].slice(), {
                duration: smp.duration,
                dts: smp.dts - dts0,
                cts: smp.cts - dts0,
                is_sync: smp.is_sync
            });
        }
        const buffer = clip.getBuffer();
        out.push({ bytes: buffer.buffer ?? buffer, offset: (dts0 / timescale) + editUs / 1e6 });
    }
    return out;
}

// Device check before an analysis: decode the first frames (a hardware decode error switches this worker to
// software decoding), then run the ball model once on the GPU and on the CPU. When the GPU throws or its heatmap
// differs from the CPU's, the whole analysis runs on the CPU, so one run never mixes engines by surprise.
const SELF_TEST_MAX_DIFF = 0.05;

const SELF_TEST_MAX_PIXEL_DIFF = 3;

async function selfTest(backend) {
    const t0 = performance.now();
    const pts = video.byPts.slice(0, Math.min(3, video.byPts.length)).map((i) => video.ptsUs[i]);
    const frames = [];
    await forEachFullFrame(pts, async (t, rgba, w, h) => { frames.push({ rgba, w, h }); return 'keep'; });
    const hardwareFormats = [...frameFormats];

    // Decoder check: the same frames from the software decoder must match the hardware ones (mean absolute
    // difference per channel). Phones often return opaque GPU frames whose canvas colour conversion differs.
    let decodeDiff = null;
    if (!decodeInSoftware && frames.length > 0) {
        decodeInSoftware = true;
        const soft = [];
        try {
            await forEachFullFrame(pts, async (t, rgba, w, h) => { soft.push({ rgba, w, h }); return 'keep'; });
            let sum = 0;
            let n = 0;
            for (let k = 0; k < Math.min(frames.length, soft.length); k++) {
                const a = frames[k].rgba;
                const b = soft[k].rgba;
                if (a.length !== b.length) { sum = Infinity; n = 1; break; }
                for (let i = 0; i < a.length; i += 4) {
                    sum += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
                    n += 3;
                }
            }
            decodeDiff = n > 0 ? sum / n : null;
            if (decodeDiff !== null && decodeDiff > SELF_TEST_MAX_PIXEL_DIFF) {
                frames.length = 0;
                frames.push(...soft); // keep software decoding for the run
            } else {
                decodeInSoftware = false;
            }
        } catch {
            decodeInSoftware = false; // no software decoder: keep the hardware one
        }
    }
    while (frames.length < 3 && frames.length > 0) frames.push(frames[frames.length - 1]);

    let gpuDiff = null;
    let gpuError = null;
    if (!gpuLost && frames.length === 3 && backend !== 'wasm') {
        const input = new Float32Array(9 * WASB_PLANE);
        for (let k = 0; k < 3; k++) fillWasbFrame(frames[k].rgba, frames[k].w, frames[k].h, input, k * 3 * WASB_PLANE, [], null);
        const run = async (backend) => {
            const sess = await session('wasb_tennis.onnx', backend);
            const ort = await ortFor(backend.split('-')[0]);
            const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', input, [1, 9, WASB_H, WASB_W]) });
            const tensor = out[sess.outputNames[0]];
            const data = Float32Array.from(await tensor.getData());
            tensor.dispose?.();
            return data;
        };
        try {
            if (typeof navigator === 'undefined' || !('gpu' in navigator)) throw new Error('WebGPU is not available.');
            const gpu = await run('webgpu-nchw');
            const cpu = await run('wasm');
            let max = 0;
            for (let i = 0; i < gpu.length; i++) max = Math.max(max, Math.abs(gpu[i] - cpu[i]));
            gpuDiff = max;
            if (!(max <= SELF_TEST_MAX_DIFF)) gpuLost = true;
            // The CPU copy only served the comparison: free it (WebKit keeps a session's buffers until release).
            if (!gpuLost) await releaseModel('wasb_tennis.onnx|wasm');
        } catch (err) {
            if (err?.download) throw err; // a dropped download says nothing about the GPU
            gpuError = err instanceof Error ? err.message : String(err);
            gpuLost = true;
            for (const k of [...models.keys()]) if (k.includes('|webgpu')) models.delete(k);
        }
    }
    return {
        gpuLost, decodeInSoftware, gpuDiff, gpuError, decodeDiff,
        formats: hardwareFormats.join(','), frames: frames.length, ms: Math.round(performance.now() - t0)
    };
}

// Test hook: destroys the WebGPU device ORT uses, which reproduces a lost device on the next run.
async function loseGpuForTest() {
    const device = ortGpu ? await (await ortGpu).env?.webgpu?.device : null;
    if (device && typeof device.destroy === 'function') device.destroy();
    return { destroyed: !!device, gpuFailures, gpuLost };
}

const handlers = {
    loseGpuForTest: () => loseGpuForTest(),
    selfTest: (m) => selfTest(m.backend),
    thumbnails: (m) => thumbnails(m.times, m.width, m.crops),
    clips: (m) => clips(m.windows),
    failNextDecodeForTest: async () => { failNextDecodeForTest = true; return true; },
    breakAudioDecoderForTest: async () => { breakAudioDecoderForTest = true; return true; },
    aacAdtsChunks: (m) => aacAdtsChunks(m.chunkSeconds),
    decodeStatus: async () => ({ decodeFailures, decodeInSoftware }),
    gpuStatus: async () => ({ gpuFailures, gpuLost }),
    open: (m) => openFile(m.file, m.maxFps ?? 0),
    beginRead: (m) => beginRead(m.start, m.end, m.targetFps, m.maxWidth, m.pixels),
    beginReadAt: (m) => beginReadAt(m.timestamps, m.maxWidth),
    nextBatch: (m) => nextBatch(m.readId, m.maxFrames),
    endRead: (m) => endRead(m.readId),
    decodeAudio: () => decodeAudio(),
    runWasb: (m) => runWasb(m),
    runPose: (m) => runPose(m)
};

self.onmessage = async (e) => {
    const { id, op } = e.data;
    try {
        const result = await handlers[op](e.data);
        const transfer = [];
        if (result?.pixels?.buffer) transfer.push(result.pixels.buffer);
        if (result?.pcm?.buffer) transfer.push(result.pcm.buffer);
        self.postMessage({ id, ok: true, result }, transfer);
    } catch (err) {
        self.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
    }
};
