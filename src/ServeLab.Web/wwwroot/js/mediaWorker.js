// Media worker: demux (mp4box.js), WebCodecs video/audio decode, frame selection by time.
// No analysis logic here (HANDOFF.md section 1): it only returns frames, timestamps and PCM.
import { createFile, DataStream, Endianness } from '../lib/mp4box/mp4box.all.mjs';
import * as ort from '../lib/ort/ort.webgpu.min.mjs';

ort.env.wasm.wasmPaths = new URL('../lib/ort/', import.meta.url).href;
// Single-threaded WASM so static hosting needs no COOP/COEP headers.
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const HEADER_CHUNK = 1 << 20;
const FEED_AHEAD = 24;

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

async function openFile(f) {
    file = f;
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
    const durationSeconds = vt.timescale > 0 && vt.duration > 0
        ? vt.duration / vt.timescale
        : (info.duration && info.timescale ? info.duration / info.timescale : 0);
    const rot90 = Math.abs(video.rotation) % 180 === 90;
    return {
        supported,
        error: supported ? null : `Video codec ${vt.codec} cannot be decoded by this browser.`,
        codec: vt.codec,
        width: config.codedWidth,
        height: config.codedHeight,
        displayWidth: rot90 ? config.codedHeight : config.codedWidth,
        displayHeight: rot90 ? config.codedWidth : config.codedHeight,
        rotationDegrees: video.rotation,
        frameCount: n,
        nominalFps: n > 1 && lastUs > firstUs ? ((n - 1) * 1e6) / (lastUs - firstUs) : 0,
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

// Chooses the frames a read returns, by presentation time.
// Native rate: every frame with start <= t < end. Target fps: for each grid time start + k/fps,
// the frame nearest to it (the same choice as FFmpeg's fps filter, round to nearest).
function selectFrames(startUs, endUs, targetFps) {
    const { byPts, ptsUs } = video;
    const inRange = byPts.filter((i) => ptsUs[i] >= startUs && ptsUs[i] < endUs);
    if (!targetFps || targetFps <= 0) return inRange;
    if (inRange.length === 0) return [];
    const picked = [];
    const stepUs = 1e6 / targetFps;
    let j = 0;
    for (let k = 0; ; k++) {
        const g = startUs + k * stepUs;
        if (g >= endUs) break;
        while (j + 1 < inRange.length && Math.abs(ptsUs[inRange[j + 1]] - g) < Math.abs(ptsUs[inRange[j]] - g)) j++;
        if (picked.length === 0 || picked[picked.length - 1] !== inRange[j]) picked.push(inRange[j]);
    }
    return picked;
}

function beginRead(startSeconds, endSeconds, targetFps, maxWidth) {
    const n = video.byPts.length;
    const firstUs = n > 0 ? video.ptsUs[video.byPts[0]] : 0;
    const lastUs = n > 0 ? video.ptsUs[video.byPts[n - 1]] : 0;
    const startUs = startSeconds == null ? firstUs : Math.round(startSeconds * 1e6);
    const endUs = endSeconds == null ? lastUs + 1 : Math.round(endSeconds * 1e6);
    return createRead(selectFrames(startUs, endUs, targetFps), maxWidth);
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
        maxWidth: maxWidth > 0 ? maxWidth : 0,
        decoder: null,
        nextSample: 0,
        lastSample: -1,
        index: 0,
        waiters: []
    };
    if (wanted.length > 0) {
        // Decode from the last key frame at or before the first wanted frame (decode order)
        // through the last wanted frame in decode order.
        const minDecode = Math.min(...wanted);
        let key = minDecode;
        while (key > 0 && !video.samples[key].is_sync) key--;
        rs.nextSample = key;
        rs.lastSample = Math.max(...wanted);
        rs.decoder = new VideoDecoder({
            output: (frame) => onFrame(rs, frame),
            error: (e) => { rs.error = e instanceof Error ? e.message : String(e); wake(rs); }
        });
        rs.decoder.configure(video.config);
    }
    reads.set(id, rs);
    return { readId: id, frameCount: wanted.length };
}

function wake(rs) {
    const w = rs.waiters;
    rs.waiters = [];
    for (const r of w) r();
}

function onFrame(rs, frame) {
    const t = frame.timestamp;
    if (!rs.wanted.has(t)) {
        frame.close();
        return;
    }
    rs.wanted.delete(t);
    rs.remaining--;
    const rot = video.rotation;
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
        if (rs.nextSample <= rs.lastSample) {
            if (rs.decoder.decodeQueueSize < FEED_AHEAD) {
                const to = Math.min(rs.lastSample, rs.nextSample + FEED_AHEAD - 1);
                const data = await readSampleData(video.samples, rs.nextSample, to);
                for (let i = rs.nextSample; i <= to; i++) {
                    const s = video.samples[i];
                    rs.decoder.decode(new EncodedVideoChunk({
                        type: s.is_sync ? 'key' : 'delta',
                        timestamp: video.ptsUs[i],
                        duration: Math.round((s.duration / s.timescale) * 1e6),
                        data: data[i - rs.nextSample]
                    }));
                }
                rs.nextSample = to + 1;
            } else {
                await new Promise((r) => { rs.waiters.push(r); setTimeout(r, 5); });
            }
        } else if (rs.remaining > 0) {
            await rs.decoder.flush();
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
    await pump(rs, maxFrames);
    if (rs.error) throw new Error(rs.error);
    const batch = rs.queue.splice(0, maxFrames);
    let total = 0;
    for (const f of batch) total += f.pixels.length;
    const pixels = new Uint8Array(total);
    const frames = [];
    let off = 0;
    for (const f of batch) {
        pixels.set(f.pixels, off);
        off += f.pixels.length;
        frames.push({ index: rs.index++, timestampSeconds: f.t, width: f.w, height: f.h });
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
async function decodeAudio() {
    if (!audio || typeof AudioDecoder === 'undefined') return null;
    const at = audio.track;
    const config = {
        codec: at.codec,
        sampleRate: at.audio.sample_rate,
        numberOfChannels: at.audio.channel_count
    };
    if (audio.description) config.description = audio.description;
    const support = await AudioDecoder.isConfigSupported(config);
    if (!support.supported) return null;

    const chunks = [];
    let error = null;
    const decoder = new AudioDecoder({
        output: (data) => {
            const n = data.numberOfFrames;
            const ch = data.numberOfChannels;
            const mono = new Float32Array(n);
            const tmp = new Float32Array(n);
            for (let c = 0; c < ch; c++) {
                data.copyTo(tmp, { planeIndex: c, format: 'f32-planar' });
                for (let i = 0; i < n; i++) mono[i] += tmp[i] / ch;
            }
            chunks.push({ t: data.timestamp, mono });
            data.close();
        },
        error: (e) => { error = e instanceof Error ? e.message : String(e); }
    });
    decoder.configure(support.config ?? config);
    const samples = audio.samples;
    for (let from = 0; from < samples.length && !error; from += 512) {
        const to = Math.min(samples.length - 1, from + 511);
        const data = await readSampleData(samples, from, to);
        for (let i = from; i <= to; i++) {
            const s = samples[i];
            decoder.decode(new EncodedAudioChunk({
                type: 'key',
                timestamp: Math.round((s.cts / s.timescale) * 1e6),
                duration: Math.round((s.duration / s.timescale) * 1e6),
                data: data[i - from]
            }));
        }
        while (decoder.decodeQueueSize > 64) await new Promise((r) => setTimeout(r, 1));
    }
    await decoder.flush();
    decoder.close();
    if (error) throw new Error(error);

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

async function session(name, backend) {
    const key = `${name}|${backend}`;
    if (!models.has(key)) {
        const url = new URL(`../models/${name}`, import.meta.url);
        models.set(key, (async () => {
            const res = await fetch(url);
            if (!res.ok) throw new Error(`Model ${name} could not be loaded (${res.status}).`);
            const bytes = new Uint8Array(await res.arrayBuffer());
            // backend: "webgpu" | "wasm", optional suffixes "-nchw" (WebGPU layout) and "-basic" (graph optimisation).
            const [ep, ...flags] = backend.split('-');
            const provider = ep === 'webgpu' && flags.includes('nchw') ? { name: 'webgpu', preferredLayout: 'NCHW' } : ep;
            return ort.InferenceSession.create(bytes, {
                executionProviders: [provider],
                graphOptimizationLevel: flags.includes('basic') ? 'basic' : 'all'
            });
        })());
    }
    return models.get(key);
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
    const index = new Map();
    video.ptsUs.forEach((t, i) => index.set(t, i));
    const wanted = [];
    for (const t of ptsList) {
        const i = index.get(t);
        if (i === undefined) throw new Error(`No frame at ${t / 1e6} s.`);
        wanted.push(i);
    }
    const { readId } = createRead([...new Set(wanted)], 0);
    const rs = reads.get(readId);
    try {
        while (true) {
            await pump(rs, 1);
            if (rs.error) throw new Error(rs.error);
            const f = rs.queue.shift();
            if (!f) break;
            await consume(Math.round(f.t * 1e6), f.pixels, f.w, f.h);
        }
    } finally {
        endRead(readId);
    }
}

async function runWasb(m) {
    // onnxruntime-web 1.31.1: the WebGPU NHWC layout conversion gives wrong WASB heatmaps (max ~0.06 instead of
    // ~0.86 on the same frames); the NCHW layout matches the WASM and native results.
    const sess = await session('wasb_tennis.onnx', m.backend === 'webgpu' ? 'webgpu-nchw' : m.backend);
    const triples = m.triples.map((tr) => ({ pts: tr.timestamps.map((t) => Math.round(t * 1e6)), from: tr.emitFrom, to: tr.emitTo }));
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
            const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', input, [1, 9, WASB_H, WASB_W]) });
            const tensor = out[sess.outputNames[0]];
            const heat = await tensor.getData();
            tensor.dispose?.();
            ms += performance.now() - t0;
            for (let slot = tr.from; slot < tr.to; slot++) {
                const idx = [];
                const val = [];
                const base = slot * WASB_PLANE;
                for (let i = 0; i < WASB_PLANE; i++) {
                    const v = heat[base + i];
                    if (v > m.threshold) { idx.push(i); val.push(v); }
                }
                parts.push(Int32Array.of(idx.length), Int32Array.from(idx), Float32Array.from(val));
            }
            for (const t of tr.pts) {
                const left = uses.get(t) - 1;
                uses.set(t, left);
                if (left === 0) frames.delete(t);
            }
        }
    };

    await forEachFullFrame([...uses.keys()], async (t, rgba, w, h) => {
        frames.set(t, { rgba, w, h });
        await runReady();
    });
    await runReady();
    if (next < triples.length) throw new Error(`Only ${next}/${triples.length} ball passes ran: frames missing.`);

    let total = 0;
    for (const p of parts) total += p.byteLength;
    const packed = new Uint8Array(total);
    let off = 0;
    for (const p of parts) { packed.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), off); off += p.byteLength; }
    return { pixels: packed, inferenceMs: ms };
}

async function runPose(m) {
    const sess = await session('movenet_multipose_lightning.onnx', m.backend);
    const pts = m.timestamps.map((t) => Math.round(t * 1e6));
    const results = new Map();
    let ms = 0;
    await forEachFullFrame(pts, async (t, rgba, w, h) => {
        const g = moveNetGeometry(w, h, m.maxSide);
        const input = new Int32Array(g.tw * g.th * 3);
        fillMoveNet(rgba, w, h, g, input, m.masks);
        const t0 = performance.now();
        const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('int32', input, [1, g.th, g.tw, 3]) });
        const tensor = out[sess.outputNames[0]];
        results.set(t, Float32Array.from(await tensor.getData()));
        tensor.dispose?.();
        ms += performance.now() - t0;
    });
    const per = 6 * 56;
    const packed = new Float32Array(pts.length * per);
    pts.forEach((t, k) => { const r = results.get(t); if (r) packed.set(r.subarray(0, per), k * per); });
    return { pixels: new Uint8Array(packed.buffer), inferenceMs: ms };
}

const handlers = {
    open: (m) => openFile(m.file),
    beginRead: (m) => beginRead(m.start, m.end, m.targetFps, m.maxWidth),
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
