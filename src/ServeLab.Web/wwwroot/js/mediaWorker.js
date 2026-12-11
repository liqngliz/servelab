// Media worker: demux (mp4box.js), WebCodecs video/audio decode, frame selection by time.
// No analysis logic here (HANDOFF.md section 1): it only returns frames, timestamps and PCM.
import { createFile, DataStream, Endianness } from '../lib/mp4box/mp4box.all.mjs';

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
    const wanted = selectFrames(startUs, endUs, targetFps);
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

const handlers = {
    open: (m) => openFile(m.file),
    beginRead: (m) => beginRead(m.start, m.end, m.targetFps, m.maxWidth),
    nextBatch: (m) => nextBatch(m.readId, m.maxFrames),
    endRead: (m) => endRead(m.readId),
    decodeAudio: () => decodeAudio()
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
