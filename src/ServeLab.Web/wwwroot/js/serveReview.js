// Serve review: thumbnails and playback of each analysed serve from the user's own file (never uploaded),
// with the detected court, the ball detections and the fitted path drawn on a canvas over the video.
const objectUrls = new WeakMap();

function fileOf(inputId) {
    return document.getElementById(inputId)?.files?.[0] ?? null;
}

function urlFor(file) {
    let url = objectUrls.get(file);
    if (!url) {
        url = URL.createObjectURL(file);
        objectUrls.set(file, url);
    }
    return url;
}

function once(target, event, timeoutMs = 10000) {
    return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
            target.removeEventListener(event, onEvent);
            reject(new Error(`Timed out waiting for ${event}.`));
        }, timeoutMs);
        function onEvent() {
            clearTimeout(timer);
            resolve();
        }
        target.addEventListener(event, onEvent, { once: true });
    });
}

async function seek(video, t) {
    const target = Math.min(Math.max(0, t), Math.max(0, (video.duration || t) - 0.05));
    const seeked = once(video, 'seeked');
    video.currentTime = target;
    await seeked;
}

/** One image URL per time, `width` pixels wide: decoded in the media worker, then a <video> element for any gaps. */
export async function thumbnails(inputId, times, width, crops = null) {
    let urls = times.map(() => '');
    try {
        const media = await import('./mediaInterop.js');
        urls = await media.thumbnailsFromFile(inputId, times, width, crops);
    } catch (err) {
        console.warn('Thumbnails from the media worker failed; trying the video element.', err);
    }
    const missing = times.map((t, i) => (urls[i] ? -1 : i)).filter((i) => i >= 0);
    if (missing.length === 0) return urls;
    try {
        const fromVideo = await thumbnailsFromVideo(inputId, missing.map((i) => times[i]), width, missing.map((i) => crops?.[i] ?? null));
        missing.forEach((i, k) => { urls[i] = fromVideo[k] ?? ''; });
    } catch (err) {
        console.warn('Thumbnails from the video element failed.', err);
    }
    return urls;
}

async function thumbnailsFromVideo(inputId, times, width, crops) {
    const file = fileOf(inputId);
    if (!file) return [];
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    const loaded = once(video, 'loadeddata');
    video.src = urlFor(file);
    await loaded;

    const vw = video.videoWidth, vh = video.videoHeight;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const out = [];
    for (let k = 0; k < times.length; k++) {
        const t = times[k];
        const c = crops?.[k];
        const [sx, sy, sw, sh] = c ? [c[0] * vw, c[1] * vh, c[2] * vw, c[3] * vh] : [0, 0, vw, vh];
        canvas.width = width;
        canvas.height = Math.max(1, Math.round((width * sh) / Math.max(1, sw)));
        try {
            await seek(video, t);
            ctx.drawImage(video, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
            out.push(canvas.toDataURL('image/jpeg', 0.75));
        } catch {
            out.push('');
        }
    }
    video.removeAttribute('src');
    video.load();
    return out;
}

let current = null;
let clipSet = { inputId: null, file: null, clips: new Map() };

const clipKey = (start, end) => `${start.toFixed(3)}|${end.toFixed(3)}`;

/**
 * Cuts every serve window [start, end] of the picked file into its own short MP4 (no re-encode) for playback.
 * Returns how many clips were cut; a window without a clip plays from the whole file.
 */
export async function prepareClips(inputId, windows) {
    const file = fileOf(inputId);
    for (const c of clipSet.clips.values()) if (c) URL.revokeObjectURL(c.url);
    clipSet = { inputId, file, clips: new Map() };
    if (!file || windows.length === 0) return 0;
    let cut = windows.map(() => null);
    try {
        const media = await import('./mediaInterop.js');
        cut = await media.clipsFromFile(inputId, windows.map(([start, end]) => ({ start, end })));
    } catch (err) {
        // play from the whole file
        clipSet.error = String(err?.message ?? err);
    }
    windows.forEach(([start, end], i) => clipSet.clips.set(clipKey(start, end), cut[i] ?? null));
    return cut.filter(Boolean).length;
}

// Export: one zip. Rendering takes seconds, so on an iPhone the share sheet needs a second tap ("Save to Files");
// elsewhere the zip downloads as soon as it is ready.
let prepared = [];
let preparedMissing = 0;
let preparedZip = null;
// A saved analysis opened from its zip: { inputId, prefix, files: Map(name -> Blob), urls: Map(name -> url) }.
let archive = null;

function recorderType() {
    for (const t of ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm']) {
        if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported?.(t)) return t;
    }
    return null;
}

export function resetExport() {
    prepared = [];
    preparedMissing = 0;
    preparedZip = null;
}

// Rendered serve videos, one per label, for the current picked file: the player and the download use the same
// video. Renders run one at a time (each plays the serve in real time). `renderGen` drops renders of an old file.
let rendered = new Map(); // label -> Promise<File | null>
let renderChain = Promise.resolve();
let renderGen = 0;
let renderKey = null;

/** Drops every rendered serve video (a new analysis or a new file). */
export function resetRenders() {
    renderGen++;
    rendered = new Map();
    renderKey = null;
}

function readyRender(label) {
    const p = rendered.get(label);
    return p && p.settled ? p.value : null;
}

/** Labels whose serve video is rendered and ready. */
export function renderedLabels(labels) {
    return labels.filter((l) => readyRender(l));
}

/**
 * Renders serve `label` once (later calls share the same render) and returns whether it has a video. A render
 * interrupted by the tab going to the background is not kept, so the next call tries again.
 */
export async function ensureRendered(inputId, label, start, end, overlay, caption, contact) {
    const file = fileOf(inputId);
    if (renderKey !== null && renderKey !== file) resetRenders();
    renderKey = file;
    let p = rendered.get(label);
    if (!p) {
        const gen = renderGen;
        const job = renderChain.then(() => (gen === renderGen ? renderServe(inputId, start, end, overlay, caption, contact, label) : null));
        renderChain = job.catch(() => null);
        p = job.then((f) => {
            p.settled = true;
            p.value = gen === renderGen ? f : null;
            if (!p.value && rendered.get(label) === p) rendered.delete(label);
            return p.value;
        }, () => {
            if (rendered.get(label) === p) rendered.delete(label);
            return null;
        });
        rendered.set(label, p);
    }
    return !!(await p);
}

/** Download step: adds serve `label`'s video to the zip (rendering it now if it is not ready). */
export async function renderServeClip(inputId, name, label, start, end, overlay, caption, contact) {
    // Opened from a saved analysis: the serve video is already in the zip.
    if (archive && archive.inputId === inputId) {
        const saved = archiveClip(label);
        if (saved) { prepared.push(new File([saved.blob], saved.name, { type: saved.blob.type })); return true; }
        preparedMissing++;
        return false;
    }
    if (await ensureRendered(inputId, label, start, end, overlay, caption, contact)) {
        prepared.push(readyRender(label));
        return true;
    }
    preparedMissing++;
    return false;
}

// The extras drawn on every frame of a serve video and on the live player: a ring on the ball at contact and one
// caption line at the bottom centre (the font shrinks to fit the width). `ctx` is in overlay pixels.
function drawExtras(ctx, overlay, t, caption, contact) {
    const k = overlay.width / 1280;
    if (contact && t >= contact[0] - 0.02) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 3 * k;
        ctx.beginPath();
        ctx.arc(contact[1], contact[2], 16 * k, 0, Math.PI * 2);
        ctx.stroke();
    }
    if (!caption || caption.length === 0) return;
    const text = caption.join('  ·  ');
    let fs = Math.round(30 * k);
    ctx.font = `600 ${fs}px system-ui, -apple-system, sans-serif`;
    const maxW = overlay.width * 0.92;
    const tw = ctx.measureText(text).width;
    if (tw > maxW) {
        fs = Math.floor(fs * maxW / tw);
        ctx.font = `600 ${fs}px system-ui, -apple-system, sans-serif`;
    }
    const pad = 12 * k;
    const w = ctx.measureText(text).width + 2 * pad;
    const h = fs + 2 * pad;
    const x = (overlay.width - w) / 2;
    const y = overlay.height - h - 20 * k;
    ctx.fillStyle = 'rgba(10, 20, 30, 0.72)';
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    ctx.fillText(text, overlay.width / 2, y + h / 2);
    ctx.textAlign = 'start';
}

/**
 * Renders one serve as its own video: the frames of [start, end] with the court, ball detections, fitted flight,
 * contact ring and caption drawn on them. Recorded from a canvas in real time (MediaRecorder, MP4 where the browser
 * records it, else WebM), long side at most 1280 px, no sound. Null when this browser cannot record, the clip fails
 * or the tab went to the background (frames stop being drawn there).
 */
async function renderServe(inputId, start, end, overlay, caption, contact, label) {
    const type = recorderType();
    const file = fileOf(inputId);
    if (!type || !file || typeof HTMLCanvasElement.prototype.captureStream !== 'function' || document.hidden) return null;
    const clip = clipFor(inputId, file, start, end);
    const offset = clip ? clip.offset : 0;
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    let hidden = false;
    const onHidden = () => { if (document.hidden) hidden = true; };
    document.addEventListener('visibilitychange', onHidden);
    try {
        const loaded = once(video, 'loadeddata', 20000);
        video.src = clip ? clip.url : urlFor(file);
        await loaded;
        const from = start - offset, to = end - offset;
        await seek(video, from);

        const s = Math.min(1, 1280 / Math.max(overlay.width, overlay.height));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(overlay.width * s / 2) * 2;
        canvas.height = Math.round(overlay.height * s / 2) * 2;
        const ctx = canvas.getContext('2d');
        const frame = () => {
            const t = video.currentTime + offset;
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            ctx.setTransform(s, 0, 0, s, 0, 0);
            drawOverlay(ctx, overlay, t, false);
            drawExtras(ctx, overlay, t, caption, contact);
        };
        frame();

        const stream = canvas.captureStream(30);
        const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 6_000_000 });
        const chunks = [];
        rec.ondataavailable = (e) => { if (e.data?.size) chunks.push(e.data); };
        const stopped = once(rec, 'stop', 60000);
        rec.start(250);
        let raf = 0;
        const loop = () => { frame(); if (video.currentTime < to && !video.ended) raf = requestAnimationFrame(loop); };
        raf = requestAnimationFrame(loop);
        await video.play();
        await new Promise((resolve) => {
            const check = () => (video.currentTime >= to || video.ended || hidden ? resolve() : setTimeout(check, 30));
            check();
        });
        cancelAnimationFrame(raf);
        frame();
        video.pause();
        rec.stop();
        await stopped;
        stream.getTracks().forEach((tr) => tr.stop());
        if (hidden) return null;
        const ext = type.startsWith('video/mp4') ? 'mp4' : 'webm';
        const blob = new Blob(chunks, { type: type.split(';')[0] });
        if (blob.size === 0) return null;
        return new File([blob], `${label}.${ext}`, { type: blob.type });
    } catch {
        return null;
    } finally {
        document.removeEventListener('visibilitychange', onHidden);
        video.removeAttribute('src');
        video.load();
    }
}

const isIOS = () => /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

function download(file) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(file);
    a.download = file.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}

async function blobOfUrl(url) {
    if (!url) return null;
    try {
        const r = await fetch(url);
        return r.ok ? await r.blob() : null;
    } catch {
        return null;
    }
}

/**
 * Packs `${name}.zip`: analysis.json, serves.csv, the rendered serve videos and a thumbnail per serve
 * (thumbnails/serveNN.jpg). Where no tap is needed to save (computers, Android) it downloads at once.
 * Returns { name, bytes, missing, needsTap, downloaded }.
 */
export async function buildExport(name, json, csv, thumbUrls, labels) {
    const entries = [
        { name: 'analysis.json', data: json },
        { name: 'serves.csv', data: csv },
        ...prepared.map((f) => ({ name: f.name, data: f })),
    ];
    for (let i = 0; i < thumbUrls.length; i++) {
        const b = await blobOfUrl(thumbUrls[i]);
        if (b) entries.push({ name: `thumbnails/${labels[i]}.jpg`, data: b });
    }
    const { makeZip } = await import('./zip.js');
    const blob = await makeZip(entries);
    preparedZip = new File([blob], `${name}.zip`, { type: 'application/zip' });
    const needsTap = isIOS() && !!navigator.canShare?.({ files: [preparedZip] });
    if (!needsTap) download(preparedZip);
    return { name: preparedZip.name, bytes: preparedZip.size, missing: preparedMissing, needsTap, downloaded: !needsTap };
}

/**
 * Saves the packed zip from a tap: the share sheet on an iPhone (Save to Files), a download elsewhere.
 * Returns 'shared', 'downloaded' or 'cancelled'. Nothing is awaited before navigator.share.
 */
export async function saveExport() {
    if (!preparedZip) throw new Error('Nothing prepared.');
    if (isIOS() && navigator.canShare?.({ files: [preparedZip] })) {
        try {
            await navigator.share({ files: [preparedZip] });
            return 'shared';
        } catch (err) {
            if (err?.name === 'AbortError') return 'cancelled';
        }
    }
    download(preparedZip);
    return 'downloaded';
}

/**
 * Opens a saved analysis zip picked in the file input `inputId`. Returns the text of analysis.json; the videos and
 * thumbnails stay in this module for archiveThumbnails / playArchived / renderServeClip.
 */
export async function openArchive(inputId) {
    const file = fileOf(inputId);
    if (!file) throw new Error('Pick the .zip of a saved analysis.');
    const { readZip } = await import('./zip.js');
    const files = await readZip(file);
    const jsonName = [...files.keys()].filter((n) => n.split('/').pop() === 'analysis.json').sort((a, b) => a.length - b.length)[0];
    if (!jsonName) throw new Error('This zip has no analysis.json: pick a zip saved with Download analysis.');
    closeArchive();
    archive = { inputId, prefix: jsonName.slice(0, jsonName.length - 'analysis.json'.length), files, urls: new Map() };
    return await files.get(jsonName).text();
}

export function closeArchive() {
    if (!archive) return;
    for (const u of archive.urls.values()) URL.revokeObjectURL(u);
    archive = null;
}

function archiveUrl(name) {
    if (!archive || !archive.files.has(name)) return '';
    let u = archive.urls.get(name);
    if (!u) {
        u = URL.createObjectURL(archive.files.get(name));
        archive.urls.set(name, u);
    }
    return u;
}

function archiveClip(label) {
    if (!archive) return null;
    for (const ext of ['mp4', 'webm', 'mov']) {
        const n = `${archive.prefix}${label}.${ext}`;
        if (archive.files.has(n)) return { name: `${label}.${ext}`, blob: archive.files.get(n), url: archiveUrl(n) };
    }
    return null;
}

/** Thumbnail URL per label from the opened zip ('' when missing). */
export function archiveThumbnails(labels) {
    return labels.map((l) => archiveUrl(`${archive?.prefix ?? ''}thumbnails/${l}.jpg`));
}

/** Labels of the serves whose video is in the opened zip. */
export function archiveClipLabels(labels) {
    return labels.filter((l) => archiveClip(l));
}

const fileUrls = new WeakMap();

// Plays a finished serve video (tracking and numbers already drawn in); the overlay canvas stays empty.
async function playFile(videoEl, canvasEl, file, kind) {
    canvasEl.getContext('2d').clearRect(0, 0, canvasEl.width, canvasEl.height);
    let url = fileUrls.get(file);
    if (!url) {
        url = URL.createObjectURL(file);
        fileUrls.set(file, url);
    }
    if (videoEl.dataset.src !== url) {
        const loaded = once(videoEl, 'loadeddata');
        videoEl.src = url;
        videoEl.dataset.src = url;
        await loaded;
    }
    videoEl.dataset.clip = kind;
    videoEl._span = [0, videoEl.duration || 0];
    videoEl.currentTime = 0;
    current = { videoEl, state: { raf: 0, stopped: false } };
    try {
        await videoEl.play();
    } catch {
        // Autoplay can be refused; the native controls still play it.
    }
}

/** Plays a saved serve video from the opened zip. */
export async function playArchived(videoEl, canvasEl, label) {
    stop();
    const clip = archiveClip(label);
    if (!clip) throw new Error('No video of this serve in the saved analysis: only serves used in the stats were saved.');
    await playFile(videoEl, canvasEl, clip.blob, 'saved');
}

export function clipError() {
    return clipSet.error ?? null;
}

function clipFor(inputId, file, start, end) {
    if (clipSet.inputId !== inputId || clipSet.file !== file) return null;
    return clipSet.clips.get(clipKey(start, end)) ?? null;
}

/**
 * Plays [start, end] (seconds on the analysis timeline) in `videoEl` and draws `overlay` on `canvasEl` in step.
 * Uses the serve's own cut clip when prepareClips made one, otherwise the whole file held to [start, end].
 */
export async function play(videoEl, canvasEl, inputId, start, end, overlay, label = null, caption = null, contact = null) {
    stop();
    const file = fileOf(inputId);
    if (!file) throw new Error('The video file is no longer selected.');
    // The serve's rendered video (the same file as the download) once it is ready.
    const done = label && renderKey === file ? readyRender(label) : null;
    if (done) {
        await playFile(videoEl, canvasEl, done, 'rendered');
        return;
    }
    const clip = clipFor(inputId, file, start, end);
    const url = clip ? clip.url : urlFor(file);
    const offset = clip ? clip.offset : 0;
    if (videoEl.dataset.src !== url) {
        const loaded = once(videoEl, 'loadeddata');
        videoEl.src = url;
        videoEl.dataset.src = url;
        await loaded;
    }
    videoEl.dataset.clip = clip ? 'serve' : 'file';
    videoEl._span = [start - offset, end - offset];

    canvasEl.width = overlay.width;
    canvasEl.height = overlay.height;
    const ctx = canvasEl.getContext('2d');
    const state = { raf: 0, stopped: false };
    current = { videoEl, state };

    // Clip time + offset = analysis time. Playback stays inside [start, end]: a clip starts at the keyframe
    // before the serve, and the whole-file fallback holds the rest of the session.
    const from = start - offset;
    const to = end - offset;
    const clamp = () => {
        if (state.stopped) return;
        const t = videoEl.currentTime;
        if (t < from - 0.05 || t > to + 0.05) videoEl.currentTime = Math.max(0, from);
    };
    const restart = () => {
        if (!state.stopped && videoEl.currentTime >= to - 0.05) videoEl.currentTime = Math.max(0, from);
    };
    videoEl.addEventListener('seeked', clamp);
    videoEl.addEventListener('play', restart);
    state.cleanup = () => {
        videoEl.removeEventListener('seeked', clamp);
        videoEl.removeEventListener('play', restart);
    };

    await seek(videoEl, from);
    const draw = () => {
        if (state.stopped) return;
        const t = videoEl.currentTime;
        if (t >= to && !videoEl.paused) videoEl.pause();
        if (t >= from - 0.05 && t <= to + 0.05) {
            drawOverlay(ctx, overlay, t + offset);
            drawExtras(ctx, overlay, t + offset, caption, contact);
        } else ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
        state.raf = requestAnimationFrame(draw);
    };
    draw();
    try {
        await videoEl.play();
    } catch {
        // Autoplay can be refused; the native controls still play it.
    }
}

/** Play or pause from a tap on the video or the button; at the end it starts the serve again. */
export function togglePlay(videoEl) {
    if (!videoEl.paused) { videoEl.pause(); return; }
    const [from, to] = videoEl._span ?? [0, videoEl.duration || 0];
    if (videoEl.currentTime >= to - 0.05 || videoEl.ended) videoEl.currentTime = from;
    videoEl.play().catch(() => {});
}

/** Wires the seek bar under the player to the serve's span of the video (once per pair). */
export function bindSeek(videoEl, rangeEl) {
    if (rangeEl._bound) return;
    rangeEl._bound = true;
    const span = () => {
        const [from, to] = videoEl._span ?? [0, videoEl.duration || 0];
        return [from, Math.max(from + 0.01, to || videoEl.duration || from + 0.01)];
    };
    let raf = 0;
    const show = () => {
        const [from, to] = span();
        rangeEl.value = String(Math.round(1000 * Math.min(1, Math.max(0, (videoEl.currentTime - from) / (to - from)))));
        raf = videoEl.paused ? 0 : requestAnimationFrame(show);
    };
    videoEl.addEventListener('play', () => { if (!raf) raf = requestAnimationFrame(show); });
    videoEl.addEventListener('timeupdate', () => { if (!raf) show(); });
    videoEl.addEventListener('seeked', () => { if (!raf) show(); });
    rangeEl.addEventListener('input', () => {
        const [from, to] = span();
        videoEl.currentTime = from + (Number(rangeEl.value) / 1000) * (to - from);
    });
}

export function stop() {
    if (!current) return;
    current.state.stopped = true;
    current.state.cleanup?.();
    cancelAnimationFrame(current.state.raf);
    current.videoEl.pause();
    current = null;
}

function drawOverlay(ctx, o, t, clear = true) {
    const scale = o.width / 1280;
    if (clear) ctx.clearRect(0, 0, o.width, o.height);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    // Detected court (lines and net), through the camera of the frame on screen when the analysis has one.
    let lines = o.lines;
    if (o.courtFrames && o.courtFrames.length > 0) {
        let best = o.courtFrames[0];
        for (const f of o.courtFrames) if (Math.abs(f.t - t) < Math.abs(best.t - t)) best = f;
        lines = best.lines;
    }
    ctx.strokeStyle = 'rgba(127, 227, 255, 0.85)';
    ctx.lineWidth = 2 * scale;
    for (const line of lines) {
        ctx.beginPath();
        for (let i = 0; i < line.length; i += 2) {
            if (i === 0) ctx.moveTo(line[0], line[1]);
            else ctx.lineTo(line[i], line[i + 1]);
        }
        ctx.stroke();
    }

    // Fitted path up to now.
    const path = o.path.filter(p => p[0] <= t);
    if (path.length > 1) {
        ctx.strokeStyle = '#d6f23a';
        ctx.lineWidth = 3 * scale;
        ctx.beginPath();
        ctx.moveTo(path[0][1], path[0][2]);
        for (const p of path) ctx.lineTo(p[1], p[2]);
        ctx.stroke();
    }

    // Ball detections up to now; the latest is drawn larger.
    const seen = o.ball.filter(p => p[0] <= t);
    ctx.fillStyle = 'rgba(255, 143, 177, 0.9)';
    for (let i = 0; i < seen.length; i++) {
        const latest = i === seen.length - 1 && t - seen[i][0] < 0.1;
        ctx.beginPath();
        ctx.arc(seen[i][1], seen[i][2], (latest ? 7 : 3.5) * scale, 0, Math.PI * 2);
        ctx.fill();
    }
}

export function userAgent() {
    return navigator.userAgent;
}
