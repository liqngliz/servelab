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
export async function thumbnails(inputId, times, width) {
    let urls = times.map(() => '');
    try {
        const media = await import('./mediaInterop.js');
        urls = await media.thumbnailsFromFile(inputId, times, width);
    } catch {
        // fall back to the <video> element below
    }
    const missing = times.map((t, i) => (urls[i] ? -1 : i)).filter((i) => i >= 0);
    if (missing.length === 0) return urls;
    try {
        const fromVideo = await thumbnailsFromVideo(inputId, missing.map((i) => times[i]), width);
        missing.forEach((i, k) => { urls[i] = fromVideo[k] ?? ''; });
    } catch {
        // leave the gaps empty
    }
    return urls;
}

async function thumbnailsFromVideo(inputId, times, width) {
    const file = fileOf(inputId);
    if (!file) return [];
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    const loaded = once(video, 'loadeddata');
    video.src = urlFor(file);
    await loaded;

    const height = Math.round(width * video.videoHeight / Math.max(1, video.videoWidth));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    const out = [];
    for (const t of times) {
        try {
            await seek(video, t);
            ctx.drawImage(video, 0, 0, width, height);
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

/** Plays [start, end] of the picked file in `videoEl` and draws `overlay` on `canvasEl` in step with it. */
export async function play(videoEl, canvasEl, inputId, start, end, overlay) {
    stop();
    const file = fileOf(inputId);
    if (!file) throw new Error('The video file is no longer selected.');
    const url = urlFor(file);
    if (videoEl.dataset.src !== url) {
        const loaded = once(videoEl, 'loadeddata');
        videoEl.src = url;
        videoEl.dataset.src = url;
        await loaded;
    }

    canvasEl.width = overlay.width;
    canvasEl.height = overlay.height;
    const ctx = canvasEl.getContext('2d');
    const state = { raf: 0, stopped: false };
    current = { videoEl, state };

    await seek(videoEl, start);
    const draw = () => {
        if (state.stopped) return;
        const t = videoEl.currentTime;
        drawOverlay(ctx, overlay, t);
        if (t >= end && !videoEl.paused) videoEl.pause();
        state.raf = requestAnimationFrame(draw);
    };
    draw();
    try {
        await videoEl.play();
    } catch {
        // Autoplay can be refused; the native controls still play it.
    }
}

export function stop() {
    if (!current) return;
    current.state.stopped = true;
    cancelAnimationFrame(current.state.raf);
    current.videoEl.pause();
    current = null;
}

function drawOverlay(ctx, o, t) {
    const scale = o.width / 1280;
    ctx.clearRect(0, 0, o.width, o.height);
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
