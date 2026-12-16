// Browser timing and accuracy for WASB variants (HANDOFF.md section 1).
// From Source, after a Debug or Release build of tests/ServeLab.E2E (Playwright driver):
//   node tools/wasb-quant/bench.cjs <quant dir> [engines=webkit,chrome] [threads=6,1] [rounds=3]
// Serves src/ServeLab.Web/wwwroot (the shipped ORT bundle) with COOP/COEP, <quant dir>/models and tensors.
// BENCH_NO_ACCURACY=1: timing only.
// Writes <quant dir>/results/bench-<engine>-t<threads>.json; compare.cjs scores them.
const fs = require('fs'), http = require('http'), path = require('path'), crypto = require('crypto');

const quant = path.resolve(process.argv[2]);
const engines = (process.argv[3] || 'webkit,chrome').split(',');
const threadSets = (process.argv[4] || '6,1').split(',').map(Number);
const rounds = +(process.argv[5] || 3);
const RUNS = 5, WARMUP = 2;
const source = path.resolve(__dirname, '../..');
const www = path.join(source, 'src/ServeLab.Web/wwwroot');
const driver = ['Release', 'Debug'].map(c => path.join(source, `tests/ServeLab.E2E/bin/${c}/net10.0/.playwright/package`)).find(fs.existsSync);
if (!driver) throw new Error('Build tests/ServeLab.E2E first (Playwright driver).');
const pw = require(driver);

const manifest = JSON.parse(fs.readFileSync(path.join(quant, 'manifest.json')));
const variants = JSON.parse(fs.readFileSync(path.join(quant, 'models/variants.json')));
const models = Object.keys(variants).filter(k => variants[k].file && !variants[k].loadError && !variants[k].duplicateOf);
const evalItems = manifest.items.filter(i => i.split === 'eval');
// Timing set: one full frame and one crop per recording, identical tensors for every model.
const timing = ['d1-match', 'practice', 'rec-match'].flatMap(r => [
    evalItems.find(i => i.recording === r && !i.crop), evalItems.find(i => i.recording === r && i.crop)]);
const sha = f => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const modelPath = m => m === 'fp32' ? path.join(www, 'models/wasb_tennis.onnx') : path.join(quant, 'models', variants[m].file);

const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://localhost');
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cache-Control', 'no-store');
    let file;
    if (url.pathname === '/') { res.setHeader('Content-Type', 'text/html'); return res.end('<title>wasb bench</title>'); }
    if (url.pathname.startsWith('/variant/')) file = modelPath(decodeURIComponent(url.pathname.slice(9)));
    else if (url.pathname.startsWith('/tensors/')) file = path.join(quant, url.pathname);
    else file = path.resolve(www, '.' + url.pathname);
    if (!fs.existsSync(file)) { res.writeHead(404); return res.end(); }
    res.setHeader('Content-Type', file.endsWith('.mjs') ? 'text/javascript' : file.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream');
    fs.createReadStream(file).pipe(res);
});

// In-page: load, time and decode. decodeCandidates ports WasbBallCodec.ExtractCandidates.
async function inPage({ model, threads, timing, items, warmup, runs, doAccuracy }) {
    const ort = await import('/lib/ort/ort.wasm.min.mjs');
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = location.origin + '/lib/ort/';
    const W = 512, H = 288, P = W * H;
    const load = async f => new Float32Array(await (await fetch('/' + f)).arrayBuffer());
    const t0 = performance.now();
    let session;
    try {
        session = await ort.InferenceSession.create('/variant/' + encodeURIComponent(model), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    } catch (e) { return { error: String(e.message || e).slice(0, 400) }; }
    const initMs = performance.now() - t0;
    const run = async data => (await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', data, [1, 9, H, W]) }))[session.outputNames[0]].data;

    const tensors = [];
    for (const i of timing) tensors.push(await load(i.tensor));
    for (let k = 0; k < warmup; k++) await run(tensors[k % tensors.length]);
    const times = [];
    for (let k = 0; k < runs; k++) for (const t of tensors) { const s = performance.now(); await run(t); times.push(performance.now() - s); }

    const masked = (nx, ny, masks) => masks.some(([x, y, w, h]) => nx >= x && nx <= x + w && ny >= y && ny <= y + h);
    function transform(srcW, srcH, crop) {
        if (crop) {
            const [cx0, cy0, cw, ch] = crop, cropW = cw * srcW, cropH = ch * srcH;
            const inv = 1 / Math.min(W / cropW, H / cropH), cx = (cx0 + cw / 2) * srcW, cy = (cy0 + ch / 2) * srcH;
            return [cx - W / 2 * inv, cy - H / 2 * inv, inv];
        }
        const inv = Math.max(srcW, srcH) / W;
        return [srcW / 2 - W / 2 * inv, srcH / 2 - H / 2 * inv, inv];
    }
    function decodeCandidates(hm, off, srcW, srcH, thr, masks, max, crop) {
        let maxVal = 0;
        for (let i = 0; i < P; i++) if (hm[off + i] > maxVal) maxVal = hm[off + i];
        if (maxVal <= thr) return [];
        const visited = new Uint8Array(P), queue = new Int32Array(P), out = [];
        const [ox, oy, step] = transform(srcW, srcH, crop);
        for (let s = 0; s < P; s++) {
            if (visited[s] || hm[off + s] <= thr) continue;
            let head = 0, tail = 0, sw = 0, sx = 0, sy = 0, peak = 0;
            visited[s] = 1; queue[tail++] = s;
            while (head < tail) {
                const cur = queue[head++], y = (cur / W) | 0, x = cur - y * W, w = hm[off + cur];
                sw += w; sx += x * w; sy += y * w; if (w > peak) peak = w;
                for (let dy = -1; dy <= 1; dy++) {
                    const ny = y + dy; if (ny < 0 || ny >= H) continue;
                    for (let dx = -1; dx <= 1; dx++) {
                        if (!dx && !dy) continue;
                        const nx = x + dx; if (nx < 0 || nx >= W) continue;
                        const n = ny * W + nx;
                        if (visited[n] || hm[off + n] <= thr) continue;
                        visited[n] = 1; queue[tail++] = n;
                    }
                }
            }
            if (sw <= 0) continue;
            const X = ox + sx / sw * step, Y = oy + sy / sw * step;
            if (X < 0 || X > srcW || Y < 0 || Y > srcH || masked(X / srcW, Y / srcH, masks)) continue;
            out.push([X, Y, peak, sw]);
        }
        return out.sort((a, b) => b[3] - a[3]).slice(0, max);
    }

    const accuracy = {};
    if (doAccuracy) {
        for (const i of items) {
            const hm = await run(await load(i.tensor));
            let invalid = 0;
            for (let k = 0; k < hm.length; k++) if (!(hm[k] >= 0 && hm[k] <= 1)) invalid++;
            const c = [];
            for (let slot = 0; slot < 3; slot++)
                for (const [x, y, p, sw] of decodeCandidates(hm, slot * P, i.srcW, i.srcH, i.threshold, i.masks, i.maxCandidates, i.crop))
                    c.push([slot, +x.toFixed(3), +y.toFixed(3), +p.toFixed(5), +sw.toFixed(4)]);
            accuracy[i.id] = { c, invalid };
        }
    }
    await session.release();
    return { initMs, times, accuracy, crossOriginIsolated: self.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency, ort: ort.env.versions?.web };
}

server.listen(0, '127.0.0.1', async () => {
    const base = `http://127.0.0.1:${server.address().port}`;
    fs.mkdirSync(path.join(quant, 'results'), { recursive: true });
    const masks = manifest.masks;
    const items = evalItems.map(i => ({ ...i, masks }));
    try {
        for (const engine of engines) {
            const browser = engine === 'chrome' ? await pw.chromium.launch({ channel: 'chrome' }) : await pw[engine].launch();
            for (const threads of threadSets) {
                const result = { engine, browserVersion: browser.version(), threads, rounds, runsPerRound: RUNS * timing.length, timing: timing.map(i => i.id), models: {} };
                for (const m of models) result.models[m] = { sha256: sha(modelPath(m)), bytes: fs.statSync(modelPath(m)).size, initMs: [], times: [], roundMedians: [] };
                for (let r = 0; r < rounds; r++) {
                    // Rotate and alternate model order each round so drift and warm-up do not favour one model.
                    const order = models.slice(r % models.length).concat(models.slice(0, r % models.length));
                    if (r % 2) order.reverse();
                    for (const m of order) {
                        const page = await browser.newPage();
                        await page.goto(base);
                        const doAccuracy = r === 0 && threads === threadSets[0] && !process.env.BENCH_NO_ACCURACY;
                        const out = await page.evaluate(inPage, { model: m, threads, timing, items, warmup: WARMUP, runs: RUNS, doAccuracy });
                        await page.close();
                        const e = result.models[m];
                        if (out.error) { e.error = out.error; console.log(engine, threads, m, 'ERROR', out.error); continue; }
                        Object.assign(e, { crossOriginIsolated: out.crossOriginIsolated, hardwareConcurrency: out.hardwareConcurrency, ortVersion: out.ort });
                        e.initMs.push(+out.initMs.toFixed(1));
                        e.times.push(...out.times.map(t => +t.toFixed(2)));
                        const sorted = out.times.slice().sort((a, b) => a - b);
                        e.roundMedians.push(+sorted[sorted.length >> 1].toFixed(2));
                        if (doAccuracy) e.accuracy = out.accuracy;
                        console.log(engine, `t${threads}`, `round ${r + 1}`, m, 'median', sorted[sorted.length >> 1].toFixed(1), 'ms, init', out.initMs.toFixed(0), 'ms');
                    }
                }
                fs.writeFileSync(path.join(quant, 'results', `bench-${engine}-t${threads}.json`), JSON.stringify(result));
            }
            await browser.close();
        }
    } catch (e) { console.error(e); process.exitCode = 1; } finally { server.close(); }
});
