// Times the single-layer models from microconv.py in the browser (wasm bundle, 1 and 6 threads).
//   node tools/wasb-quant/microbench.cjs <quant dir> [webkit|chrome]
const fs = require('fs'), http = require('http'), path = require('path');
const quant = path.resolve(process.argv[2]), engine = process.argv[3] || 'webkit';
const source = path.resolve(__dirname, '../..'), www = path.join(source, 'src/ServeLab.Web/wwwroot');
const pw = require(['Release', 'Debug'].map(c => path.join(source, `tests/ServeLab.E2E/bin/${c}/net10.0/.playwright/package`)).find(fs.existsSync));
const models = fs.readdirSync(path.join(quant, 'micro')).filter(f => f.endsWith('.onnx')).sort();
const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://x').pathname;
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin'); res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    if (u === '/') { res.setHeader('Content-Type', 'text/html'); return res.end('<title>micro</title>'); }
    const f = u.startsWith('/micro/') ? path.join(quant, u) : path.resolve(www, '.' + u);
    if (!fs.existsSync(f)) { res.writeHead(404); return res.end(); }
    res.setHeader('Content-Type', f.endsWith('.mjs') ? 'text/javascript' : f.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream');
    fs.createReadStream(f).pipe(res);
});
server.listen(0, '127.0.0.1', async () => {
    const browser = engine === 'chrome' ? await pw.chromium.launch({ channel: 'chrome' }) : await pw[engine].launch();
    try {
        for (const threads of [1, 6]) for (const m of models) {
            const page = await browser.newPage();
            await page.goto(`http://127.0.0.1:${server.address().port}/`);
            const ms = await page.evaluate(async ({ m, threads }) => {
                const ort = await import('/lib/ort/ort.wasm.min.mjs');
                ort.env.wasm.numThreads = threads; ort.env.wasm.wasmPaths = location.origin + '/lib/ort/';
                const s = await ort.InferenceSession.create('/micro/' + m, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
                const dims = s.inputMetadata?.[0]?.shape ?? null;
                const shape = dims ?? m.match(/conv(\d+)x\d+_(\d+)x(\d+)/).slice(1).map(Number).reduce((a, v, i) => i === 0 ? [1, v] : [...a, v], []);
                const x = new ort.Tensor('float32', Float32Array.from({ length: shape.reduce((a, b) => a * b) }, (_, i) => ((i * 7919) % 401) / 100 - 2), shape);
                const t = [];
                for (let k = 0; k < 23; k++) { const a = performance.now(); await s.run({ x }); if (k > 2) t.push(performance.now() - a); }
                await s.release();
                t.sort((a, b) => a - b); return t[t.length >> 1];
            }, { m, threads });
            await page.close();
            console.log(`${engine} t${threads} ${m.padEnd(32)} ${ms.toFixed(2)} ms`);
        }
    } finally { await browser.close(); server.close(); }
});
