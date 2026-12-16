// Scores BallPassReuseE2ETests reports (SERVELAB_REUSE_OUT) against validation/serve_shot_times.csv.
//   node tools/wasb-quant/score-reuse.cjs <report dir>
// Match: measured serve contact within 0.3 s of a labelled Serve. Label: overlay speed, mph x 1.609344.
// Compared speed: Stage4EndToEndValidationTests.ReferenceComparisonSpeed (50/50 travel/end blend), not impact speed.
const fs = require('fs'), path = require('path');
const dir = path.resolve(process.argv[2]);
const csv = fs.readFileSync(path.resolve(__dirname, '../../validation/serve_shot_times.csv'), 'utf8').trim().split('\n').slice(1).map(l => l.split(','));
const labels = csv.filter(c => c[1] === 'Serve').map(c => ({ video: c[0].replace('.mp4', ''), contact: +c[3], kmh: +c[8] * 1.609344, end: c[12] }));
const comparison = m => m.FlightAverageSpeedKmh != null && m.FlightEndSpeedKmh != null
    ? (m.FlightAverageSpeedKmh + m.FlightEndSpeedKmh) / 2
    : m.IsNetFault && m.FlightEndSpeedKmh != null ? m.FlightEndSpeedKmh : (m.FlightAverageSpeedKmh ?? m.SpeedKmh);
const med = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
console.log('| Video | Reuse | Total s | Model s | Passes | Measured | Matched (near) | Speeds | Within ±15% | >30% | Median abs err | Mean signed |');
console.log('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.json')).sort()) {
    const r = JSON.parse(fs.readFileSync(path.join(dir, f)));
    const video = f.replace(/-reuse-(on|off)\.json$/, '');
    const mine = labels.filter(l => l.video === video);
    const ms = r.result.Measurements;
    const errs = [];
    let matched = 0, near = 0;
    for (const m of ms) {
        const t = m.Serve.ContactSeconds;
        const l = mine.reduce((b, x) => Math.abs(x.contact - t) < Math.abs((b?.contact ?? 1e9) - t) ? x : b, null);
        if (!l || Math.abs(l.contact - t) > 0.3) continue;
        matched++;
        if (l.end === 'near') near++;
        const v = comparison(m);
        if (typeof v === 'number' && l.kmh > 0) errs.push((v - l.kmh) / l.kmh);
    }
    const abs = errs.map(Math.abs);
    console.log(`| ${video} | ${f.includes('-on') ? 'on' : 'off'} | ${(r.totalMs / 1000).toFixed(0)} | ${(r.inferenceMs / 1000).toFixed(0)} | ${r.wasb.passes} | ${ms.length} | ${matched} (${near}) | ${errs.length} | ${abs.filter(e => e <= 0.15).length} | ${abs.filter(e => e > 0.30).length} | ${(100 * med(abs)).toFixed(1)}% | ${(100 * errs.reduce((a, b) => a + b, 0) / errs.length).toFixed(1)}% |`);
}
