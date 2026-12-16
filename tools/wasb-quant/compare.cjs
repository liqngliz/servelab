// Scores bench results (HANDOFF.md section 1C, model parity) and prints markdown tables.
//   node tools/wasb-quant/compare.cjs <quant dir>
// Per frame slot, top candidate: agree = both empty, or both present within 2 source px and 0.05 peak confidence.
// Reference: browser FP32 of the same engine, and the native ORT CPU FP32 candidates in manifest.json.
const fs = require('fs'), path = require('path');
const quant = path.resolve(process.argv[2]);
const manifest = JSON.parse(fs.readFileSync(path.join(quant, 'manifest.json')));
const variants = JSON.parse(fs.readFileSync(path.join(quant, 'models/variants.json')));
const items = manifest.items.filter(i => i.split === 'eval');
const MAX_PX = 2, MAX_C = 0.05;

const top = cands => { const m = new Map(); for (const [s, x, y, p] of cands) if (!m.has(s) || m.get(s)[2] < p) m.set(s, [x, y, p]); return m; };
function score(ref, cand, filter) {
    const r = { frames: 0, agree: 0, refPresent: 0, presentBoth: 0, lost: 0, added: 0, maxPx: 0, maxC: 0 };
    for (const i of items.filter(filter)) {
        const a = top(ref(i)), b = top(cand(i));
        for (let s = 0; s < 3; s++) {
            r.frames++;
            const pa = a.get(s), pb = b.get(s);
            if (pa) r.refPresent++;
            if (!pa && !pb) { r.agree++; continue; }
            if (pa && !pb) { r.lost++; continue; }
            if (!pa && pb) { r.added++; continue; }
            r.presentBoth++;
            const px = Math.hypot(pa[0] - pb[0], pa[1] - pb[1]), dc = Math.abs(pa[2] - pb[2]);
            r.maxPx = Math.max(r.maxPx, px); r.maxC = Math.max(r.maxC, dc);
            if (px <= MAX_PX && dc <= MAX_C) r.agree++;
        }
    }
    r.rate = r.frames ? r.agree / r.frames : 1;
    // Ball-present agreement: frames where the reference sees a ball, so empty frames cannot hide misses.
    r.presentAgree = r.refPresent ? (r.agree - (r.frames - r.refPresent - r.added)) / r.refPresent : 1;
    return r;
}
const pct = x => (100 * x).toFixed(1) + '%';
const med = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };

const files = fs.readdirSync(path.join(quant, 'results')).filter(f => /^bench-.*\.json$/.test(f)).sort();
const lines = [];
for (const f of files) {
    const b = JSON.parse(fs.readFileSync(path.join(quant, 'results', f)));
    const base = b.models.fp32;
    const baseMed = med(base.times);
    lines.push(`\n### ${b.engine} ${b.browserVersion}, ${b.threads} thread${b.threads > 1 ? 's' : ''}, isolated ${base.crossOriginIsolated}, cores ${base.hardwareConcurrency}, ${b.rounds} rounds x ${b.runsPerRound} runs\n`);
    lines.push('| Variant | Bytes | Init ms | Median ms/triple | Round medians | vs FP32 | Full agree (browser FP32) | Crop agree | Ball-present agree | Lost / added | Max px / conf | Native full / crop | Invalid |');
    lines.push('|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|');
    for (const [m, e] of Object.entries(b.models)) {
        if (e.error) { lines.push(`| ${m} | ${e.bytes} | load error: ${e.error.replace(/\|/g, '/')} |||||||||||`); continue; }
        const mm = med(e.times);
        let acc = ['', '', '', '', '', '', ''];
        if (e.accuracy && base.accuracy) {
            const cand = i => e.accuracy[i.id].c, bref = i => base.accuracy[i.id].c, nat = i => i.native;
            const full = score(bref, cand, i => !i.crop), crop = score(bref, cand, i => !!i.crop), all = score(bref, cand, () => true);
            const nf = score(nat, cand, i => !i.crop), nc = score(nat, cand, i => !!i.crop);
            const invalid = items.reduce((s, i) => s + e.accuracy[i.id].invalid, 0);
            acc = [pct(full.rate), pct(crop.rate), pct(all.presentAgree), `${all.lost} / ${all.added}`, `${all.maxPx.toFixed(2)} / ${all.maxC.toFixed(3)}`, `${pct(nf.rate)} / ${pct(nc.rate)}`, invalid];
        }
        lines.push(`| ${m} | ${e.bytes.toLocaleString('en')} | ${med(e.initMs).toFixed(0)} | ${mm.toFixed(1)} | ${e.roundMedians.join(', ')} | ${(mm / baseMed).toFixed(2)}x | ${acc.join(' | ')} |`);
    }
    // Strata for the most accurate quantized variant of this run.
    const withAcc = Object.entries(b.models).filter(([m, e]) => e.accuracy && m.startsWith('q'));
    if (withAcc.length && base.accuracy) {
        lines.push('\nPer stratum, agreement with browser FP32 (full and crop triples):\n');
        const strata = [...new Set(items.map(i => i.stratum))];
        lines.push(`| Variant | ${strata.join(' | ')} | ${['d1-match', 'practice', 'rec-match'].join(' | ')} |`);
        lines.push(`|---|${strata.map(() => '---:').join('|')}|---:|---:|---:|`);
        for (const [m, e] of withAcc) {
            const cand = i => e.accuracy[i.id].c, bref = i => base.accuracy[i.id].c;
            const cells = strata.map(s => pct(score(bref, cand, i => i.stratum === s).rate))
                .concat(['d1-match', 'practice', 'rec-match'].map(r => pct(score(bref, cand, i => i.recording === r).rate)));
            lines.push(`| ${m} | ${cells.join(' | ')} |`);
        }
    }
}
const out = lines.join('\n');
fs.writeFileSync(path.join(quant, 'results', 'comparison.md'), out + '\n');
console.log(out);
