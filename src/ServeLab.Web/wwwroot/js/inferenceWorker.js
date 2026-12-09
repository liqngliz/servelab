import * as ort from '../lib/ort/ort.webgpu.min.mjs';

ort.env.wasm.wasmPaths = new URL('../lib/ort/', import.meta.url).href;
// Keep WASM single-threaded so static hosting needs no COOP/COEP headers.
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

async function runInference({ modelFile, backend, passes, warmupPasses }) {
    if (backend === 'webgpu') {
        if (!('gpu' in navigator)) {
            return { backend, available: false, error: 'navigator.gpu is unavailable in this browser.' };
        }
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            return { backend, available: false, error: 'No WebGPU adapter available.' };
        }
    }

    const modelBytes = new Uint8Array(await modelFile.arrayBuffer());

    const tCreate0 = performance.now();
    const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: [backend],
        graphOptimizationLevel: 'all'
    });
    const sessionCreateMs = performance.now() - tCreate0;

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    // WASB-SBDT tennis input shape: [1, 9, 288, 512] (3 stacked RGB frames -> 3 heatmaps).
    const framesPerPass = 3;
    const height = 288;
    const width = 512;
    const inputSize = 1 * (framesPerPass * 3) * height * width;
    const inputData = new Float32Array(inputSize);
    for (let i = 0; i < inputSize; i++) {
        inputData[i] = ((i % 255) / 255.0 - 0.45) / 0.225;
    }

    const inputTensor = new ort.Tensor('float32', inputData, [1, framesPerPass * 3, height, width]);
    const feeds = { [inputName]: inputTensor };

    const tWarm0 = performance.now();
    for (let i = 0; i < warmupPasses; i++) {
        const res = await session.run(feeds);
        const out = res[outputName];
        await out.getData();
        out.dispose();
    }
    const warmupMs = performance.now() - tWarm0;

    let outputShape = [];
    const tRun0 = performance.now();
    for (let i = 0; i < passes; i++) {
        const res = await session.run(feeds);
        const out = res[outputName];
        // Read back output to CPU so WebGPU completes full GPU execution per pass.
        await out.getData();
        outputShape = Array.from(out.dims);
        out.dispose();
    }
    const totalInferenceMs = performance.now() - tRun0;

    inputTensor.dispose();
    await session.release();

    return {
        backend,
        available: true,
        error: null,
        sessionCreateMs,
        warmupMs,
        passes,
        framesPerPass,
        totalFrames: passes * framesPerPass,
        totalInferenceMs,
        outputShape
    };
}

self.onmessage = async (event) => {
    try {
        const result = await runInference(event.data);
        self.postMessage({ ok: true, result });
    } catch (err) {
        self.postMessage({
            ok: true,
            result: {
                backend: event.data.backend,
                available: false,
                error: err instanceof Error ? err.message : String(err)
            }
        });
    }
};
