export async function loadModelRuntime(useGpu) {
    const bundle = useGpu ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs';
    const ort = await import(`../lib/ort/${bundle}`);
    ort.env.wasm.wasmPaths = new URL('../lib/ort/', import.meta.url).href;
    const limit = useGpu ? 4 : 6;
    const canShare = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
    ort.env.wasm.numThreads = canShare ? Math.max(1, Math.min(limit, navigator.hardwareConcurrency || 1)) : 1;
    ort.env.wasm.simd = true;
    return ort;
}
