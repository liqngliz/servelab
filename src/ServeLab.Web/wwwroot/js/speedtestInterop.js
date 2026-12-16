import { isPhoneOrTablet } from './mediaInterop.js';

export async function getBrowserCapabilities() {
    const cpuOnly = isPhoneOrTablet();
    let hasWebGpu = false;
    if (!cpuOnly && 'gpu' in navigator) {
        try {
            hasWebGpu = (await navigator.gpu.requestAdapter()) !== null;
        } catch {
            hasWebGpu = false;
        }
    }

    return {
        userAgent: navigator.userAgent,
        cpuOnly,
        hardwareConcurrency: navigator.hardwareConcurrency || 0,
        hasWebCodecs: typeof VideoDecoder !== 'undefined',
        hasWebGpu
    };
}

function getSelectedFile(inputId) {
    const el = document.getElementById(inputId);
    if (!el || !el.files || el.files.length === 0) {
        return null;
    }
    return el.files[0];
}

export function getSelectedFileSummary(inputId) {
    const file = getSelectedFile(inputId);
    if (!file) return null;
    return { name: file.name, sizeBytes: file.size };
}

export function runDecodeBenchmark(videoInputId) {
    const file = getSelectedFile(videoInputId);
    if (!file) {
        return Promise.resolve({ supported: false, error: 'Pick an MP4/MOV video file first.' });
    }

    return new Promise((resolve, reject) => {
        const worker = new Worker(new URL('./decodeWorker.js', import.meta.url), { type: 'module' });
        worker.onmessage = (e) => {
            worker.terminate();
            if (e.data.ok) resolve(e.data.result);
            else reject(new Error(e.data.error));
        };
        worker.onerror = (err) => {
            worker.terminate();
            reject(new Error(err.message || 'Decode worker failed.'));
        };
        worker.postMessage({ file });
    });
}

// The ball detector shipped with the site (wwwroot/models), used when no file is picked.
const BUILT_IN_MODEL = new URL('../models/wasb_tennis.onnx', import.meta.url);

async function builtInModel() {
    const res = await fetch(BUILT_IN_MODEL);
    if (!res.ok) {
        throw new Error(`Built-in model not available (HTTP ${res.status}). Pick an ONNX model file instead.`);
    }
    return await res.blob();
}

export async function runInferenceBenchmark(modelInputId, backend, passes = 10, warmupPasses = 2) {
    let modelFile = getSelectedFile(modelInputId);
    if (!modelFile) {
        try {
            modelFile = await builtInModel();
        } catch (err) {
            return { backend, available: false, error: err.message };
        }
    }

    return await new Promise((resolve, reject) => {
        const worker = new Worker(new URL('./inferenceWorker.js', import.meta.url), { type: 'module' });
        worker.onmessage = (e) => {
            worker.terminate();
            if (e.data.ok) resolve(e.data.result);
            else reject(new Error(e.data.error));
        };
        worker.onerror = (err) => {
            worker.terminate();
            reject(new Error(err.message || 'Inference worker failed.'));
        };
        worker.postMessage({ modelFile, backend, passes, warmupPasses });
    });
}
