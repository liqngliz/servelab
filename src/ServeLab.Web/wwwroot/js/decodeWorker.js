import { createFile, DataStream, Endianness } from '../lib/mp4box/mp4box.all.mjs';

function extractCodecDescription(mp4file, trackId) {
    const trak = mp4file.getTrackById(trackId);
    const entries = trak?.mdia?.minf?.stbl?.stsd?.entries ?? [];
    for (const entry of entries) {
        const box = entry.avcC || entry.hvcC || entry.vpcC || entry.av1C;
        if (box) {
            const stream = new DataStream(undefined, 0, Endianness.BIG_ENDIAN);
            box.write(stream);
            return new Uint8Array(stream.buffer, 8);
        }
    }
    return undefined;
}

async function decodeVideoFile(file) {
    if (typeof VideoDecoder === 'undefined') {
        return { supported: false, error: 'WebCodecs VideoDecoder is not supported in this browser.' };
    }

    const tRead0 = performance.now();
    const arrayBuffer = await file.arrayBuffer();
    const tDemux0 = performance.now();

    const samples = [];
    let videoTrack = null;
    let description = undefined;

    await new Promise((resolve, reject) => {
        const mp4file = createFile();
        mp4file.onError = (err) => reject(new Error(String(err)));
        mp4file.onReady = (info) => {
            if (!info.videoTracks || info.videoTracks.length === 0) {
                reject(new Error('No video track found in file.'));
                return;
            }
            videoTrack = info.videoTracks[0];
            description = extractCodecDescription(mp4file, videoTrack.id);
            mp4file.setExtractionOptions(videoTrack.id, null, { nbSamples: Math.max(1000, videoTrack.nb_samples || 1000) });
            mp4file.start();
        };
        mp4file.onSamples = (_id, _user, batch) => {
            for (const s of batch) {
                samples.push(s);
            }
        };

        arrayBuffer.fileStart = 0;
        mp4file.appendBuffer(arrayBuffer);
        mp4file.flush();
        resolve();
    });

    const demuxMs = performance.now() - tDemux0;

    if (!videoTrack || samples.length === 0) {
        return { supported: false, error: 'Could not extract video frames from container.' };
    }

    const config = {
        codec: videoTrack.codec,
        codedWidth: videoTrack.video?.width || videoTrack.track_width,
        codedHeight: videoTrack.video?.height || videoTrack.track_height,
        hardwareAcceleration: 'prefer-hardware'
    };
    if (description) {
        config.description = description;
    }

    const support = await VideoDecoder.isConfigSupported(config);
    if (!support.supported) {
        return {
            supported: false,
            codec: videoTrack.codec,
            width: config.codedWidth,
            height: config.codedHeight,
            error: `Video codec ${videoTrack.codec} is not supported by WebCodecs in this browser.`
        };
    }

    let decodedFrames = 0;
    let decodeError = null;

    const decoder = new VideoDecoder({
        output: (frame) => {
            decodedFrames++;
            frame.close();
        },
        error: (err) => {
            decodeError = err instanceof Error ? err.message : String(err);
        }
    });

    const tDecode0 = performance.now();
    decoder.configure(support.config ?? config);

    for (const sample of samples) {
        if (decodeError) break;
        const chunk = new EncodedVideoChunk({
            type: sample.is_sync ? 'key' : 'delta',
            timestamp: Math.round((sample.cts * 1e6) / sample.timescale),
            duration: Math.round((sample.duration * 1e6) / sample.timescale),
            data: sample.data
        });
        decoder.decode(chunk);
    }

    await decoder.flush();
    const decodeMs = performance.now() - tDecode0;
    decoder.close();

    if (decodeError) {
        return { supported: false, codec: videoTrack.codec, error: decodeError };
    }

    const durationSeconds = videoTrack.timescale > 0
        ? (videoTrack.duration || 0) / videoTrack.timescale
        : 0;

    return {
        supported: true,
        codec: videoTrack.codec,
        width: config.codedWidth,
        height: config.codedHeight,
        durationSeconds,
        frameCount: decodedFrames,
        readMs: tDemux0 - tRead0,
        demuxMs,
        decodeMs,
        totalMs: demuxMs + decodeMs,
        error: null
    };
}

self.onmessage = async (event) => {
    try {
        const result = await decodeVideoFile(event.data.file);
        self.postMessage({ ok: true, result });
    } catch (err) {
        self.postMessage({ ok: false, error: err instanceof Error ? err.message : String(err) });
    }
};
