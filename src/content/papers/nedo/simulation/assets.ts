// Asset loader for gzipped NeDO binary meshes (.nedo) and 9D weights (.nedo).

export interface RawMeshAsset {
    vertexCount: number;
    tetCount: number;
    restPositions: Float32Array; // [N * 3]
    tets: Uint32Array; // [T * 4]
}

export interface WeightsAsset {
    paramCount: number;
    contactScale: number;
    initialScale: number;
    // Checkpoint order (FP32) or pre-packed GPU order (raw IEEE-754 f16 bits in Uint16Array)
    weights: Float32Array | Uint16Array;
    isF16: boolean;
}

export const WEIGHT_OFFSETS = {
    inputEnc0W: 0, // (96, 9)
    inputEnc0B: 864, // (96,)
    inputEnc2W: 960, // (96, 96)
    inputEnc2B: 10176, // (96,)
    norm1W: 10272, // (96,)
    norm1B: 10368, // (96,)
    projW: 10464, // (96, 96)
    projB: 19680, // (96,)
    norm2W: 19776, // (96,)
    norm2B: 19872, // (96,)
    mlp0W: 19968, // (384, 96)
    mlp0B: 56832, // (384,)
    mlp2W: 57216, // (96, 384)
    mlp2B: 94080, // (96,)
    outNormW: 94176, // (96,)
    outNormB: 94272, // (96,)
    dir0W: 94368, // (96, 96)
    dir0B: 103584, // (96,)
    dir2W: 103680, // (3, 96)
    dir2B: 103968, // (3,)
    scale0W: 103971, // (96, 96)
    scale0B: 113187, // (96,)
    scale2W: 113283, // (3, 96)
    scale2B: 113571, // (3,)
    totalParams: 113574,
} as const;

// Pack 32 output channels at a time for the 16 shader lanes. Each lane
// reads one adjacent pair of weights for outputs (lane, lane + 16).
// All other checkpoint offsets (biases, norms and small heads) stay scalar.
export function packDenseWeights(weights: Float32Array): Float32Array {
    const packed = weights.slice();
    const matrices = [
        [WEIGHT_OFFSETS.inputEnc2W, 96, 96],
        [WEIGHT_OFFSETS.projW, 96, 96],
        [WEIGHT_OFFSETS.mlp0W, 96, 384],
        [WEIGHT_OFFSETS.mlp2W, 384, 96],
        [WEIGHT_OFFSETS.dir0W, 96, 96],
    ];
    for (const [offset, inputs, outputs] of matrices) {
        let dest = offset;
        for (let block = 0; block < outputs; block += 32) {
            for (let k = 0; k < inputs; k++) {
                for (let lane = 0; lane < 16; lane++) {
                    const src = offset + (block + lane) * inputs + k;
                    packed[dest++] = weights[src];
                    packed[dest++] = weights[src + 16 * inputs];
                }
            }
        }
    }
    return packed;
}

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

/** Convert FP32 array to IEEE-754 binary16 bits in Uint16Array (no Float16Array required). */
export function float32ToFloat16Bits(src: Float32Array): Uint16Array {
    const out = new Uint16Array(src.length);
    for (let i = 0; i < src.length; i++) {
        _f32View[0] = src[i];
        const bits = _u32View[0];
        const sign = (bits >>> 16) & 0x8000;
        const exp = ((bits >>> 23) & 0xff) - 127;
        const frac = bits & 0x7fffff;
        if (exp === 128) {
            out[i] = sign | 0x7c00 | (frac ? 0x0200 : 0);
        } else if (exp > 15) {
            out[i] = sign | 0x7c00;
        } else if (exp >= -14) {
            const halfFrac = (frac + 0x1000) >>> 13;
            out[i] = sign | (((exp + 15) << 10) + halfFrac);
        } else if (exp >= -24) {
            const shift = -14 - exp;
            const mant = (0x800000 | frac) >>> (shift + 13);
            out[i] = sign | mant;
        } else {
            out[i] = sign;
        }
    }
    return out;
}

/** Convert IEEE-754 binary16 bits in Uint16Array to Float32Array (no Float16Array required). */
export function float16BitsToFloat32(src: Uint16Array): Float32Array {
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) {
        const h = src[i];
        const sign = (h & 0x8000) << 16;
        const exp = (h >>> 10) & 0x1f;
        const frac = h & 0x03ff;
        if (exp === 0) {
            if (frac === 0) {
                _u32View[0] = sign;
            } else {
                let m = frac;
                let e = -14;
                while ((m & 0x0400) === 0) {
                    m <<= 1;
                    e--;
                }
                _u32View[0] = sign | ((e + 127) << 23) | ((m & 0x03ff) << 13);
            }
        } else if (exp === 31) {
            _u32View[0] = sign | 0x7f800000 | (frac << 13);
        } else {
            _u32View[0] = sign | ((exp + 112) << 23) | (frac << 13);
        }
        out[i] = _f32View[0];
    }
    return out;
}

export async function fetchGzippedBinary(
    url: string,
    signal?: AbortSignal,
): Promise<ArrayBuffer> {
    const res = await fetch(url, { signal });
    if (!res.ok) {
        throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
    }
    const raw = await res.arrayBuffer();
    signal?.throwIfAborted();
    const bytes = new Uint8Array(raw);
    // Check gzip magic bytes 0x1f 0x8b (in case a proxy/CDN already decompressed it)
    if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
        if (typeof DecompressionStream === "undefined") {
            throw new Error(
                "DecompressionStream is not supported in this browser",
            );
        }
        const ds = new DecompressionStream("gzip");
        const stream = new Blob([bytes]).stream().pipeThrough(ds);
        const out = await new Response(stream).arrayBuffer();
        signal?.throwIfAborted();
        return out;
    }
    return raw;
}

export async function loadMeshAsset(
    url: string,
    signal?: AbortSignal,
): Promise<RawMeshAsset> {
    const buffer = await fetchGzippedBinary(url, signal);
    const view = new DataView(buffer);
    const magic = String.fromCharCode(
        view.getUint8(0),
        view.getUint8(1),
        view.getUint8(2),
        view.getUint8(3),
    );
    if (magic !== "NEDO") {
        throw new Error(`Invalid mesh asset header: ${magic}`);
    }
    const version = view.getUint32(4, true);
    if (version !== 1) {
        throw new Error(`Unsupported mesh asset version: ${version}`);
    }
    const vertexCount = view.getUint32(8, true);
    const tetCount = view.getUint32(12, true);
    const vertBytes = vertexCount * 3 * 4;
    const tetBytes = tetCount * 4 * 4;
    if (buffer.byteLength !== 16 + vertBytes + tetBytes) {
        throw new Error(
            `Unexpected mesh asset byte size: ${buffer.byteLength}`,
        );
    }
    const restPositions = new Float32Array(buffer, 16, vertexCount * 3);
    const tets = new Uint32Array(buffer, 16 + vertBytes, tetCount * 4);
    return { vertexCount, tetCount, restPositions, tets };
}

export async function loadWeightsAsset(
    url: string,
    signal?: AbortSignal,
): Promise<WeightsAsset> {
    const buffer = await fetchGzippedBinary(url, signal);
    const view = new DataView(buffer);
    const magic = String.fromCharCode(
        view.getUint8(0),
        view.getUint8(1),
        view.getUint8(2),
        view.getUint8(3),
    );
    if (magic !== "NEDW") {
        throw new Error(`Invalid weights asset header: ${magic}`);
    }
    const version = view.getUint32(4, true);
    if (version !== 1 && version !== 2) {
        throw new Error(`Unsupported weights asset version: ${version}`);
    }
    const paramCount = view.getUint32(8, true);
    const contactScale = view.getFloat32(12, true);
    const initialScale = view.getFloat32(16, true);
    const isF16 = version === 2;
    if (
        paramCount !== WEIGHT_OFFSETS.totalParams ||
        buffer.byteLength !== 20 + paramCount * (isF16 ? 2 : 4)
    ) {
        throw new Error(`Unexpected weights asset size: ${paramCount} params`);
    }
    const weights = isF16
        ? new Uint16Array(buffer, 20, paramCount)
        : new Float32Array(buffer, 20, paramCount);
    return { paramCount, contactScale, initialScale, weights, isF16 };
}
