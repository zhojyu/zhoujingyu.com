// Fused WebGPU compute shaders for the 9D NeDO LearnedOptimizer (113,574 parameters):
// - free_rms (overflow-safe global gradient RMS matching leco/_src/nn/features.py)
// - nn_encode_norm1 (fused 9D features + input_encoder(9->96->SiLU->96) + norm1)
// - nn_csr_mean (32-wide coalesced tet-graph neighbor mean aggregation)
// - nn_block_and_heads (mega-fused projection + norm2 + MLP(96->384->GELU->96) + output_norm
//                       + pool reduction + direction_head(96->96->SiLU->3->tanh), zero 117MB temp buffer!)
// - nn_scale_head (global pooled scale controller + log_scale accumulation)
// - nn_propose_dat_init

import { WEIGHT_OFFSETS } from "../assets";
import { SIM_COMMON_WGSL } from "./geometry";

// Match the inference dtype at layer boundaries. Dot products, means and
// variances accumulate in FP32; the physics buffers always use FP32.
export function networkShader(source: string, useF16: boolean): string {
    const precision = useF16
        ? "enable f16;\nalias NetFloat = f16;"
        : "alias NetFloat = f32;";
    return `${precision}\n${source}`;
}

const WEIGHT_CONSTS_WGSL = /* wgsl */ `
const W_ENC0_W: u32 = ${WEIGHT_OFFSETS.inputEnc0W}u;
const W_ENC0_B: u32 = ${WEIGHT_OFFSETS.inputEnc0B}u;
const W_ENC2_W: u32 = ${WEIGHT_OFFSETS.inputEnc2W}u;
const W_ENC2_B: u32 = ${WEIGHT_OFFSETS.inputEnc2B}u;
const W_NORM1_W: u32 = ${WEIGHT_OFFSETS.norm1W}u;
const W_NORM1_B: u32 = ${WEIGHT_OFFSETS.norm1B}u;
const W_PROJ_W: u32 = ${WEIGHT_OFFSETS.projW}u;
const W_PROJ_B: u32 = ${WEIGHT_OFFSETS.projB}u;
const W_NORM2_W: u32 = ${WEIGHT_OFFSETS.norm2W}u;
const W_NORM2_B: u32 = ${WEIGHT_OFFSETS.norm2B}u;
const W_MLP0_W: u32 = ${WEIGHT_OFFSETS.mlp0W}u;
const W_MLP0_B: u32 = ${WEIGHT_OFFSETS.mlp0B}u;
const W_MLP2_W: u32 = ${WEIGHT_OFFSETS.mlp2W}u;
const W_MLP2_B: u32 = ${WEIGHT_OFFSETS.mlp2B}u;
const W_OUTN_W: u32 = ${WEIGHT_OFFSETS.outNormW}u;
const W_OUTN_B: u32 = ${WEIGHT_OFFSETS.outNormB}u;
const W_DIR0_W: u32 = ${WEIGHT_OFFSETS.dir0W}u;
const W_DIR0_B: u32 = ${WEIGHT_OFFSETS.dir0B}u;
const W_DIR2_W: u32 = ${WEIGHT_OFFSETS.dir2W}u;
const W_DIR2_B: u32 = ${WEIGHT_OFFSETS.dir2B}u;
const W_SCL0_W: u32 = ${WEIGHT_OFFSETS.scale0W}u;
const W_SCL0_B: u32 = ${WEIGHT_OFFSETS.scale0B}u;
const W_SCL2_W: u32 = ${WEIGHT_OFFSETS.scale2W}u;
const W_SCL2_B: u32 = ${WEIGHT_OFFSETS.scale2B}u;

const FLT_TINY: f32 = 1.17549435e-38;
const INV_SQRT2: f32 = 0.7071067811865475;

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

`;

export const FREE_RMS_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}

const FLT_TINY: f32 = 1.17549435e-38;

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(3) var<storage, read> partial: array<vec2<f32>>;
var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn rms_finalize(@builtin(local_invocation_index) lane: u32) {
    let groups = (u.vertexCount + 63u) / 64u;
    var localPeak = 0.0;
    for (var g = lane; g < groups; g += 64u) { localPeak = max(localPeak, partial[g].x); }
    scratch[lane] = localPeak;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { scratch[lane] = max(scratch[lane], scratch[lane + k]); }
        workgroupBarrier();
    }
    let peak = workgroupUniformLoad(&scratch[0]);
    var sum = 0.0;
    for (var g = lane; g < groups; g += 64u) {
        let p = partial[g];
        let ratio = p.x / max(peak, FLT_TINY);
        sum += p.y * ratio * ratio;
    }
    scratch[lane] = sum;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { scratch[lane] += scratch[lane + k]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let meanSq = scratch[0] / (3.0 * f32(u.vertexCount));
        scalars.gradRms = max(peak * sqrt(max(meanSq, FLT_TINY)), FLT_TINY);
        scalars.gradNormSq = peak * peak * meanSq;
    }
}
`;

// Large matrices are packed in blocks of 32 output channels. The two
// components follow the original scalar FMA order independently.
const PACKED_WEIGHTS_WGSL = /* wgsl */ `
fn weight(i: u32) -> f32 {
    return f32(weights[i / 2u][i % 2u]);
}

fn densePair(matrix: u32, inputs: u32, block: u32, k: u32, lane: u32) -> vec2<f32> {
    return vec2<f32>(weights[matrix / 2u + (block * inputs + k) * 16u + lane]);
}
`;

const NETWORK_TILE_WGSL = /* wgsl */ `
// A register vector holds the same channel from four consecutive vertices.
// Sixteen lanes share their activations and reuse every weight across all four.
const VERTICES_PER_TILE = 16u;
var<workgroup> activations: array<vec4<NetFloat>, 384>; // 4 rows x 96 channels
var<workgroup> partial: array<vec4<f32>, 64>; // 4 rows x 16 lanes

fn projectPair(row: u32, lane: u32, matrix: u32, bias: u32, block: u32) -> array<vec4<NetFloat>, 2> {
    let channel = block * 32u + lane;
    var lo = vec4<f32>(weight(bias + channel));
    var hi = vec4<f32>(weight(bias + channel + 16u));
    for (var k = 0u; k < 96u; k++) {
        let x = vec4<f32>(activations[row * 96u + k]);
        let w = densePair(matrix, 96u, block, k, lane);
        lo = fma(x, vec4<f32>(w.x), lo);
        hi = fma(x, vec4<f32>(w.y), hi);
    }
    return array<vec4<NetFloat>, 2>(vec4<NetFloat>(lo), vec4<NetFloat>(hi));
}

// Keep the same 16-lane summation tree for all four vertices.
fn channelMean(sum: vec4<f32>, row: u32, lane: u32) -> vec4<f32> {
    let base = row * 16u;
    partial[base + lane] = sum;
    workgroupBarrier();
    for (var stride = 8u; stride >= 2u; stride /= 2u) {
        if (lane < stride) {
            partial[base + lane] += partial[base + lane + stride];
        }
        workgroupBarrier();
    }
    let mean = (partial[base] + partial[base + 1u]) / 96.0;
    workgroupBarrier();
    return mean;
}

fn normalize(hidden: array<vec4<NetFloat>, 6>, row: u32, lane: u32, scale: u32, bias: u32, valid: vec4<bool>) {
    var h: array<vec4<f32>, 6>;
    for (var r = 0u; r < 6u; r++) {
        h[r] = vec4<f32>(hidden[r]);
    }
    let mean = channelMean(h[0] + h[1] + h[2] + h[3] + h[4] + h[5], row, lane);
    var variance = vec4<f32>(0.0);
    for (var r = 0u; r < 6u; r++) {
        let d = h[r] - mean;
        variance = fma(d, d, variance);
    }
    let invStd = inverseSqrt(channelMean(variance, row, lane) + 1.0e-5);
    for (var r = 0u; r < 6u; r++) {
        let channel = r * 16u + lane;
        let result = (h[r] - mean) * invStd * weight(scale + channel) + weight(bias + channel);
        activations[row * 96u + channel] = vec4<NetFloat>(select(vec4<f32>(0.0), result, valid));
    }
    workgroupBarrier();
}

`;

export const NN_ENCODE_NORM1_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${WEIGHT_CONSTS_WGSL}

// 7 storage buffers (<= 8 WebGPU limit)
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> weights: array<vec2<NetFloat>>;
${PACKED_WEIGHTS_WGSL}
@group(0) @binding(3) var<storage, read> grad: array<f32>;
@group(0) @binding(4) var<storage, read> lastGrad: array<f32>;
@group(0) @binding(5) var<storage, read> lastUpdate: array<f32>;
@group(0) @binding(6) var<storage, read_write> hiddenOut: array<NetFloat>; // [N * 96]
@group(0) @binding(7) var<storage, read_write> norm1Out: array<NetFloat>;  // [N * 96]

${NETWORK_TILE_WGSL}
var<workgroup> features: array<vec4<NetFloat>, 36>; // 4 rows x 9 features

@compute @workgroup_size(16, 4)
fn nn_encode_norm1(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let row = lid.y;
    let vertex = group.x * VERTICES_PER_TILE + row * 4u;
    let valid = vertex + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(u.vertexCount);
    if (lane < 9u) {
        let axis = lane % 3u;
        let scales = vec3<f32>(scalars.logScaleX, scalars.logScaleY, scalars.logScaleZ);
        let divisor = select(max(exp(scales[axis]), FLT_TINY), scalars.gradRms, lane < 6u);
        var feature = vec4<f32>(0.0);
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                let i = (vertex + v) * 3u + axis;
                if (lane < 3u) { feature[v] = grad[i]; }
                else if (lane < 6u) { feature[v] = lastGrad[i]; }
                else { feature[v] = lastUpdate[i]; }
            }
        }
        // Beyond ±10 tanh rounds to ±1 in FP32. Bound the argument before
        // the device implementation evaluates it during sharp contact impulses.
        let normalized = clamp((feature / divisor) * 0.1,vec4<f32>(-10.0),vec4<f32>(10.0));
        features[row * 9u + lane] = vec4<NetFloat>(10.0 * tanh(normalized));
    }
    workgroupBarrier();

    for (var r = 0u; r < 6u; r++) {
        let oc = r * 16u + lane;
        var sum = vec4<f32>(weight(W_ENC0_B + oc));
        for (var k = 0u; k < 9u; k++) {
            sum = fma(vec4<f32>(features[row * 9u + k]), vec4<f32>(weight(W_ENC0_W + oc * 9u + k)), sum);
        }
        let x = vec4<f32>(vec4<NetFloat>(sum));
        activations[row * 96u + oc] = vec4<NetFloat>(x / (1.0 + exp(-x)));
    }
    workgroupBarrier();

    var h: array<vec4<NetFloat>, 6>;
    var hf: array<vec4<f32>, 6>;
    for (var block = 0u; block < 3u; block++) {
        let p = projectPair(row, lane, W_ENC2_W, W_ENC2_B, block);
        h[2u * block] = p[0];
        h[2u * block + 1u] = p[1];
        hf[2u * block] = vec4<f32>(p[0]);
        hf[2u * block + 1u] = vec4<f32>(p[1]);
    }
    let mean = channelMean(hf[0] + hf[1] + hf[2] + hf[3] + hf[4] + hf[5], row, lane);
    var variance = vec4<f32>(0.0);
    for (var r = 0u; r < 6u; r++) {
        let d = hf[r] - mean;
        variance = fma(d, d, variance);
    }
    let invStd = inverseSqrt(channelMean(variance, row, lane) + 1.0e-5);
    for (var r = 0u; r < 6u; r++) {
        let channel = r * 16u + lane;
        let normalized = vec4<NetFloat>((hf[r] - mean) * invStd * weight(W_NORM1_W + channel) + weight(W_NORM1_B + channel));
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                let i = (vertex + v) * 96u + channel;
                hiddenOut[i] = h[r][v];
                norm1Out[i] = normalized[v];
            }
        }
    }
}
`;

export const NN_CSR_MEAN_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> norm1In: array<NetFloat>;   // [N * 96]
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>; // [N + 1]
@group(0) @binding(3) var<storage, read> graphSrc: array<u32>;    // [E_dir]
@group(0) @binding(4) var<storage, read_write> meanOut: array<NetFloat>; // [N * 96]

// Compensate reciprocal rounding before storing the mean at network precision,
// as in leco/_src/nn/kernels.py.
fn neighborMean(total: f32, degree: f32, reciprocal: f32) -> NetFloat {
    let quotient = total * reciprocal;
    return NetFloat(fma(fma(-quotient, degree, total), reciprocal, quotient));
}

// 32 lanes across channels (3 channels/lane = 96), 4 vertices per workgroup -> 100% coalesced 128B loads!
@compute @workgroup_size(32, 4)
fn nn_csr_mean(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let v = wgid.x * 4u + lid.y;
    if (v >= u.vertexCount) {
        return;
    }
    let tx = lid.x; // 0..31
    let begin = graphRowPtr[v];
    let end = graphRowPtr[v + 1u];

    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    for (var e = begin; e < end; e = e + 1u) {
        let base = graphSrc[e] * 96u + tx;
        s0 += f32(norm1In[base]);
        s1 += f32(norm1In[base + 32u]);
        s2 += f32(norm1In[base + 64u]);
    }
    let deg = f32(max(end - begin, 1u));
    let invDeg = 1.0 / deg;
    let outBase = v * 96u + tx;
    meanOut[outBase] = neighborMean(s0, deg, invDeg);
    meanOut[outBase + 32u] = neighborMean(s1, deg, invDeg);
    meanOut[outBase + 64u] = neighborMean(s2, deg, invDeg);
}
`;

export const NN_BLOCK_HEADS_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${WEIGHT_CONSTS_WGSL}

// 6 storage buffers (<= 8 WebGPU limit)
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> weights: array<vec2<NetFloat>>;
${PACKED_WEIGHTS_WGSL}
@group(0) @binding(2) var<storage, read> hiddenIn: array<NetFloat>;  // [N * 96]
@group(0) @binding(3) var<storage, read> meanIn: array<NetFloat>;    // [N * 96]
@group(0) @binding(4) var<storage, read_write> dirOut: array<f32>;      // [N * 3]
@group(0) @binding(5) var<storage, read_write> poolPartial: array<f32>; // [numPoolGroups * 96]

${NETWORK_TILE_WGSL}
var<workgroup> hiddenTile: array<vec4<NetFloat>, 384>; // 4 rows x 96 channels

fn gelu4(input: vec4<NetFloat>) -> vec4<NetFloat> {
    let x = vec4<f32>(input);
    let z = x * INV_SQRT2;
    let a = abs(z);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let erf = select(1.0 - poly * exp(-a * a), vec4<f32>(1.0), a >= vec4<f32>(6.0));
    return vec4<NetFloat>(0.5 * x * (1.0 + select(-erf, erf, z >= vec4<f32>(0.0))));
}

@compute @workgroup_size(16, 4)
fn nn_block_and_heads(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let row = lid.y;
    let vertex = group.x * VERTICES_PER_TILE + row * 4u;
    let valid = vertex + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(u.vertexCount);
    var h: array<vec4<NetFloat>, 6>;
    for (var r = 0u; r < 6u; r++) {
        let channel = r * 16u + lane;
        var input = vec4<NetFloat>(0.0);
        var residual = vec4<NetFloat>(0.0);
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                let i = (vertex + v) * 96u + channel;
                input[v] = meanIn[i];
                residual[v] = hiddenIn[i];
            }
        }
        activations[row * 96u + channel] = input;
        h[r] = residual;
    }
    workgroupBarrier();

    for (var block = 0u; block < 3u; block++) {
        let p = projectPair(row, lane, W_PROJ_W, W_PROJ_B, block);
        h[block * 2u] += p[0];
        h[block * 2u + 1u] += p[1];
    }
    normalize(h, row, lane, W_NORM2_W, W_NORM2_B, valid);

    // Stream the 384-wide MLP through 96 hidden channels at a time.
    var mlp: array<vec4<f32>, 6>;
    for (var r = 0u; r < 6u; r++) {
        mlp[r] = vec4<f32>(weight(W_MLP2_B + r * 16u + lane));
    }
    for (var tile = 0u; tile < 4u; tile++) {
        for (var part = 0u; part < 3u; part++) {
            let block = tile * 3u + part;
            let p = projectPair(row, lane, W_MLP0_W, W_MLP0_B, block);
            hiddenTile[row * 96u + part * 32u + lane] = gelu4(p[0]);
            hiddenTile[row * 96u + part * 32u + lane + 16u] = gelu4(p[1]);
        }
        workgroupBarrier();
        for (var b = 0u; b < 3u; b++) {
            var lo = mlp[b * 2u];
            var hi = mlp[b * 2u + 1u];
            for (var k = 0u; k < 96u; k++) {
                let x = vec4<f32>(hiddenTile[row * 96u + k]);
                let w = densePair(W_MLP2_W, 384u, b, tile * 96u + k, lane);
                lo = fma(x, vec4<f32>(w.x), lo);
                hi = fma(x, vec4<f32>(w.y), hi);
            }
            mlp[b * 2u] = lo;
            mlp[b * 2u + 1u] = hi;
        }
        workgroupBarrier();
    }
    for (var r = 0u; r < 6u; r++) {
        h[r] += vec4<NetFloat>(mlp[r]);
    }
    normalize(h, row, lane, W_OUTN_W, W_OUTN_B, valid);

    if (row == 0u) {
        for (var r = 0u; r < 6u; r++) {
            let channel = r * 16u + lane;
            var sum = 0.0;
            for (var i = 0u; i < 4u; i++) {
                let x = vec4<f32>(activations[i * 96u + channel]);
                sum = sum + x.x + x.y + x.z + x.w;
            }
            poolPartial[group.x * 96u + channel] = sum;
        }
    }

    for (var block = 0u; block < 3u; block++) {
        let p = projectPair(row, lane, W_DIR0_W, W_DIR0_B, block);
        for (var i = 0u; i < 2u; i++) {
            let x = vec4<f32>(p[i]);
            h[block * 2u + i] = vec4<NetFloat>(x / (1.0 + exp(-x)));
        }
    }
    workgroupBarrier();
    for (var r = 0u; r < 6u; r++) {
        activations[row * 96u + r * 16u + lane] = h[r];
    }
    workgroupBarrier();
    if (lane < 3u) {
        var s = vec4<f32>(weight(W_DIR2_B + lane));
        for (var k = 0u; k < 96u; k++) {
            s = fma(vec4<f32>(activations[row * 96u + k]), vec4<f32>(weight(W_DIR2_W + lane * 96u + k)), s);
        }
        let logits = vec4<f32>(vec4<NetFloat>(s));
        let dir = vec4<NetFloat>(tanh(logits));
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                dirOut[(vertex + v) * 3u + lane] = f32(dir[v]);
            }
        }
    }
}
`;

export const NN_SCALE_AND_APPLY_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${WEIGHT_CONSTS_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> weights: array<NetFloat>;
@group(0) @binding(3) var<storage, read> poolPartial: array<f32>;

var<workgroup> shPool: array<f32, 96>;
var<workgroup> shH1: array<f32, 96>;

@compute @workgroup_size(96)
fn nn_scale_head(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x; // 0..95
    var sum = 0.0;
    for (var g: u32 = 0u; g < u.numPoolGroups; g = g + 1u) {
        sum += poolPartial[g * 96u + c];
    }
    shPool[c] = f32(NetFloat(sum / f32(u.vertexCount)));
    workgroupBarrier();

    var h = f32(weights[W_SCL0_B + c]);
    let wBase = W_SCL0_W + c * 96u;
    for (var k: u32 = 0u; k < 96u; k = k + 1u) {
        h = fma(shPool[k], f32(weights[wBase + k]), h);
    }
    shH1[c] = f32(NetFloat(silu(f32(NetFloat(h)))));
    workgroupBarrier();

    if (c < 3u) {
        var raw = f32(weights[W_SCL2_B + c]);
        let w2 = W_SCL2_W + c * 96u;
        for (var k: u32 = 0u; k < 96u; k = k + 1u) {
            raw = fma(shH1[k], f32(weights[w2 + k]), raw);
        }
        let halfLogit = NetFloat(raw) * NetFloat(0.5);
        let ctrl = f32(NetFloat(2.0) * NetFloat(tanh(f32(halfLogit))) - NetFloat(1.0));
        if (c == 0u) {
            scalars.newLogScaleX = scalars.logScaleX + ctrl;
        } else if (c == 1u) {
            scalars.newLogScaleY = scalars.logScaleY + ctrl;
        } else {
            scalars.newLogScaleZ = scalars.logScaleZ + ctrl;
        }
    }
}
`;

export const NN_STEP_UTIL_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}

// Combines update proposal + DAT initialization (zeroes refreshFlag, sets fractions=1, displacement = exp(newLogScale)*dir)
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> dirIn: array<f32>;
@group(0) @binding(3) var<storage, read_write> displacement: array<f32>;
@group(0) @binding(4) var<storage, read_write> fractions: array<atomic<u32>>;

@compute @workgroup_size(64)
fn nn_propose_dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.refreshFlag, 0u);
    }
    if (i >= u.vertexCount) {
        return;
    }
    let sx = exp(scalars.newLogScaleX);
    let sy = exp(scalars.newLogScaleY);
    let sz = exp(scalars.newLogScaleZ);
    let o = i * 3u;
    displacement[o] = sx * dirIn[o];
    displacement[o + 1u] = sy * dirIn[o + 1u];
    displacement[o + 2u] = sz * dirIn[o + 2u];
    atomicStore(&fractions[i], bitcast<u32>(1.0f));
}
`;
