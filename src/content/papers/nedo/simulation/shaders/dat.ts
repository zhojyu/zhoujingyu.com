// Complete-primitive Incremental DAT (Displacement-Aware Truncation) WGSL shaders
// Faithfully ported line-for-line from:
// - leco/_src/solver/dat_separators.py
// - leco/_src/solver/dat_kernels.py

import { GEOMETRY_WGSL, SIM_COMMON_WGSL } from "./geometry";

const DAT_SEPARATORS_WGSL = /* wgsl */ `
const SMALL_LENGTH_EPS: f32 = 1.0e-9;
const DAT_SEPARATION_EPS: f32 = 1.0e-6;
const FLOAT32_EPS: f32 = 1.1920929e-7;
const DAT_ULP_FACTOR: f32 = 4.0;

fn datSeparationEpsilon(coordScale: f32) -> f32 {
    return max(DAT_SEPARATION_EPS, DAT_ULP_FACTOR * FLOAT32_EPS * coordScale);
}

struct SepCert {
    valid: bool,
    n: vec3<f32>,
    softSupport: vec3<f32>,
    rigidSupport: vec3<f32>,
    gap: f32,
};

fn certifyPairSeparator(
    rawN: vec3<f32>,
    softV: mat3x3<f32>,
    softCount: u32,
    rigidV: mat3x3<f32>,
    rigidCount: u32,
) -> SepCert {
    let len = length(rawN);
    if (len <= SMALL_LENGTH_EPS) {
        return SepCert(false, vec3<f32>(0.0), softV[0], rigidV[0], 0.0);
    }
    let n = rawN / len;
    let origin = rigidV[0];
    var softSup = softV[0];
    var softProj = dot(n, softV[0] - origin);
    for (var i: u32 = 1u; i < softCount; i = i + 1u) {
        let v = softV[i];
        let proj = dot(n, v - origin);
        if (proj < softProj) {
            softProj = proj;
            softSup = v;
        }
    }
    var rigidSup = rigidV[0];
    var rigidProj = 0.0;
    for (var i: u32 = 1u; i < rigidCount; i = i + 1u) {
        let v = rigidV[i];
        let proj = dot(n, v - origin);
        if (proj > rigidProj) {
            rigidProj = proj;
            rigidSup = v;
        }
    }
    let gap = softProj - rigidProj;
    return SepCert(gap > 0.0, n, softSup, rigidSup, gap);
}

fn certifyUnorientedSeparator(
    axis: vec3<f32>,
    posV: mat3x3<f32>,
    posCount: u32,
    negV: mat3x3<f32>,
    negCount: u32,
) -> SepCert {
    let c1 = certifyPairSeparator(axis, posV, posCount, negV, negCount);
    if (c1.valid) {
        return c1;
    }
    return certifyPairSeparator(-axis, posV, posCount, negV, negCount);
}

fn normalizedFeatureCross(first: vec3<f32>, second: vec3<f32>) -> vec3<f32> {
    let l1 = dot(first, first);
    let l2 = dot(second, second);
    let eps2 = SMALL_LENGTH_EPS * SMALL_LENGTH_EPS;
    if (l1 <= eps2 || l2 <= eps2) {
        return vec3<f32>(0.0);
    }
    let cr = cross(first, second);
    let cr2 = dot(cr, cr);
    if (cr2 <= 1.0e-8 * l1 * l2) {
        return vec3<f32>(0.0);
    }
    return cr / sqrt(cr2);
}

fn closestPointOnSegmentStable(pt: vec3<f32>, segA: vec3<f32>, segB: vec3<f32>) -> vec3<f32> {
    let dir = segB - segA;
    let l2 = dot(dir, dir);
    if (l2 <= SMALL_LENGTH_EPS * SMALL_LENGTH_EPS) {
        return segA;
    }
    if (dot(pt - segA, pt - segA) <= dot(pt - segB, pt - segB)) {
        let t = clamp(dot(pt - segA, dir) / l2, 0.0, 1.0);
        return segA + t * dir;
    }
    let rdir = -dir;
    let t = clamp(dot(pt - segB, rdir) / l2, 0.0, 1.0);
    return segB + t * rdir;
}

fn findVTSeparator(
    vertex: vec3<f32>,
    ta: vec3<f32>,
    tb: vec3<f32>,
    tc: vec3<f32>,
    sepEps: f32,
) -> SepCert {
    let vPrim = mat3x3<f32>(vertex, vec3<f32>(0.0), vec3<f32>(0.0));
    let tri = mat3x3<f32>(ta, tb, tc);
    let cp = triangleClosestPoint(ta, tb, tc, vertex);
    let closestAxis = vertex - cp.closest;
    if (length(closestAxis) >= 2.0 * sepEps) {
        let cert = certifyPairSeparator(closestAxis, vPrim, 1u, tri, 3u);
        if (cert.valid && cert.gap >= 2.0 * sepEps) {
            return cert;
        }
    }
    let faceAxis = normalizedFeatureCross(tb - ta, tc - ta);
    var best = SepCert(false, vec3<f32>(0.0), vertex, ta, 0.0);
    for (var ci: u32 = 0u; ci < 5u; ci = ci + 1u) {
        var candAxis = closestAxis;
        if (ci == 1u) {
            candAxis = faceAxis;
        } else if (ci == 2u) {
            candAxis = cross(faceAxis, tb - ta);
        } else if (ci == 3u) {
            candAxis = cross(faceAxis, tc - ta);
        } else if (ci == 4u) {
            candAxis = cross(faceAxis, tc - tb);
        }
        let cert = certifyUnorientedSeparator(candAxis, vPrim, 1u, tri, 3u);
        if (cert.valid && (!best.valid || cert.gap > best.gap)) {
            best = cert;
        }
    }
    return best;
}

fn findEESeparator(
    e0a: vec3<f32>,
    e0b: vec3<f32>,
    e1a: vec3<f32>,
    e1b: vec3<f32>,
    sepEps: f32,
) -> SepCert {
    let e0V = mat3x3<f32>(e0a, e0b, vec3<f32>(0.0));
    let e1V = mat3x3<f32>(e1a, e1b, vec3<f32>(0.0));
    let edge0 = e0b - e0a;
    let edge1 = e1b - e1a;
    let ee = closestPointEdgeEdge(e0a, e0b, e1a, e1b, SMALL_LENGTH_EPS * SMALL_LENGTH_EPS);
    let genAxis = (e0a + ee.x * edge0) - (e1a + ee.y * edge1);

    var best = certifyUnorientedSeparator(genAxis, e0V, 2u, e1V, 2u);
    if (best.valid && best.gap >= 2.0 * sepEps) {
        return best;
    }

    let e0Len2 = dot(edge0, edge0);
    let e1Len2 = dot(edge1, edge1);
    let eps2 = SMALL_LENGTH_EPS * SMALL_LENGTH_EPS;
    let edgeCross = normalizedFeatureCross(edge1, edge0);

    for (var ci: u32 = 1u; ci < 8u; ci = ci + 1u) {
        var candAxis = edgeCross;
        if (ci == 2u) {
            candAxis = e0a - closestPointOnSegmentStable(e0a, e1a, e1b);
        } else if (ci == 3u) {
            candAxis = e0b - closestPointOnSegmentStable(e0b, e1a, e1b);
        } else if (ci == 4u) {
            candAxis = closestPointOnSegmentStable(e1a, e0a, e0b) - e1a;
        } else if (ci == 5u) {
            candAxis = closestPointOnSegmentStable(e1b, e0a, e0b) - e1b;
        } else if (ci == 6u) {
            candAxis = select(vec3<f32>(0.0), genAxis - (dot(genAxis, edge0) / e0Len2) * edge0, e0Len2 > eps2);
        } else if (ci == 7u) {
            candAxis = select(vec3<f32>(0.0), genAxis - (dot(genAxis, edge1) / e1Len2) * edge1, e1Len2 > eps2);
        }
        let cert = certifyUnorientedSeparator(candAxis, e0V, 2u, e1V, 2u);
        if (cert.valid && (!best.valid || cert.gap > best.gap)) {
            best = cert;
        }
    }
    return best;
}

fn placeDatDivisionPlane(
    n: vec3<f32>,
    negSupport: vec3<f32>,
    gap: f32,
    posApproach: f32,
    negApproach: f32,
    sepEps: f32,
) -> vec3<f32> {
    var lmbd = 0.5;
    if (gap >= 2.0 * sepEps) {
        let total = posApproach + negApproach;
        if (total > 0.0) {
            lmbd = negApproach / total;
        }
        let minFrac = max(0.05, sepEps / gap);
        lmbd = clamp(lmbd, minFrac, 1.0 - minFrac);
    }
    return negSupport + (lmbd * gap) * n;
}

fn planarTruncationT(
    v: vec3<f32>,
    dv: vec3<f32>,
    n: vec3<f32>,
    d: vec3<f32>,
    gammaR: f32,
    minSignedDist: f32,
) -> f32 {
    let s0 = dot(n, v - d) - minSignedDist;
    let nd = dot(n, dv);
    let s1 = s0 + nd;
    if (s0 < 0.0) {
        return select(0.0, 1.0, s1 >= s0);
    }
    if (s1 >= 0.0) {
        return 1.0;
    }
    let t = s0 / (s0 - s1);
    return clamp(t * gammaR, 0.0, 1.0);
}
`;

export const DAT_INIT_APPLY_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> snapshotRef: array<f32>;
@group(0) @binding(3) var<storage, read> originPos: array<f32>;
@group(0) @binding(4) var<storage, read> proposedPos: array<f32>;
@group(0) @binding(5) var<storage, read_write> displacement: array<f32>;
@group(0) @binding(6) var<storage, read_write> fractions: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> candidate: array<f32>;
@group(0) @binding(8) var<storage, read> grad: array<f32>;
@group(0) @binding(9) var<storage, read_write> lastGrad: array<f32>;
@group(0) @binding(10) var<storage, read_write> lastUpdate: array<f32>;

@compute @workgroup_size(64)
fn dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.refreshFlag, 0u);
    }
    if (i >= u.vertexCount) {
        return;
    }
    let o = i * 3u;
    displacement[o] = proposedPos[o] - originPos[o];
    displacement[o + 1u] = proposedPos[o + 1u] - originPos[o + 1u];
    displacement[o + 2u] = proposedPos[o + 2u] - originPos[o + 2u];
    atomicStore(&fractions[i], bitcast<u32>(1.0f));
}

// Specialized dat_init for advance_to_predictor: target = inertial - (0, g*dt^2, 0), origin = candidate
@compute @workgroup_size(64)
fn dat_init_predictor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.refreshFlag, 0u);
    }
    if (i >= u.vertexCount) {
        return;
    }
    let o = i * 3u;
    let gravDisp = u.gravity * u.dt * u.dt;
    displacement[o] = proposedPos[o] - originPos[o];
    displacement[o + 1u] = (proposedPos[o + 1u] - gravDisp) - originPos[o + 1u];
    displacement[o + 2u] = proposedPos[o + 2u] - originPos[o + 2u];
    atomicStore(&fractions[i], bitcast<u32>(1.0f));
}

// Incremental DAT sphere-budget projection matching leco/_src/solver/dat_kernels.py _apply_incremental
fn projectVertex(i: u32, pt: vec3<f32>) -> vec3<f32> {
    let o = i * 3u;
    let t = bitcast<f32>(atomicLoad(&fractions[i]));
    let disp = vec3<f32>(displacement[o], displacement[o + 1u], displacement[o + 2u]);
    let refP = vec3<f32>(snapshotRef[o], snapshotRef[o + 1u], snapshotRef[o + 2u]);

    let planar = pt + disp * t;
    let dir = planar - pt;
    let offset = pt - refP;
    let r = u.datRadius;
    let a = dot(dir, dir);
    let b = 2.0 * dot(offset, dir);
    let c = dot(offset, offset) - r * r;
    var budget = 1.0;
    if (length(offset + dir) > r && a > 0.0) {
        let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
        var root = 0.0;
        if (b >= 0.0) {
            root = -2.0 * c / max(b + disc, 1.0e-30);
        } else {
            root = (-b + disc) / max(2.0 * a, 1.0e-30);
        }
        budget = clamp(root, 0.0, 1.0);
    }
    let actualStep = dir * budget;
    let newPos = pt + actualStep;
    candidate[o] = newPos.x;
    candidate[o + 1u] = newPos.y;
    candidate[o + 2u] = newPos.z;

    if (budget < 1.0 || length(newPos - refP) >= r * (1.0 - 1.0e-6)) {
        atomicMax(&scalars.refreshFlag, 1u);
    }
    return actualStep;
}

@compute @workgroup_size(64)
fn dat_apply_incremental(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.vertexCount) { return; }
    let o = gid.x * 3u;
    projectVertex(gid.x, vec3<f32>(originPos[o], originPos[o + 1u], originPos[o + 2u]));
}

// Pair-wise truncation is complete before these dispatches. Each lane can
// now read and replace its own vertex without an intermediate candidate.
fn projectCandidate(i: u32) -> vec3<f32> {
    let o = i * 3u;
    return projectVertex(i, vec3<f32>(candidate[o], candidate[o + 1u], candidate[o + 2u]));
}

@compute @workgroup_size(64)
fn dat_apply_predictor(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < u.vertexCount) { projectCandidate(gid.x); }
}

@compute @workgroup_size(64)
fn dat_commit_iteration(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) { return; }
    let step = projectCandidate(i);
    let o = i * 3u;
    for (var axis = 0u; axis < 3u; axis++) {
        lastGrad[o + axis] = grad[o + axis];
        lastUpdate[o + axis] = step[axis];
    }
    if (i == 0u) {
        scalars.logScaleX = scalars.newLogScaleX;
        scalars.logScaleY = scalars.newLogScaleY;
        scalars.logScaleZ = scalars.newLogScaleZ;
    }
}
`;

export const DAT_PLANAR_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${GEOMETRY_WGSL}
${DAT_SEPARATORS_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> originPos: array<f32>;
@group(0) @binding(3) var<storage, read> displacement: array<f32>;
@group(0) @binding(4) var<storage, read> prims: array<u32>; // facesGlobal [F*3] or edgesGlobal [E*2]
@group(0) @binding(5) var<storage, read> pairFirst: array<u32>;
@group(0) @binding(6) var<storage, read> pairSecond: array<u32>;
@group(0) @binding(7) var<storage, read_write> fractions: array<atomic<u32>>;

fn readOrig(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(originPos[o], originPos[o + 1u], originPos[o + 2u]);
}

fn readDisp(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(displacement[o], displacement[o + 1u], displacement[o + 2u]);
}

fn atomicMinFrac(vIdx: u32, t: f32) {
    if (t < 1.0) {
        atomicMin(&fractions[vIdx], bitcast<u32>(max(t, 0.0)));
    }
}

@compute @workgroup_size(128)
fn dat_truncate_vt(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.vtCount), u.maxVtPairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    while (pair < count) {
        let v = pairFirst[pair];
        let face = pairSecond[pair];
        let fo = face * 3u;
        let a = prims[fo];
        let b = prims[fo + 1u];
        let c = prims[fo + 2u];

        let pv = readOrig(v);
        let pa = readOrig(a);
        let pb = readOrig(b);
        let pc = readOrig(c);

        let dv = readDisp(v);
        let da = readDisp(a);
        let db = readDisp(b);
        let dc = readDisp(c);

        var coordScale = 1.0;
        coordScale = max(coordScale, maxComp(abs(pv)));
        coordScale = max(coordScale, maxComp(abs(pa)));
        coordScale = max(coordScale, maxComp(abs(pb)));
        coordScale = max(coordScale, maxComp(abs(pc)));
        let sepEps = datSeparationEpsilon(coordScale);

        // Conservative swept-AABB early-out: if strictly separated along any axis by >= 2*sepEps
        // across all t in [0, 1], an axis-aligned plane certifies t = 1 for every vertex.
        let pv1 = pv + dv;
        let pa1 = pa + da;
        let pb1 = pb + db;
        let pc1 = pc + dc;
        let vLo = min(pv, pv1);
        let vHi = max(pv, pv1);
        let tLo = min(min(min(pa, pa1), min(pb, pb1)), min(pc, pc1));
        let tHi = max(max(max(pa, pa1), max(pb, pb1)), max(pc, pc1));
        let pad = vec3<f32>(2.0 * sepEps);
        if (any(vHi + pad < tLo) || any(tHi + pad < vLo)) {
            pair = pair + stride;
            continue;
        }

        let cert = findVTSeparator(pv, pa, pb, pc, sepEps);
        if (cert.valid) {
            let n = cert.n;
            let dvN = max(-dot(n, dv), 0.0);
            let dtN = max(max(dot(n, da), dot(n, db)), max(dot(n, dc), 0.0));
            let plane = placeDatDivisionPlane(n, cert.rigidSupport, cert.gap, dvN, dtN, sepEps);
            atomicMinFrac(v, planarTruncationT(pv, dv, n, plane, u.datGamma, sepEps));
            atomicMinFrac(a, planarTruncationT(pa, da, -n, plane, u.datGamma, sepEps));
            atomicMinFrac(b, planarTruncationT(pb, db, -n, plane, u.datGamma, sepEps));
            atomicMinFrac(c, planarTruncationT(pc, dc, -n, plane, u.datGamma, sepEps));
        }
        pair = pair + stride;
    }
}

@compute @workgroup_size(128)
fn dat_truncate_ee(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.eeCount), u.maxEePairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    while (pair < count) {
        let e0 = pairFirst[pair];
        let e1 = pairSecond[pair];
        let a = prims[e0 * 2u];
        let b = prims[e0 * 2u + 1u];
        let c = prims[e1 * 2u];
        let d = prims[e1 * 2u + 1u];

        let pa = readOrig(a);
        let pb = readOrig(b);
        let pc = readOrig(c);
        let pd = readOrig(d);

        let da = readDisp(a);
        let db = readDisp(b);
        let dc = readDisp(c);
        let dd = readDisp(d);

        var coordScale = 1.0;
        coordScale = max(coordScale, maxComp(abs(pa)));
        coordScale = max(coordScale, maxComp(abs(pb)));
        coordScale = max(coordScale, maxComp(abs(pc)));
        coordScale = max(coordScale, maxComp(abs(pd)));
        let sepEps = datSeparationEpsilon(coordScale);

        // Conservative swept-AABB early-out
        let pa1 = pa + da;
        let pb1 = pb + db;
        let pc1 = pc + dc;
        let pd1 = pd + dd;
        let e0Lo = min(min(pa, pa1), min(pb, pb1));
        let e0Hi = max(max(pa, pa1), max(pb, pb1));
        let e1Lo = min(min(pc, pc1), min(pd, pd1));
        let e1Hi = max(max(pc, pc1), max(pd, pd1));
        let pad = vec3<f32>(2.0 * sepEps);
        if (any(e0Hi + pad < e1Lo) || any(e1Hi + pad < e0Lo)) {
            pair = pair + stride;
            continue;
        }

        let cert = findEESeparator(pa, pb, pc, pd, sepEps);
        if (cert.valid) {
            let n = cert.n;
            let de0 = max(max(-dot(n, da), -dot(n, db)), 0.0);
            let de1 = max(max(dot(n, dc), dot(n, dd)), 0.0);
            let plane = placeDatDivisionPlane(n, cert.rigidSupport, cert.gap, de0, de1, sepEps);
            atomicMinFrac(a, planarTruncationT(pa, da, n, plane, u.datGamma, sepEps));
            atomicMinFrac(b, planarTruncationT(pb, db, n, plane, u.datGamma, sepEps));
            atomicMinFrac(c, planarTruncationT(pc, dc, -n, plane, u.datGamma, sepEps));
            atomicMinFrac(d, planarTruncationT(pd, dd, -n, plane, u.datGamma, sepEps));
        }
        pair = pair + stride;
    }
}
`;
