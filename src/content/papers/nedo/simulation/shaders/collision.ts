// Refit a two-level bounding-box hierarchy on each collision snapshot.
// Candidate tests below retain the solver's directed VT/EE contact semantics.
import { GEOMETRY_WGSL, SIM_COMMON_WGSL } from "./geometry";

// Split each query across disjoint cluster ranges to keep the GPU occupied.
const QUERY_LANES = 8;
export const PRIMITIVES_PER_CLUSTER = 64;
export const CLUSTER_BYTES = (1 + 8 + PRIMITIVES_PER_CLUSTER) * 32;

const CLUSTERS_WGSL = /* wgsl */ `
struct Bounds { lo: vec3<f32>, hi: vec3<f32> };
// Keep the three levels dense: every query scans roots, only nearby roots need leaves.
fn clusterCount(faces: u32, edges: u32) -> u32 {
    return (faces + 63u) / 64u + (edges + 63u) / 64u;
}
fn leafBase(cluster: u32, total: u32) -> u32 { return total + 8u * cluster; }
fn primitiveBase(cluster: u32, total: u32) -> u32 { return 9u * total + 64u * cluster; }
`;

export const COLLISION_CONTROL_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(3) var<storage, read_write> predRefitIndirect: array<u32>;

fn setIndirect(slot: u32, x: u32) {
    let o = slot * 4u;
    indirect[o] = x;
    indirect[o + 1u] = 1u;
    indirect[o + 2u] = 1u;
    indirect[o + 3u] = 0u;
}

fn writePairDispatch() {
    let vt = min(atomicLoad(&scalars.vtCount), u.maxVtPairs);
    let ee = min(atomicLoad(&scalars.eeCount), u.maxEePairs);
    let vtWg = min((vt + 127u) / 128u, 32768u);
    let eeWg = min((ee + 127u) / 128u, 32768u);
    setIndirect(0u, vtWg);
    setIndirect(1u, eeWg);
    let isActive = scalars.predictorActive != 0u;
    setIndirect(2u, select(0u, (u.vertexCount + 63u) / 64u, isActive));
    setIndirect(3u, select(0u, vtWg, isActive));
    setIndirect(4u, select(0u, eeWg, isActive));
    predRefitIndirect[0] = select(0u, u.wgRefit, isActive);
    predRefitIndirect[1] = 1u;
    predRefitIndirect[2] = 1u;
    predRefitIndirect[3] = 0u;
}

@compute @workgroup_size(1)
fn update_pair_dispatch() {
    writePairDispatch();
}

@compute @workgroup_size(1)
fn end_predictor_cycle() {
    if (atomicLoad(&scalars.refreshFlag) == 0u) {
        scalars.predictorActive = 0u;
    }
    writePairDispatch();
}
`;

export const REFIT_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${CLUSTERS_WGSL}
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> snapshot: array<f32>;
@group(0) @binding(4) var<storage, read> faces: array<u32>;
@group(0) @binding(5) var<storage, read> edges: array<u32>;
@group(0) @binding(6) var<storage, read> order: array<u32>;
@group(0) @binding(7) var<storage, read_write> bounds: array<Bounds>;
@group(0) @binding(8) var<storage, read_write> dispatch: array<vec4<u32>>;

var<workgroup> refresh: u32;
var<workgroup> lows: array<vec3<f32>, 64>;
var<workgroup> highs: array<vec3<f32>, 64>;

fn readVertex(vertex: u32) -> vec3<f32> {
    let i = vertex * 3u;
    return vec3<f32>(positions[i], positions[i + 1u], positions[i + 2u]);
}

@compute @workgroup_size(64)
fn refit_snapshot(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        refresh = atomicLoad(&scalars.refreshFlag);
        if (gid.x == 0u) {
            // A cached snapshot needs no query threads. Keep stale pair counts available for DAT.
            let vt = (u.surfVertexCount * ${QUERY_LANES}u + 63u) / 64u;
            let ee = (u.surfEdgeCount * ${QUERY_LANES}u + 63u) / 64u;
            dispatch[5] = vec4<u32>(select(0u, vt, refresh != 0u), 1u, 1u, 0u);
            dispatch[6] = vec4<u32>(select(0u, ee, refresh != 0u), 1u, 1u, 0u);
        }
    }
    if (workgroupUniformLoad(&refresh) == 0u) { return; }

    let vertex = gid.x * 64u + lane;
    if (vertex == 0u) {
        atomicAdd(&scalars.detectCount, 1u);
        atomicStore(&scalars.vtCount, 0u);
        atomicStore(&scalars.eeCount, 0u);
    }
    if (vertex < u.vertexCount) {
        let i = vertex * 3u;
        snapshot[i] = positions[i];
        snapshot[i + 1u] = positions[i + 1u];
        snapshot[i + 2u] = positions[i + 2u];
    }
    let faceGroups = (u.surfFaceCount + 63u) / 64u;
    if (gid.x >= faceGroups + (u.surfEdgeCount + 63u) / 64u) { return; }

    // Invalid lanes contribute an empty box to the reduction.
    var lo = vec3<f32>(3.402823e38);
    var hi = -lo;
    if (gid.x < faceGroups) {
        if (vertex < u.surfFaceCount) {
            let i = order[vertex] * 3u;
            let a = readVertex(faces[i]);
            let b = readVertex(faces[i + 1u]);
            let c = readVertex(faces[i + 2u]);
            lo = min(a, min(b, c));
            hi = max(a, max(b, c));
        }
    } else {
        let slot = (gid.x - faceGroups) * 64u + lane;
        if (slot < u.surfEdgeCount) {
            let i = order[u.surfFaceCount + slot] * 2u;
            let a = readVertex(edges[i]);
            let b = readVertex(edges[i + 1u]);
            lo = min(a, b);
            hi = max(a, b);
        }
    }
    let total = clusterCount(u.surfFaceCount, u.surfEdgeCount);
    bounds[primitiveBase(gid.x, total) + lane] = Bounds(lo, hi);
    lows[lane] = lo;
    highs[lane] = hi;
    workgroupBarrier();
    for (var stride = 1u; stride < 64u; stride *= 2u) {
        if ((lane % (stride * 2u)) == 0u) {
            lows[lane] = min(lows[lane], lows[lane + stride]);
            highs[lane] = max(highs[lane], highs[lane + stride]);
            if (stride == 4u) {
                bounds[leafBase(gid.x, total) + lane / 8u] = Bounds(lows[lane], highs[lane]);
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        bounds[gid.x] = Bounds(lows[0], highs[0]);
    }
}
`;

export const QUERY_CONTACTS_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${GEOMETRY_WGSL}
${CLUSTERS_WGSL}
const QUERY_LANES: u32 = ${QUERY_LANES}u;
struct TopoOffsets {
    surfaceIdsOff: u32,
    facesLocalOff: u32,
    edgesLocalOff: u32,
    surfAdjRowPtrOff: u32,
    surfAdjNeighborsOff: u32,
    edgeOppsLocalOff: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<uniform> topo: TopoOffsets;
@group(0) @binding(2) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(3) var<storage, read> pos: array<f32>;
@group(0) @binding(4) var<storage, read> restPos: array<f32>;
@group(0) @binding(5) var<storage, read> topoU32: array<u32>;
@group(0) @binding(6) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(7) var<storage, read> sortedPrims: array<u32>;
@group(1) @binding(0) var<storage, read_write> pairFirst: array<u32>;
@group(1) @binding(1) var<storage, read_write> pairSecond: array<u32>;

fn readPos(gIdx: u32) -> vec3<f32> {
    let o = gIdx * 3u;
    return vec3<f32>(pos[o], pos[o + 1u], pos[o + 2u]);
}

fn boxDistanceSq(lo: vec3<f32>, hi: vec3<f32>, box: Bounds) -> f32 {
    let gap = max(max(lo - box.hi, box.lo - hi), vec3<f32>(0.0));
    return dot(gap, gap);
}

fn readRest(gIdx: u32) -> vec3<f32> {
    let o = gIdx * 3u;
    return vec3<f32>(restPos[o], restPos[o + 1u], restPos[o + 2u]);
}

struct NeighborRow {
    begin: u32, end: u32, lowest: u32, highest: u32,
};

fn neighborRow(vertex: u32) -> NeighborRow {
    // Every surface vertex belongs to a face. Its sorted adjacency row is nonempty.
    let begin = topo.surfAdjNeighborsOff + topoU32[topo.surfAdjRowPtrOff + vertex];
    let end = topo.surfAdjNeighborsOff + topoU32[topo.surfAdjRowPtrOff + vertex + 1u];
    return NeighborRow(begin, end, topoU32[begin], topoU32[end - 1u]);
}

fn isSurfNeighbor(row: NeighborRow, targetVertex: u32) -> bool {
    if (targetVertex < row.lowest || targetVertex > row.highest) { return false; }
    for (var k = row.begin; k < row.end; k++) {
        let neighbor = topoU32[k];
        if (neighbor >= targetVertex) { return neighbor == targetVertex; }
    }
    return false;
}

@compute @workgroup_size(64)
fn query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if ((gid.x / QUERY_LANES) >= u.surfVertexCount) {
        return;
    }
    let sv = sortedPrims[u.surfFaceCount + u.surfEdgeCount + (gid.x / QUERY_LANES)];
    let neighbors = neighborRow(sv);
    let gv = topoU32[topo.surfaceIdsOff + sv];
    let p = readPos(gv);
    if (!(abs(p.x) < 1.0e4 && abs(p.y) < 1.0e4 && abs(p.z) < 1.0e4)) {
        return;
    }
    let total = clusterCount(u.surfFaceCount, u.surfEdgeCount);
    let radius = u.queryRadius;
    let radiusSq = radius * radius;
    let restExclSq = u.restExclRadius * u.restExclRadius;
    let aabbCutSq = (radius + 1.0e-6) * (radius + 1.0e-6);

    for (var group = gid.x % QUERY_LANES; group < (u.surfFaceCount + 63u) / 64u; group += QUERY_LANES) {
        if (boxDistanceSq(p, p, bounds[group]) > aabbCutSq) { continue; }
        for (var leaf = 0u; leaf < 8u; leaf++) {
            if (boxDistanceSq(p, p, bounds[leafBase(group, total) + leaf]) > aabbCutSq) { continue; }
            let begin = group * 64u + leaf * 8u;
            let end = min(begin + 8u, u.surfFaceCount);
            var hits = 0u;
            for (var slot = begin; slot < end; slot++) {
                if (boxDistanceSq(p, p, bounds[primitiveBase(group, total) + slot % 64u]) > aabbCutSq) { continue; }
                let face = sortedPrims[slot];
                let fo = topo.facesLocalOff + face * 3u;
                let la = topoU32[fo];
                let lb = topoU32[fo + 1u];
                let lc = topoU32[fo + 2u];
                if (sv == la || sv == lb || sv == lc) {
                    continue;
                }
                // Apply cheap 2-ring topological filter before reading positions & running closest-point math
                if (u.topologicalRings > 1u && (isSurfNeighbor(neighbors, la) || isSurfNeighbor(neighbors, lb) || isSurfNeighbor(neighbors, lc))) {
                    continue;
                }
                let ga = topoU32[topo.surfaceIdsOff + la];
                let gb = topoU32[topo.surfaceIdsOff + lb];
                let gc = topoU32[topo.surfaceIdsOff + lc];
                let a = readPos(ga);
                let b = readPos(gb);
                let c = readPos(gc);

                let tc = triangleClosestPoint(a, b, c, p);
                let diff = tc.closest - p;
                if (dot(diff, diff) >= radiusSq) {
                    continue;
                }
                // Rest-pose exclusion
                if (u.restExclRadius > 0.0) {
                    let rp = readRest(gv);
                    let rtc = triangleClosestPoint(readRest(ga), readRest(gb), readRest(gc), rp);
                    let rdiff = rtc.closest - rp;
                    if (dot(rdiff, rdiff) < restExclSq) {
                        continue;
                    }
                }
                hits |= 1u << (slot - begin);
            }
            if (hits == 0u) { continue; }
            let count = countOneBits(hits);
            var dst = atomicAdd(&scalars.vtCount, count);
            if (dst + count > u.maxVtPairs) { atomicStore(&scalars.vtOverflow, 1u); }
            while (hits != 0u && dst < u.maxVtPairs) {
                pairFirst[dst] = gv;
                pairSecond[dst] = sortedPrims[begin + firstTrailingBit(hits)];
                hits &= hits - 1u;
                dst++;
            }
        }
    }
}

fn oppositeOf(edge: u32, a: u32, b: u32) -> bool {
    let base = topo.edgeOppsLocalOff + edge * 4u;
    let opposite = vec4<u32>(topoU32[base], topoU32[base + 1u], topoU32[base + 2u], topoU32[base + 3u]);
    return any(opposite == vec4<u32>(a)) || any(opposite == vec4<u32>(b));
}

fn edgeWithinRadiusSq(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, radiusSq: f32) -> bool {
    return closestPointEdgeEdge(a, b, c, d, u.edgeParallelEps).z < radiusSq;
}

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    if ((gid.x / QUERY_LANES) >= u.surfEdgeCount) {
        return;
    }
    let sourceSlot = gid.x / QUERY_LANES;
    let e = sortedPrims[u.surfFaceCount + sourceSlot];
    let eo = topo.edgesLocalOff + e * 2u;
    let lu0 = topoU32[eo];
    let lu1 = topoU32[eo + 1u];
    let firstNeighbors = neighborRow(lu0);
    let secondNeighbors = neighborRow(lu1);
    let gu0 = topoU32[topo.surfaceIdsOff + lu0];
    let gu1 = topoU32[topo.surfaceIdsOff + lu1];
    let p0 = readPos(gu0);
    let p1 = readPos(gu1);
    let sourceValid = all(abs(p0) < vec3<f32>(1e4)) && all(abs(p1) < vec3<f32>(1e4));

    let total = clusterCount(u.surfFaceCount, u.surfEdgeCount);
    let radius = u.queryRadius;
    let radiusSq = radius * radius;
    let restExclSq = u.restExclRadius * u.restExclRadius;
    let aabbCutSq = (radius + 1.0e-6) * (radius + 1.0e-6);
    let loE = min(p0, p1);
    let hiE = max(p0, p1);

    // Visit each unordered pair once in the spatially sorted edge array.
    for (var group = sourceSlot / 64u + gid.x % QUERY_LANES; group < (u.surfEdgeCount + 63u) / 64u; group += QUERY_LANES) {
        let cluster = group + (u.surfFaceCount + 63u) / 64u;
        if (boxDistanceSq(loE, hiE, bounds[cluster]) > aabbCutSq) { continue; }
        for (var leaf = 0u; leaf < 8u; leaf++) {
            if (boxDistanceSq(loE, hiE, bounds[leafBase(cluster, total) + leaf]) > aabbCutSq) { continue; }
            let begin = group * 64u + leaf * 8u;
            let end = min(begin + 8u, u.surfEdgeCount);
            var forwardHits = 0u;
            var reverseHits = 0u;
            for (var slot = max(begin, sourceSlot + 1u); slot < end; slot++) {
                if (boxDistanceSq(loE, hiE, bounds[primitiveBase(cluster, total) + slot % 64u]) > aabbCutSq) { continue; }
                let other = sortedPrims[u.surfFaceCount + slot];
                let oeo = topo.edgesLocalOff + other * 2u;
                let lv0 = topoU32[oeo];
                let lv1 = topoU32[oeo + 1u];
                if (lu0 == lv0 || lu0 == lv1 || lu1 == lv0 || lu1 == lv1) {
                    continue;
                }
                // Apply cheap 2-ring topological & opposite-vertex filter before edge distance math
                var allowFwd = sourceValid;
                var allowRev = true;
                if (u.topologicalRings > 1u && (isSurfNeighbor(firstNeighbors, lv0) || isSurfNeighbor(firstNeighbors, lv1)
                    || isSurfNeighbor(secondNeighbors, lv0) || isSurfNeighbor(secondNeighbors, lv1))) {
                    allowFwd = allowFwd && oppositeOf(other, lu0, lu1);
                    allowRev = allowRev && oppositeOf(e, lv0, lv1);
                    if (!allowFwd && !allowRev) { continue; }
                }
                let gv0 = topoU32[topo.surfaceIdsOff + lv0];
                let gv1 = topoU32[topo.surfaceIdsOff + lv1];
                let q0 = readPos(gv0);
                let q1 = readPos(gv1);

                // The narrow phase is directed: nearly parallel edges can choose different
                // closest features, and the opposite-vertex exemption is directional too.
                var forward = allowFwd && edgeWithinRadiusSq(p0, p1, q0, q1, radiusSq);
                var reverse = allowRev && all(abs(q0) < vec3<f32>(1e4)) && all(abs(q1) < vec3<f32>(1e4))
                    && edgeWithinRadiusSq(q0, q1, p0, p1, radiusSq);
                if (!forward && !reverse) { continue; }
                if (u.restExclRadius > 0.0) {
                    let a = readRest(gu0); let b = readRest(gu1);
                    let c = readRest(gv0); let d = readRest(gv1);
                    forward = forward && !edgeWithinRadiusSq(a, b, c, d, restExclSq);
                    reverse = reverse && !edgeWithinRadiusSq(c, d, a, b, restExclSq);
                }
                let bit = 1u << (slot - begin);
                forwardHits |= select(0u, bit, forward);
                reverseHits |= select(0u, bit, reverse);
            }
            var hits = forwardHits | reverseHits;
            if (hits == 0u) { continue; }
            // All accepted directions in this eight-edge leaf share one global reservation.
            let count = countOneBits(forwardHits) + countOneBits(reverseHits);
            var dst = atomicAdd(&scalars.eeCount, count);
            if (dst + count > u.maxEePairs) { atomicStore(&scalars.eeOverflow, 1u); }
            while (hits != 0u) {
                let offset = firstTrailingBit(hits);
                let bit = 1u << offset;
                let other = sortedPrims[u.surfFaceCount + begin + offset];
                if ((forwardHits & bit) != 0u && dst < u.maxEePairs) {
                    pairFirst[dst] = e;
                    pairSecond[dst] = other;
                    dst++;
                }
                if ((reverseHits & bit) != 0u && dst < u.maxEePairs) {
                    pairFirst[dst] = other;
                    pairSecond[dst] = e;
                    dst++;
                }
                hits &= hits - 1u;
            }
        }
    }
}
`;
