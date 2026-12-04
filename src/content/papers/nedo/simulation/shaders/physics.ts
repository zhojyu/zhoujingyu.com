// WGSL compute shaders for:
// 1. prepare_step: analytic body contact query (ground box / sphere / tabletop) + inertial target
// 2. tet_elasticity: Stable Neo-Hookean tetrahedral elasticity (resets contribCount)
// 3. self_contact_vt / self_contact_ee: dynamic compact per-vertex contact and friction gradients
// 4. gather_gradients & vertex_energy_add: gather element + contact gradients, add inertia & external forces
// 5. finish_step & measure_step: velocity update, position commit, diagnostics

import {
    type SimScene,
    TABLE_HALF_X,
    TABLE_HALF_Y,
    TABLE_HALF_Z,
} from "../scenes";
import { GEOMETRY_WGSL, SIM_COMMON_WGSL } from "./geometry";

export const prepareFinishShader = (scene: SimScene) => /* wgsl */ `
${SIM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read_write> pos: array<f32>;
@group(0) @binding(3) var<storage, read_write> vel: array<f32>;
@group(0) @binding(4) var<storage, read_write> inertial: array<f32>;
@group(0) @binding(5) var<storage, read_write> candidate: array<f32>;
@group(0) @binding(6) var<storage, read_write> bodyContact: array<f32>; // [N * 6]: point.xyz, normal.xyz
@group(0) @binding(7) var<storage, read_write> rawVel: array<f32>; // scratch copy for race-free neighbor velocity damping

fn readPos(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(pos[o], pos[o + 1u], pos[o + 2u]);
}

fn readVel(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(vel[o], vel[o + 1u], vel[o + 2u]);
}

fn readCand(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(candidate[o], candidate[o + 1u], candidate[o + 2u]);
}

// Exact signed closest point & outward normal on an axis-aligned box.
fn queryBox(p: vec3<f32>, c: vec3<f32>, b: vec3<f32>) -> array<vec3<f32>, 2> {
    let lp = p - c;
    let q = clamp(lp, -b, b);
    let diff = lp - q;
    let d2 = dot(diff, diff);
    if (d2 > 1.0e-18) {
        return array<vec3<f32>, 2>(c + q, diff * inverseSqrt(d2));
    }
    let dxPos = b.x - lp.x;
    let dxNeg = lp.x + b.x;
    let dyPos = b.y - lp.y;
    let dyNeg = lp.y + b.y;
    let dzPos = b.z - lp.z;
    let dzNeg = lp.z + b.z;

    var best = dyPos;
    var closest = vec3<f32>(p.x, c.y + b.y, p.z);
    var normal = vec3<f32>(0.0, 1.0, 0.0);

    if (dyNeg < best) { best = dyNeg; closest = vec3<f32>(p.x, c.y - b.y, p.z); normal = vec3<f32>(0.0, -1.0, 0.0); }
    if (dxPos < best) { best = dxPos; closest = vec3<f32>(c.x + b.x, p.y, p.z); normal = vec3<f32>(1.0, 0.0, 0.0); }
    if (dxNeg < best) { best = dxNeg; closest = vec3<f32>(c.x - b.x, p.y, p.z); normal = vec3<f32>(-1.0, 0.0, 0.0); }
    if (dzPos < best) { best = dzPos; closest = vec3<f32>(p.x, p.y, c.z + b.z); normal = vec3<f32>(0.0, 0.0, 1.0); }
    if (dzNeg < best) { closest = vec3<f32>(p.x, p.y, c.z - b.z); normal = vec3<f32>(0.0, 0.0, -1.0); }
    return array<vec3<f32>, 2>(closest, normal);
}

fn queryGroundBox(p: vec3<f32>) -> array<vec3<f32>, 2> {
    return queryBox(
        p,
        vec3<f32>(0.0, -u.groundHalfY, 0.0),
        vec3<f32>(u.groundHalfX, u.groundHalfY, u.groundHalfZ),
    );
}

${
    scene === "cloth"
        ? `
// Exact analytic closest point on sphere (center = (0, R, 0)) vs ground box.
fn closestBody(p: vec3<f32>) -> array<vec3<f32>, 2> {
    let ground = queryGroundBox(p);
    let groundSd = dot(p - ground[0], ground[1]);
    let center = vec3<f32>(0.0, u.sphereRadius, 0.0);
    let d = p - center;
    let d2 = dot(d, d);
    let dist = sqrt(d2);
    let sphereSd = dist - u.sphereRadius;
    if (sphereSd < groundSd) {
        let n = select(vec3<f32>(0.0, 1.0, 0.0), d / dist, d2 > 1.0e-18);
        return array<vec3<f32>, 2>(center + n * u.sphereRadius, n);
    }
    return ground;
}
`
        : scene === "manipulation"
          ? `
// Exact analytic tabletop box centered at (0, ${TABLE_HALF_Y}, 0) vs ground box.
fn closestBody(p: vec3<f32>) -> array<vec3<f32>, 2> {
    let ground = queryGroundBox(p);
    let table = queryBox(
        p,
        vec3<f32>(0.0, ${TABLE_HALF_Y}, 0.0),
        vec3<f32>(${TABLE_HALF_X}, ${TABLE_HALF_Y}, ${TABLE_HALF_Z}),
    );
    let gSd = dot(p - ground[0], ground[1]);
    let tSd = dot(p - table[0], table[1]);
    if (tSd < gSd) {
        return table;
    }
    return ground;
}
`
          : ""
}

@compute @workgroup_size(64)
fn prepare_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.invertedTets, 0u);
        atomicStore(&scalars.lowestYU32, floatToOrderedU32(1.0e9));
        atomicStore(&scalars.maxSpeedSqU32, 0u);
        atomicStore(&scalars.vtOverflow, 0u);
        atomicStore(&scalars.eeOverflow, 0u);
        atomicStore(&scalars.contribOverflow, 0u);
        atomicStore(&scalars.detectCount, 0u);
        atomicStore(&scalars.refreshFlag, 1u); // Trigger initial detect(positions)
        scalars.predictorActive = 1u;
    }
    if (i >= u.vertexCount) {
        return;
    }
    let x = readPos(i);
    let v = readVel(i);
    let bo = i * 6u;
    let bc = ${scene === "ball" ? "queryGroundBox(x)" : "closestBody(x)"};
    bodyContact[bo] = bc[0].x;
    bodyContact[bo + 1u] = bc[0].y;
    bodyContact[bo + 2u] = bc[0].z;
    bodyContact[bo + 3u] = bc[1].x;
    bodyContact[bo + 4u] = bc[1].y;
    bodyContact[bo + 5u] = bc[1].z;

    let inert = x + u.dt * v;
    let o = i * 3u;
    inertial[o] = inert.x;
    inertial[o + 1u] = inert.y;
    inertial[o + 2u] = inert.z;
}

@compute @workgroup_size(64)
fn finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) {
        return;
    }
    let oldX = readPos(i);
    let newX = readCand(i);
    let prevV = readVel(i);
    var newV = (newX - oldX) / u.dt;

    // Mild high-frequency reversal damping (> 90 deg velocity flip in a single 3.3 ms step)
    if (u.relDamping > 0.0) {
        let newSq = dot(newV, newV);
        let prevSq = dot(prevV, prevV);
        if (newSq > 1.0e-12 && prevSq > 1.0e-12) {
            let cosAngle = dot(newV, prevV) * inverseSqrt(newSq * prevSq);
            let rev = max(0.0, -cosAngle);
            newV *= 1.0 - min(0.45, u.relDamping * 2.5) * rev;
        }
    }

    let o = i * 3u;
    vel[o] = newV.x;
    vel[o + 1u] = newV.y;
    vel[o + 2u] = newV.z;
    if (u.relDamping > 0.0 || u.sleepSpeed > 0.0) {
        rawVel[o] = newV.x;
        rawVel[o + 1u] = newV.y;
        rawVel[o + 2u] = newV.z;
    }
    pos[o] = newX.x;
    pos[o + 1u] = newX.y;
    pos[o + 2u] = newX.z;
}
`;

export const DAMP_VELOCITY_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> rawVel: array<f32>;
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphSrc: array<u32>;
@group(0) @binding(4) var<storage, read_write> vel: array<f32>;

@compute @workgroup_size(64)
fn damp_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) {
        return;
    }
    let o = i * 3u;
    var v = vec3<f32>(rawVel[o], rawVel[o + 1u], rawVel[o + 2u]);

    // 1. 1-ring relative velocity damping (preserves freefall & rigid translation,
    //    suppresses high-frequency elastic tentacle and cloth oscillation).
    if (u.relDamping > 0.0) {
        let begin = graphRowPtr[i];
        let end = graphRowPtr[i + 1u];
        var avg = vec3<f32>(0.0);
        for (var e = begin; e < end; e = e + 1u) {
            let nb = graphSrc[e] * 3u;
            avg += vec3<f32>(rawVel[nb], rawVel[nb + 1u], rawVel[nb + 2u]);
        }
        avg /= f32(max(end - begin, 1u));
        v = mix(v, avg, u.relDamping);
    }

    // 2. Quadratic-onset micro-settling damping:
    //    Zero slope at v = sleepSpeed (~5-7 cm/s) so visible bouncing decays smoothly
    //    without a sudden freeze, while strongly suppressing sub-2.5 cm/s resting jitter.
    if (u.sleepSpeed > 0.0) {
        let speed = length(v);
        let remain = 1.0 - smoothstep(0.0, u.sleepSpeed, speed);
        let w = remain * remain;
        v *= mix(1.0, u.sleepFactor, w);
    }

    vel[o] = v.x;
    vel[o + 1u] = v.y;
    vel[o + 2u] = v.z;
}
`;

export const TET_ELASTICITY_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> tets: array<u32>;
@group(0) @binding(3) var<storage, read> dmInv: array<f32>;
@group(0) @binding(4) var<storage, read> tetVol: array<f32>;
@group(0) @binding(5) var<storage, read_write> cornerGrad: array<f32>; // [T * 12]
@group(0) @binding(6) var<storage, read_write> scalars: SimScalars;

fn readV3(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
}

// Stable Neo-Hookean elasticity matching leco/_src/solver/tet_elasticity.py
@compute @workgroup_size(64)
fn tet_elasticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t == 0u) {
        atomicStore(&scalars.contribCount, 0u);
    }
    if (t >= u.tetCount) {
        return;
    }
    let to = t * 4u;
    let i = tets[to];
    let j = tets[to + 1u];
    let k = tets[to + 2u];
    let l = tets[to + 3u];

    let xi = readV3(i);
    let ds = mat3x3<f32>(readV3(j) - xi, readV3(k) - xi, readV3(l) - xi);

    let mo = t * 9u;
    let dm = mat3x3<f32>(
        vec3<f32>(dmInv[mo], dmInv[mo + 1u], dmInv[mo + 2u]),
        vec3<f32>(dmInv[mo + 3u], dmInv[mo + 4u], dmInv[mo + 5u]),
        vec3<f32>(dmInv[mo + 6u], dmInv[mo + 7u], dmInv[mo + 8u]),
    );

    let f = ds * dm;
    let f0 = f[0];
    let f1 = f[1];
    let f2 = f[2];

    let c0 = cross(f1, f2);
    let c1 = cross(f2, f0);
    let c2 = cross(f0, f1);

    let detF = dot(f0, c0);
    let stretch = detF - u.alpha;
    let pressure = u.lam * stretch;

    let stress = mat3x3<f32>(
        u.mu * f0 + pressure * c0,
        u.mu * f1 + pressure * c1,
        u.mu * f2 + pressure * c2,
    );

    let vol = tetVol[t];
    let h = vol * (stress * transpose(dm));
    let gj = h[0];
    let gk = h[1];
    let gl = h[2];
    let gi = -gj - gk - gl;

    let co = t * 12u;
    cornerGrad[co] = gi.x;
    cornerGrad[co + 1u] = gi.y;
    cornerGrad[co + 2u] = gi.z;
    cornerGrad[co + 3u] = gj.x;
    cornerGrad[co + 4u] = gj.y;
    cornerGrad[co + 5u] = gj.z;
    cornerGrad[co + 6u] = gk.x;
    cornerGrad[co + 7u] = gk.y;
    cornerGrad[co + 8u] = gk.z;
    cornerGrad[co + 9u] = gl.x;
    cornerGrad[co + 10u] = gl.y;
    cornerGrad[co + 11u] = gl.z;
}
`;

export const measureStepShader = (hasTets: boolean) => /* wgsl */ `
${SIM_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(3) var<storage, read> velocity: array<f32>;
${
    hasTets
        ? `
@group(0) @binding(4) var<storage, read> tets: array<u32>;
@group(0) @binding(5) var<storage, read> dmInv: array<f32>;

fn readV3(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
}
`
        : ""
}

@compute @workgroup_size(64)
fn measure_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < u.vertexCount) {
        let o = gid.x * 3u;
        let v = vec3<f32>(velocity[o], velocity[o + 1u], velocity[o + 2u]);
        atomicMin(&scalars.lowestYU32, floatToOrderedU32(x[o + 1u]));
        atomicMax(&scalars.maxSpeedSqU32, bitcast<u32>(dot(v, v)));
    }
${
    hasTets
        ? `
    let t = gid.x;
    if (t >= u.tetCount) {
        return;
    }
    let to = t * 4u;
    let xi = readV3(tets[to]);
    let ds = mat3x3<f32>(readV3(tets[to + 1u]) - xi, readV3(tets[to + 2u]) - xi, readV3(tets[to + 3u]) - xi);
    let mo = t * 9u;
    let dm = mat3x3<f32>(
        vec3<f32>(dmInv[mo], dmInv[mo + 1u], dmInv[mo + 2u]),
        vec3<f32>(dmInv[mo + 3u], dmInv[mo + 4u], dmInv[mo + 5u]),
        vec3<f32>(dmInv[mo + 6u], dmInv[mo + 7u], dmInv[mo + 8u]),
    );
    let f = ds * dm;
    let detF = dot(f[0], cross(f[1], f[2]));
    if (detF <= 0.0) {
        atomicAdd(&scalars.invertedTets, 1u);
    }
`
        : ""
}
}
`;

const CONTACT_CONTRIBUTION_WGSL = /* wgsl */ `
struct ContactContribution {
    gradient: vec3<f32>,
    next: u32, // one-based record index, zero ends the list
};
`;

export const SELF_CONTACT_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${GEOMETRY_WGSL}
${CONTACT_CONTRIBUTION_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> currentPos: array<f32>;
@group(0) @binding(4) var<storage, read> prims: array<u32>; // facesGlobal [F*3] for VT, edgesGlobal [E*2] for EE
@group(0) @binding(5) var<storage, read> pairFirst: array<u32>;
@group(0) @binding(6) var<storage, read> pairSecond: array<u32>;
@group(0) @binding(7) var<storage, read_write> contactHeads: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> contributions: array<ContactContribution>;

fn readX(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
}

fn readCur(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(currentPos[o], currentPos[o + 1u], currentPos[o + 2u]);
}

// Allocate contribution records dynamically only for active contacts (dist < clothRadius).
fn recordContact(vertex: u32, gradient: vec3<f32>) {
    let valid = select(vec3<f32>(0.0), gradient, abs(gradient) < vec3<f32>(1.0e20));
    if (any(valid != vec3<f32>(0.0))) {
        let slot = atomicAdd(&scalars.contribCount, 1u);
        if (slot < u.maxContribs) {
            let next = atomicExchange(&contactHeads[vertex], slot + 1u);
            contributions[slot] = ContactContribution(valid, next);
        } else {
            atomicStore(&scalars.contribOverflow, 1u);
        }
    }
}

// Vertex-Triangle self-contact + friction matching leco/_src/solver/kernels.py cloth_energy (VT branch)
@compute @workgroup_size(128)
fn self_contact_vt(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.vtCount), u.maxVtPairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    let radius = u.clothRadius;
    while (pair < count) {
        let v0 = pairFirst[pair];
        let face = pairSecond[pair];
        let fo = face * 3u;
        let v1 = prims[fo];
        let v2 = prims[fo + 1u];
        let v3 = prims[fo + 2u];

        let pt = readX(v0);
        let a = readX(v1);
        let b = readX(v2);
        let c = readX(v3);

        let lower = min(a, min(b, c));
        let upper = max(a, max(b, c));
        let mag = max(1.0, max(maxComp(abs(pt)), max(maxComp(abs(lower)), maxComp(abs(upper)))));
        let cutoff = radius + 40.0 * max(1.0e-6, 4.76837158203125e-7 * mag);
        let gap = max(max(lower - pt, pt - upper), vec3<f32>(0.0));
        if (dot(gap, gap) <= cutoff * cutoff) {
            let ab = b - a;
            let ac = c - a;
            let axis = cross(ab, ac);
            let axisSq = dot(axis, axis);
            let edgeSq = max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)));
            let ptAxis = dot(pt - a, axis);
            let bAxis = dot(ab, axis);
            let cAxis = dot(ac, axis);
            let loAxis = min(0.0, min(bAxis, cAxis));
            let hiAxis = max(0.0, max(bAxis, cAxis));
            let sepAxis = max(0.0, max(loAxis - ptAxis, ptAxis - hiAxis));
            if (!(axisSq > 1.0e-6 * edgeSq * edgeSq && sepAxis * sepAxis > cutoff * cutoff * axisSq)) {
                let tc = triangleClosestPoint(a, b, c, pt);
                let separation = pt - tc.closest;
                let dist = length(separation);
                if (dist < radius && dist > 0.0) {
                    let load = contactLoadCubic(dist, radius, u.clothStiffness);
                    let normal = separation / dist;
                    let w = vec4<f32>(1.0, -tc.bary.x, -tc.bary.y, -tc.bary.z);
                    let rel = w.x * (pt - readCur(v0))
                            + w.y * (a - readCur(v1))
                            + w.z * (b - readCur(v2))
                            + w.w * (c - readCur(v3));
                    let slipGrad = frictionGradient(rel, normal, u.friction * load, u.frictionEps);
                    let fBase = -load * normal + slipGrad;
                    recordContact(v0, w.x * fBase);
                    recordContact(v1, w.y * fBase);
                    recordContact(v2, w.z * fBase);
                    recordContact(v3, w.w * fBase);
                }
            }
        }
        pair = pair + stride;
    }
}

// Edge-Edge self-contact + friction matching leco/_src/solver/kernels.py cloth_energy (EE branch)
// Note: directed EE pairs scatter only onto source edge endpoints (v0, v1).
@compute @workgroup_size(128)
fn self_contact_ee(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.eeCount), u.maxEePairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    let radius = u.clothRadius;
    while (pair < count) {
        let e0 = pairFirst[pair];
        let e1 = pairSecond[pair];
        let v0 = prims[e0 * 2u];
        let v1 = prims[e0 * 2u + 1u];
        let v2 = prims[e1 * 2u];
        let v3 = prims[e1 * 2u + 1u];

        let a = readX(v0);
        let b = readX(v1);
        let c = readX(v2);
        let d = readX(v3);

        let lo1 = min(a, b);
        let hi1 = max(a, b);
        let lo2 = min(c, d);
        let hi2 = max(c, d);
        let mag = max(1.0, max(max(maxComp(abs(lo1)), maxComp(abs(hi1))), max(maxComp(abs(lo2)), maxComp(abs(hi2)))));
        let cutoff = radius + 40.0 * max(1.0e-6, 4.76837158203125e-7 * mag);
        let gap = max(max(lo1 - hi2, lo2 - hi1), vec3<f32>(0.0));
        if (dot(gap, gap) <= cutoff * cutoff) {
            let ab = b - a;
            let cd = d - c;
            let axis = cross(ab, cd);
            let axisSq = dot(axis, axis);
            let bAxis = dot(ab, axis);
            let cAxis = dot(c - a, axis);
            let dAxis = dot(d - a, axis);
            let sepAxis = max(0.0, max(min(0.0, bAxis) - max(cAxis, dAxis), min(cAxis, dAxis) - max(0.0, bAxis)));
            if (!(axisSq > 1.0e-8 * dot(ab, ab) * dot(cd, cd) && sepAxis * sepAxis > cutoff * cutoff * axisSq)) {
                let ee = closestPointEdgeEdge(a, b, c, d, u.edgeParallelEps);
                let s = ee.x;
                let t = ee.y;
                let distSq = ee.z;
                if (distSq < radius * radius && distSq > 0.0) {
                    let separation = (a + s * ab) - (c + t * cd);
                    let dist = sqrt(distSq);
                    let load = contactLoadCubic(dist, radius, u.clothStiffness);
                    let normal = separation / dist;
                    let w = vec4<f32>(1.0 - s, s, t - 1.0, -t);
                    let rel = w.x * (a - readCur(v0))
                            + w.y * (b - readCur(v1))
                            + w.z * (c - readCur(v2))
                            + w.w * (d - readCur(v3));
                    let slipGrad = frictionGradient(rel, normal, u.friction * load, u.frictionEps);
                    let fBase = -load * normal + slipGrad;
                    // Directed EE record differentiates only its source edge (corner < 2)
                    recordContact(v0, w.x * fBase);
                    recordContact(v1, w.y * fBase);
                }
            }
        }
        pair = pair + stride;
    }
}
`;

export const VERTEX_GATHER_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${CONTACT_CONTRIBUTION_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> cornerGrad: array<f32>;
@group(0) @binding(2) var<storage, read> vElemRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> vElemCorner: array<u32>;
@group(0) @binding(4) var<storage, read_write> contactHeads: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;
@group(0) @binding(6) var<storage, read> contributions: array<ContactContribution>;

@compute @workgroup_size(64)
fn gather_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) {
        return;
    }
    var g = vec3<f32>(0.0);
    let begin = vElemRowPtr[i];
    let end = vElemRowPtr[i + 1u];
    for (var idx = begin; idx < end; idx = idx + 1u) {
        let ec = vElemCorner[idx];
        let o = ec * 3u;
        g += vec3<f32>(cornerGrad[o], cornerGrad[o + 1u], cornerGrad[o + 2u]);
    }
    // Both contact dispatches have finished. Detach the list for the next iteration.
    var contactGradient = vec3<f32>(0.0);
    var link = atomicExchange(&contactHeads[i], 0u);
    while (link != 0u) {
        let contribution = contributions[link - 1u];
        contactGradient += contribution.gradient;
        link = contribution.next;
    }
    g += contactGradient;
    let vo = i * 3u;
    grad[vo] = g.x;
    grad[vo + 1u] = g.y;
    grad[vo + 2u] = g.z;
}
`;

export const VERTEX_ENERGY_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
${GEOMETRY_WGSL}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> inertial: array<f32>;
@group(0) @binding(3) var<storage, read> currentPos: array<f32>;
@group(0) @binding(4) var<storage, read> restPos: array<f32>;
@group(0) @binding(5) var<storage, read> mass: array<f32>;
@group(0) @binding(6) var<storage, read> bodyContact: array<f32>;
@group(0) @binding(7) var<storage, read_write> grad: array<f32>;

@group(0) @binding(8) var<storage, read_write> rmsPartial: array<vec2<f32>>;
var<workgroup> rmsScratch: array<f32, 64>;

fn addVertexEnergy(i: u32) -> vec3<f32> {
    let o = i * 3u;
    let xi = vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
    let inrt = vec3<f32>(inertial[o], inertial[o + 1u], inertial[o + 2u]);
    let cur = vec3<f32>(currentPos[o], currentPos[o + 1u], currentPos[o + 2u]);
    let m = mass[i];

    // Inertia + Variational IP mass damping + Gravity (axis = 1)
    var g = (m * u.invDt2) * (xi - inrt);
    if (u.massDamping > 0.0) {
        g += (m * u.massDamping / u.dt) * (xi - cur);
    }
    g.y += u.gravity * m;

    // Coulomb friction acts on motion relative to the closest body surface.
    let bo = i * 6u;
    let bPt = vec3<f32>(bodyContact[bo], bodyContact[bo + 1u], bodyContact[bo + 2u]);
    let bN = vec3<f32>(bodyContact[bo + 3u], bodyContact[bo + 4u], bodyContact[bo + 5u]);
    let gap = dot(xi - bPt, bN);
    let load = contactLoadCubic(gap, u.bodyRadius, u.bodyStiffness);
    if (load > 0.0) {
        g -= load * bN;
        var rel = xi - cur;
        let onSphere = u.sphereRadius > 0.0 && bPt.y > 1e-6;
        if (onSphere && u.sphereTurn != 0.0) {
            // Subtract the displacement of the contacting material point on the sphere.
            let s = sin(u.sphereTurn);
            let c = 1.0 - cos(u.sphereTurn);
            rel -= vec3<f32>(c * bPt.x + s * bPt.z, 0.0, c * bPt.z - s * bPt.x);
        }
        g += frictionGradient(rel, bN, u.bodyFriction * load, u.frictionEps);
    }

    // Optional interactive spring pull force (external_forces): inactive when grabStiffness == 0
    if (u.grabStiffness > 0.0 && u.grabVertex < u.vertexCount) {
        let go = u.grabVertex * 3u;
        let gRest = vec3<f32>(restPos[go], restPos[go + 1u], restPos[go + 2u]);
        let iRest = vec3<f32>(restPos[o], restPos[o + 1u], restPos[o + 2u]);
        let rDiff = iRest - gRest;
        let r2 = dot(rDiff, rDiff);
        let sigma2 = u.grabRadius * u.grabRadius;
        // Vertices of the three independent sheets occupy contiguous, equal-sized ranges.
        let sheetSize = max(1u, u.vertexCount / 3u);
        let sameSheet = u.sphereRadius == 0.0 || i / sheetSize == u.grabVertex / sheetSize;
        if (sameSheet && r2 < 9.0 * sigma2) {
            let w = exp(-0.5 * r2 / sigma2);
            // Keep rest-space offset for volumetric bodies; for thin cloth/garments,
            // pinch directly toward grabTarget so folds can freely rotate 180 deg.
            let targetOffset = select(vec3<f32>(0.0), rDiff, u.tetCount > 0u);
            let pullPt = vec3<f32>(u.grabTargetX, u.grabTargetY, u.grabTargetZ) + targetOffset;
            let pullDiff = pullPt - xi;
            let pullDist = length(pullDiff);
            // Keep spring 100% linear for crisp response; only hard-cap extreme snag stretch
            let maxPullDisp = select(0.22, 0.35, u.tetCount > 0u);
            let capScale = select(1.0, maxPullDisp / pullDist, pullDist > maxPullDisp);
            let extForce = (u.grabStiffness * w * capScale) * pullDiff;
            g -= extForce;
        }
    }

    let total = vec3<f32>(grad[o], grad[o + 1u], grad[o + 2u]) + g;
    grad[o] = total.x;
    grad[o + 1u] = total.y;
    grad[o + 2u] = total.z;
    return total;
}

// Reuse the gradient in registers. Scaling by the local peak before squaring
// keeps the partial norm finite for both small and large forces.
@compute @workgroup_size(64)
fn vertex_energy_add(@builtin(global_invocation_id) gid: vec3<u32>,
                     @builtin(local_invocation_index) lane: u32,
                     @builtin(workgroup_id) group: vec3<u32>) {
    var g = vec3<f32>(0.0);
    if (gid.x < u.vertexCount) { g = addVertexEnergy(gid.x); }
    rmsScratch[lane] = max(abs(g.x), max(abs(g.y), abs(g.z)));
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { rmsScratch[lane] = max(rmsScratch[lane], rmsScratch[lane + k]); }
        workgroupBarrier();
    }
    let peak = workgroupUniformLoad(&rmsScratch[0]);
    let scaled = g / max(peak, 1.17549435e-38);
    rmsScratch[lane] = dot(scaled, scaled);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { rmsScratch[lane] += rmsScratch[lane + k]; }
        workgroupBarrier();
    }
    if (lane == 0u) { rmsPartial[group.x] = vec2<f32>(peak, rmsScratch[0]); }
}
`;
