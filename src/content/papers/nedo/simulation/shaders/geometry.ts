// Shared WGSL structs and exact geometric primitives ported from:
// - leco/_src/geometry/warp_distance.py
// - leco/_src/geometry/collision_grid_kernels.py
// - leco/_src/solver/contact.py
// - leco/_src/solver/friction.py

export const SIM_COMMON_WGSL = /* wgsl */ `
struct SimUniforms {
    vertexCount: u32,
    tetCount: u32,
    surfVertexCount: u32,
    surfFaceCount: u32,

    surfEdgeCount: u32,
    maxVtPairs: u32,
    maxEePairs: u32,
    numPoolGroups: u32,

    dt: f32,
    invDt2: f32,
    gravity: f32,
    mu: f32,

    lam: f32,
    alpha: f32,
    bodyRadius: f32,
    bodyStiffness: f32,

    clothRadius: f32,
    clothStiffness: f32,
    friction: f32,
    frictionEps: f32,

    queryRadius: f32,
    restExclRadius: f32,
    datGamma: f32,
    datRadius: f32,

    edgeParallelEps: f32,
    groundHalfX: f32,
    groundHalfY: f32,
    groundHalfZ: f32,

    grabVertex: u32,
    grabStiffness: f32,
    grabRadius: f32,
    sphereRadius: f32,

    grabTargetX: f32,
    grabTargetY: f32,
    grabTargetZ: f32,
    sphereTurn: f32,

    maxContribs: u32,
    wgRefit: u32,
    bodyFriction: f32,
    topologicalRings: u32,

    massDamping: f32,
    relDamping: f32,
    sleepSpeed: f32,
    sleepFactor: f32,
};

struct SimScalars {
    _reservedPeak: u32,
    gradRms: f32,
    gradNormSq: f32,
    _pad0: u32,

    logScaleX: f32,
    logScaleY: f32,
    logScaleZ: f32,
    _pad1: u32,

    newLogScaleX: f32,
    newLogScaleY: f32,
    newLogScaleZ: f32,
    _pad2: u32,

    vtCount: atomic<u32>,
    eeCount: atomic<u32>,
    refreshFlag: atomic<u32>,
    predictorActive: u32,

    contribCount: atomic<u32>,
    contribOverflow: atomic<u32>,
    _res2: u32,
    _res3: u32,

    invertedTets: atomic<u32>,
    lowestYU32: atomic<u32>,
    maxSpeedSqU32: atomic<u32>,
    detectCount: atomic<u32>,

    vtOverflow: atomic<u32>,
    eeOverflow: atomic<u32>,
    _pad3: u32,
    _pad4: u32,
};

fn lengthSq(v: vec3<f32>) -> f32 {
    return dot(v, v);
}

fn maxComp(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn floatToOrderedU32(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (bits & 0x80000000u) != 0u);
    return bits ^ mask;
}
`;

export const GEOMETRY_WGSL = /* wgsl */ `
struct TriClosestResult {
    closest: vec3<f32>,
    bary: vec3<f32>,
};

fn thinTriangleClosestPoint(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> TriClosestResult {
    var closest = a;
    var bary = vec3<f32>(1.0, 0.0, 0.0);
    var best = dot(p - a, p - a);
    let ab = b - a;
    let ac = c - a;
    let normal = cross(ab, ac);
    let areaSq = dot(normal, normal);
    if (areaSq > 0.0) {
        let v = dot(cross(p - a, ac), normal) / areaSq;
        let w = dot(cross(ab, p - a), normal) / areaSq;
        let u = 1.0 - v - w;
        if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
            closest = a + v * ab + w * ac;
            bary = vec3<f32>(u, v, w);
            best = dot(p - closest, p - closest);
        }
    }
    for (var edge: u32 = 0u; edge < 3u; edge = edge + 1u) {
        var s = a;
        var e = b;
        var sId = 0u;
        var eId = 1u;
        if (edge == 1u) {
            s = a; e = c; sId = 0u; eId = 2u;
        } else if (edge == 2u) {
            s = b; e = c; sId = 1u; eId = 2u;
        }
        let dir = e - s;
        let sq = dot(dir, dir);
        var t = 0.0;
        if (sq > 0.0) {
            t = clamp(dot(p - s, dir) / sq, 0.0, 1.0);
        }
        let pt = s + t * dir;
        let d = dot(p - pt, p - pt);
        if (d < best) {
            best = d;
            closest = pt;
            var nb = vec3<f32>(0.0);
            nb[sId] = 1.0 - t;
            nb[eId] = t;
            bary = nb;
        }
    }
    return TriClosestResult(closest, bary);
}

fn triangleClosestPoint(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> TriClosestResult {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let edgeSq = max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)));
    let cr = cross(ab, ac);
    if (dot(cr, cr) <= 1.0e-6 * edgeSq * edgeSq) {
        return thinTriangleClosestPoint(a, b, c, p);
    }

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return TriClosestResult(a, vec3<f32>(1.0, 0.0, 0.0));
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return TriClosestResult(b, vec3<f32>(0.0, 1.0, 0.0));
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return TriClosestResult(c, vec3<f32>(0.0, 0.0, 1.0));
    }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return TriClosestResult(a + v * ab, vec3<f32>(1.0 - v, v, 0.0));
    }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let v = d2 / (d2 - d6);
        return TriClosestResult(a + v * ac, vec3<f32>(1.0 - v, 0.0, v));
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return TriClosestResult(b + v * (c - b), vec3<f32>(0.0, 1.0 - v, v));
    }

    if (va < 0.0 || vb < 0.0 || vc < 0.0 || (va + vb + vc) <= 0.0) {
        return thinTriangleClosestPoint(a, b, c, p);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    return TriClosestResult(a + v * ab + w * ac, vec3<f32>(1.0 - v - w, v, w));
}

fn diffProduct(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

// Returns vec3(s, t, distanceSq) matching wp.closest_point_edge_edge (avoids sqrt)
fn closestPointEdgeEdge(
    p0: vec3<f32>,
    p1: vec3<f32>,
    q0: vec3<f32>,
    q1: vec3<f32>,
    eps: f32,
) -> vec3<f32> {
    let u = p1 - p0;
    let v = q1 - q0;
    let r = p0 - q0;
    let a = dot(u, u);
    let e = dot(v, v);
    let f = dot(v, r);
    let c = dot(u, r);
    let b = dot(u, v);

    var s = 0.0;
    var t = 0.0;
    if (a <= eps && e <= eps) {
        s = 0.0;
        t = 0.0;
    } else if (a <= eps) {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else if (e <= eps) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
    } else {
        let denom = diffProduct(a, e, b, b);
        if (denom > 0.0) {
            s = clamp(diffProduct(b, f, c, e) / denom, 0.0, 1.0);
        } else {
            s = 0.0;
        }
        t = (b * s + f) / e;
        if (t < 0.0) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else if (t > 1.0) {
            t = 1.0;
            s = clamp((b - c) / a, 0.0, 1.0);
        }
    }
    let sep = (p0 + s * u) - (q0 + t * v);
    return vec3<f32>(s, t, dot(sep, sep));
}

// Cubic contact potential matching leco/_src/solver/contact.py (body/cloth_contact_potential == "cubic")
fn contactLoadCubic(distance: f32, radius: f32, stiffness: f32) -> f32 {
    let pen = max(radius - distance, 0.0);
    return stiffness * (pen / radius) * pen;
}

// Smoothed Coulomb friction slip gradient matching leco/_src/solver/friction.py
fn frictionGradient(relative: vec3<f32>, normal: vec3<f32>, load: f32, eps: f32) -> vec3<f32> {
    if (load <= 0.0) {
        return vec3<f32>(0.0);
    }
    let tangent = relative - dot(relative, normal) * normal;
    let dist = length(tangent);
    if (dist <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ratio = min(dist / eps, 1.0);
    let deriv = select(load, load * ratio * (2.0 - ratio), dist < eps);
    var grad = deriv * (tangent / dist);
    grad -= dot(grad, normal) * normal;
    return grad;
}
`;
