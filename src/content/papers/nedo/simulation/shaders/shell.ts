// Membrane and signed dihedral gradients from leco/_src/solver/elasticity.py.
// The shell and volume kernels share the same four-corner gather layout.
import { SIM_COMMON_WGSL } from "./geometry";

export const SHELL_ELASTICITY_WGSL = /* wgsl */ `
${SIM_COMMON_WGSL}
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> invRest: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;
@group(0) @binding(6) var<storage, read_write> scalars: SimScalars;

fn position(vertex: u32) -> vec3<f32> {
    let i = 3u * vertex;
    return vec3<f32>(pos[i], pos[i + 1u], pos[i + 2u]);
}

fn writeCorner(corner: u32, g: vec3<f32>) {
    let i = 3u * corner;
    grad[i] = g.x;
    grad[i + 1u] = g.y;
    grad[i + 2u] = g.z;
}

fn normalDerivative(n: vec3<f32>, magnitude: f32, g: vec3<f32>) -> vec3<f32> {
    return (g - n * dot(n, g)) / magnitude;
}

@compute @workgroup_size(64)
fn shell_elasticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let element = gid.x;
    if (element == 0u) {
        atomicStore(&scalars.contribCount, 0u);
    }
    if (element >= arrayLength(&ids)) { return; }
    let v = ids[element];
    let x0 = position(v.x);
    let x1 = position(v.y);
    let x2 = position(v.z);
    let weight = weights[element];
    let corner = element * 4u;

    // Triangles come first. The columns of F map a rest tangent into world space.
    if (element < u.surfFaceCount) {
        let dm = invRest[element];
        let f0 = (x1 - x0) * dm.x + (x2 - x0) * dm.y;
        let f1 = (x1 - x0) * dm.z + (x2 - x0) * dm.w;
        let normal = cross(f0, f1);
        let ratio = max(length(normal), 1e-10);
        let pressure = (u.lam * (ratio - 1.0) - u.mu) / ratio;
        let p0 = weight * (u.mu * f0 + pressure * cross(f1, normal));
        let p1 = weight * (u.mu * f1 + pressure * cross(normal, f0));
        let g1 = p0 * dm.x + p1 * dm.z;
        let g2 = p0 * dm.y + p1 * dm.w;
        writeCorner(corner, -g1 - g2);
        writeCorner(corner + 1u, g1);
        writeCorner(corner + 2u, g2);
        return;
    }

    // Each remaining element is a hinge between two triangles sharing x2--x3.
    let x3 = position(v.w);
    let a = x2 - x0;
    let b = x3 - x0;
    let c = x3 - x1;
    let d = x2 - x1;
    let first = cross(a, b);
    let second = cross(c, d);
    let edge = x3 - x2;
    let al = length(first);
    let bl = length(second);
    let el = length(edge);
    var gi = vec3<f32>(0.0);
    var gj = gi;
    var gk = gi;
    var gl = gi;
    if (min(al, min(bl, el)) >= 1e-6) {
        let n1 = first / al;
        let n2 = second / bl;
        let tangent = edge / el;
        let crossed = cross(n1, n2);
        let cosine = dot(n1, n2);
        let sine = dot(tangent, crossed);
        let scale = weight * atan2(sine, cosine) / (cosine * cosine + sine * sine);
        let dc = -sine * scale;
        let ds = cosine * scale;
        let g1 = normalDerivative(n1, al, dc * n2 + ds * cross(n2, tangent));
        let g2 = normalDerivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
        let ge = normalDerivative(tangent, el, ds * crossed);
        let ga = cross(b, g1);
        let gb = cross(g1, a);
        let gc = cross(d, g2);
        let gd = cross(g2, c);
        gi = -ga - gb;
        gj = -gc - gd;
        gk = ga + gd - ge;
        gl = gb + gc + ge;
    }
    writeCorner(corner, gi);
    writeCorner(corner + 1u, gj);
    writeCorner(corner + 2u, gk);
    writeCorner(corner + 3u, gl);
}
`;
