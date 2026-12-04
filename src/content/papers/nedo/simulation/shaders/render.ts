// WebGPU 3D studio shaders:
// 1. Compute smooth area-weighted surface normals directly from GPU position buffer
// 2. 2048x2048 directional depth shadow pass with rotated 12-tap Vogel-disk PCF
// 3. Physically-based multi-material surface shader:
//    - Woven linen & cotton jersey cloth: Oren-Nayar rough diffuse, Charlie microfiber
//      sheen BRDF, anti-aliased rest-space weave/knit micro-bump, subsurface fold wrap
//    - Tactile matte-silicone squishy ball: soft GGX + warm subsurface scatter
//    - Satin brushed sphere & architectural oak tabletop with subtle grain and contact AO
// 4. Studio ground plane with radial vignette fade, anti-aliased metric grid, and soft PCF shadow
// 5. Live GPU pull tether reading the grabbed vertex directly from the solver position buffer

export const SURFACE_NORMALS_WGSL = /* wgsl */ `
struct NormParams {
    surfFaceCount: u32,
    surfVertexCount: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> p: NormParams;
@group(0) @binding(1) var<storage, read> pos: array<f32>;           // [N * 3]
@group(0) @binding(2) var<storage, read> surfaceIds: array<u32>;    // [N_surf]
@group(0) @binding(3) var<storage, read> facesLocal: array<u32>;    // [F * 3]
@group(0) @binding(4) var<storage, read> vFaceRowPtr: array<u32>;   // [N_surf + 1]
@group(0) @binding(5) var<storage, read> vFaceIds: array<u32>;      // [F * 3]
@group(0) @binding(6) var<storage, read_write> faceNormals: array<f32>; // [F * 3]
@group(0) @binding(7) var<storage, read_write> renderVerts: array<f32>; // [N_surf * 6]: pos.xyz, normal.xyz

fn readP(gIdx: u32) -> vec3<f32> {
    let o = gIdx * 3u;
    return vec3<f32>(pos[o], pos[o + 1u], pos[o + 2u]);
}

@compute @workgroup_size(64)
fn compute_face_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= p.surfFaceCount) {
        return;
    }
    let fo = f * 3u;
    let ga = surfaceIds[facesLocal[fo]];
    let gb = surfaceIds[facesLocal[fo + 1u]];
    let gc = surfaceIds[facesLocal[fo + 2u]];
    let a = readP(ga);
    let b = readP(gb);
    let c = readP(gc);
    let n = cross(b - a, c - a);
    faceNormals[fo] = n.x;
    faceNormals[fo + 1u] = n.y;
    faceNormals[fo + 2u] = n.z;
}

@compute @workgroup_size(64)
fn gather_vertex_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sv = gid.x;
    if (sv >= p.surfVertexCount) {
        return;
    }
    let gv = surfaceIds[sv];
    let pt = readP(gv);
    let begin = vFaceRowPtr[sv];
    let end = vFaceRowPtr[sv + 1u];
    var n = vec3<f32>(0.0);
    for (var k = begin; k < end; k = k + 1u) {
        let f = vFaceIds[k];
        let fo = f * 3u;
        n += vec3<f32>(faceNormals[fo], faceNormals[fo + 1u], faceNormals[fo + 2u]);
    }
    let len = length(n);
    if (len > 1.0e-12) {
        n = n / len;
    } else {
        n = vec3<f32>(0.0, 1.0, 0.0);
    }
    let vo = sv * 6u;
    renderVerts[vo] = pt.x;
    renderVerts[vo + 1u] = pt.y;
    renderVerts[vo + 2u] = pt.z;
    renderVerts[vo + 3u] = n.x;
    renderVerts[vo + 4u] = n.y;
    renderVerts[vo + 5u] = n.z;
}
`;

export const SCENE_RENDER_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265;
const TWO_PI: f32 = 6.2831853;

struct RenderUniforms {
    viewProj: mat4x4<f32>,
    lightViewProj: mat4x4<f32>,
    cameraPos: vec4<f32>,
    lightDir: vec4<f32>,       // xyz = normalized direction toward key light, w = shadow texel size
    bgColor: vec4<f32>,        // linear RGB
    groundColor: vec4<f32>,    // linear RGB
    gridColor: vec4<f32>,      // linear RGB + alpha
    baseColor: vec4<f32>,      // xyz = ball linear RGB, w = isDark (0 or 1)
    grabTarget: vec4<f32>,     // xyz = target world pos, w = active (0 or 1)
    sceneMeta: vec4<u32>,      // x: 0=ball, 1=cloth, 2=manipulation; y: cloth grid; z: grabVertex
    sceneExtra: vec4<f32>,     // x,y: sphere cos/sin; z: ground half-width; w: table top Y
};

@group(0) @binding(0) var<uniform> r: RenderUniforms;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> livePos: array<f32>;

fn oriented(v: vec3<f32>, instance: u32) -> vec3<f32> {
    if (instance != 1u) { return v; }
    return vec3<f32>(
        r.sceneExtra.x * v.x + r.sceneExtra.y * v.z,
        v.y,
        r.sceneExtra.x * v.z - r.sceneExtra.y * v.x,
    );
}

// --- Shadow Pass ---
@vertex
fn shadow_vs(@location(0) pos: vec3<f32>, @builtin(instance_index) instance: u32) -> @builtin(position) vec4<f32> {
    return r.lightViewProj * vec4<f32>(oriented(pos, instance), 1.0);
}

// Interleaved Gradient Noise for per-pixel Vogel-disk rotation (removes PCF banding)
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

// 12-tap rotated Vogel-disk PCF shadow filter
fn sampleShadow(worldPos: vec3<f32>, bias: f32, pixelCoord: vec2<f32>, radiusTexels: f32) -> f32 {
    let lc = r.lightViewProj * vec4<f32>(worldPos, 1.0);
    let ndc = lc.xyz / lc.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inBounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
    if (!inBounds) {
        return 1.0;
    }
    let texel = r.lightDir.w;
    let depth = clamp(ndc.z - bias, 0.0, 1.0);
    let angleOffset = ign(pixelCoord) * TWO_PI;
    var sum = 0.0;
    const TAPS: i32 = 12;
    const GOLDEN_ANGLE: f32 = 2.39996323;
    for (var i: i32 = 0; i < TAPS; i = i + 1) {
        let fi = f32(i);
        let rad = sqrt((fi + 0.5) / f32(TAPS)) * radiusTexels * texel;
        let theta = fi * GOLDEN_ANGLE + angleOffset;
        let off = vec2<f32>(cos(theta), sin(theta)) * rad;
        let cuv = clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0));
        sum += textureSampleCompareLevel(shadowMap, shadowSampler, cuv, depth);
    }
    return sum / f32(TAPS);
}

// --- Procedural Noise & Cloth Micro-Structure Helpers ---
fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn valueNoise2D(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2D(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        v += amp * valueNoise2D(q);
        q = q * 2.03 + vec2<f32>(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

// Smooth C-infinity plain-weave pattern with exact analytic derivatives.
// Returns vec4(height, dHdu, dHdv, warpOverWeft in [0, 1]).
fn evalPlainWeave(coord: vec2<f32>, fade: f32) -> vec4<f32> {
    if (fade <= 0.001) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.5);
    }
    let u = coord.x;
    let v = coord.y;
    let cu = cos(TWO_PI * u);
    let su = sin(TWO_PI * u);
    let cv = cos(TWO_PI * v);
    let sv = sin(TWO_PI * v);
    let pu = cos(PI * u);
    let qu = sin(PI * u);
    let pv = cos(PI * v);
    let qv = sin(PI * v);

    let alt = 0.45 * pu * pv;
    let h = (0.25 * (cu + cv) + 0.5 * alt * (cu - cv)) * fade;
    let dHdu = (-0.5 * PI * su * (0.5 + alt) - 0.5 * PI * 0.45 * qu * pv * (cu - cv)) * fade;
    let dHdv = (-0.5 * PI * sv * (0.5 - alt) - 0.5 * PI * 0.45 * pu * qv * (cu - cv)) * fade;
    let warpTop = 0.5 + 0.5 * pu * pv * fade;
    return vec4<f32>(h, dHdu, dHdv, warpTop);
}

// Cotton jersey knit micro-structure (fine vertical wale columns + interlocking loops).
// Returns vec3(height, dHdu, dHdv).
fn evalJerseyKnit(coord: vec2<f32>, fade: f32) -> vec3<f32> {
    if (fade <= 0.001) {
        return vec3<f32>(0.0);
    }
    let u = coord.x;
    let v = coord.y;
    let cu = cos(TWO_PI * u);
    let su = sin(TWO_PI * u);
    let phi = TWO_PI * v + 0.58 * cu;
    let h = (0.55 * cu + 0.45 * cos(phi)) * fade;
    let dHdu = (-0.55 * TWO_PI * su + 0.45 * 0.58 * TWO_PI * su * sin(phi)) * fade;
    let dHdv = (-0.45 * TWO_PI * sin(phi)) * fade;
    return vec3<f32>(h, dHdu, dHdv);
}

// Perturb surface normal from analytic UV height gradient using screen-space derivatives
fn perturbNormalUV(
    N: vec3<f32>,
    dPosX: vec3<f32>,
    dPosY: vec3<f32>,
    dTexX: vec2<f32>,
    dTexY: vec2<f32>,
    dH: vec2<f32>,
    strength: f32,
) -> vec3<f32> {
    let det = dTexX.x * dTexY.y - dTexX.y * dTexY.x;
    if (abs(det) < 1.0e-10 || strength <= 0.0) {
        return N;
    }
    let invDet = 1.0 / det;
    var T = (dPosX * dTexY.y - dPosY * dTexX.y) * invDet;
    var B = (dPosY * dTexX.x - dPosX * dTexY.x) * invDet;
    T -= N * dot(N, T);
    B -= N * dot(N, B);
    let tLen = length(T);
    let bLen = length(B);
    if (tLen < 1.0e-6 || bLen < 1.0e-6) {
        return N;
    }
    T /= tLen;
    B /= bLen;
    return normalize(N - (T * dH.x + B * dH.y) * strength);
}

// --- Physically-Based BRDF Components ---

// Fujii qualitative Oren-Nayar rough diffuse (normalized so roughness=0 -> Lambert NdotL)
fn orenNayar(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotL = max(dot(N, L), 0.0);
    let NdotV = max(dot(N, V), 0.0);
    let s = dot(L, V) - NdotL * NdotV;
    let t = select(1.0, max(NdotL, NdotV), s > 0.0);
    let A = PI / (PI + (1.5707963 - 0.6666667) * roughness);
    let B = roughness * A;
    return NdotL * max(A + B * (s / max(t, 1.0e-4)), 0.0);
}

// Charlie inverted-Gaussian microfiber NDF (Estevez & Kulla 2017) + Ashikhmin visibility
fn charlieSheen(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotL = max(dot(N, L), 0.0);
    let NdotV = max(dot(N, V), 0.0);
    if (NdotL <= 0.0) {
        return 0.0;
    }
    let H = normalize(L + V);
    let NdotH = clamp(dot(N, H), 0.0, 1.0);
    let invR = 1.0 / max(roughness, 0.08);
    let sin2h = max(1.0 - NdotH * NdotH, 0.0078125);
    let D = (2.0 + invR) * pow(sin2h, invR * 0.5) / TWO_PI;
    let vis = 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 0.2);
    return min(D * vis * NdotL, 0.9);
}

// GGX specular for solid dielectric / satin materials (silicone ball, sphere, wood tabletop)
fn ggxSpecular(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32, F0: f32) -> f32 {
    let NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
        return 0.0;
    }
    let H = normalize(L + V);
    let NdotH = max(dot(N, H), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * denom * denom + 1.0e-5);
    let fresnel = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    return min(D * fresnel * 0.24, 0.65) * NdotL;
}

// Exact IEC 61966-2-1 linear -> sRGB transfer
fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(max(x, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

// --- Surface Pass ---
struct SurfaceVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
    @location(1) worldNormal: vec3<f32>,
    @location(2) restPos: vec3<f32>,
    @location(3) restNormal: vec3<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) @interpolate(flat) material: u32,
};

@vertex
fn surface_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) restPos: vec3<f32>,
    @location(3) restNormal: vec3<f32>,
    @builtin(vertex_index) id: u32,
    @builtin(instance_index) instance: u32,
) -> SurfaceVSOut {
    var out: SurfaceVSOut;
    out.worldPos = oriented(pos, instance);
    out.clipPos = r.viewProj * vec4<f32>(out.worldPos, 1.0);
    out.worldNormal = oriented(normal, instance);
    out.restPos = restPos;
    out.restNormal = restNormal;
    out.uv = vec2<f32>(0.0);
    out.material = 0u;

    if (r.sceneMeta.x == 1u) {
        // Cloth Sphere: 3 square sheets (materials 1..3) + rotating sphere (material 4)
        let n = max(r.sceneMeta.y, 2u);
        let local = id % (n * n);
        out.uv = vec2<f32>(f32(local % n), f32(local / n)) / f32(n - 1u);
        out.material = select(1u + id / (n * n), 4u, instance == 1u);
    } else if (r.sceneMeta.x == 2u) {
        // Manipulation: T-shirt (material 5) + tabletop (material 6)
        out.material = select(5u, 6u, instance == 2u);
    }
    return out;
}

@fragment
fn surface_fs(in: SurfaceVSOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
    // Compute all screen-space derivatives in uniform control flow (WGSL requirement)
    let dPosX = dpdx(in.worldPos);
    let dPosY = dpdy(in.worldPos);
    let dUvX = dpdx(in.uv);
    let dUvY = dpdy(in.uv);
    let dRestX = dpdx(in.restPos);
    let dRestY = dpdy(in.restPos);

    let edge = min(in.uv, 1.0 - in.uv);
    let hem = min(edge.x, edge.y);
    let hemWidth = max(fwidth(hem), 0.0001);
    let checkUV = in.uv * 9.0;
    let checkWidth = max(fwidth(checkUV), vec2<f32>(0.0001));
    let fineWeaveUV = in.uv * 250.0;
    let fineWeaveFw = max(length(fwidth(fineWeaveUV)), 0.0001);

    // Rest-space knit coordinates for the 3D T-shirt (triplanar blended by restNormal)
    let restN = normalize(in.restNormal);
    let absRN = abs(restN);
    let knitScale = 340.0;
    let kUvY = in.restPos.xz * knitScale;
    let kUvZ = in.restPos.xy * knitScale;
    let kUvX = in.restPos.zy * knitScale;
    let dKnitY_x = dRestX.xz * knitScale;
    let dKnitY_y = dRestY.xz * knitScale;
    let dKnitZ_x = dRestX.xy * knitScale;
    let dKnitZ_y = dRestY.xy * knitScale;
    let dKnitX_x = dRestX.zy * knitScale;
    let dKnitX_y = dRestY.zy * knitScale;
    let fwKnitY = max(length(fwidth(kUvY)), 0.0001);
    let fwKnitZ = max(length(fwidth(kUvZ)), 0.0001);
    let fwKnitX = max(length(fwidth(kUvX)), 0.0001);

    let geomN = normalize(in.worldNormal);
    var N = select(-geomN, geomN, isFront);
    let V = normalize(r.cameraPos.xyz - in.worldPos);
    let L = normalize(r.lightDir.xyz);
    let L2 = normalize(vec3<f32>(-1.25, 0.95, -0.85));
    let Lrim = normalize(vec3<f32>(-0.4, 0.75, -1.1));

    let isDark = r.baseColor.w > 0.5;
    let skyCol = select(vec3<f32>(0.97, 0.98, 1.0), vec3<f32>(0.42, 0.46, 0.54), isDark);
    let gndCol = select(vec3<f32>(0.54, 0.50, 0.46), vec3<f32>(0.18, 0.18, 0.20), isDark);
    let keyCol = vec3<f32>(1.0, 0.975, 0.94);
    let fillCol = vec3<f32>(0.84, 0.90, 1.0);

    // Shadow sample with slope-scaled normal offset along geometric light-facing normal
    let lightFaceN = select(-geomN, geomN, dot(geomN, L) >= 0.0);
    let nDotLGeom = max(dot(lightFaceN, L), 0.0);
    let shadowOffset = lightFaceN * (0.0014 + 0.0022 * (1.0 - nDotLGeom));
    let isClothMat = (in.material >= 1u && in.material <= 3u) || in.material == 5u;
    let shadowRadius = select(2.1, 2.5, isClothMat);
    let shadow = sampleShadow(in.worldPos + shadowOffset, 0.0009, in.clipPos.xy, shadowRadius);

    // Contact AO against floor (y = 0) or tabletop (y = tableTopY when above table)
    let tableY = r.sceneExtra.w;
    let overTable = r.sceneMeta.x == 2u
        && in.material == 5u
        && abs(in.worldPos.x) < 0.42
        && abs(in.worldPos.z) < 0.42
        && in.worldPos.y >= tableY - 0.02;
    let contactHeight = select(in.worldPos.y, max(in.worldPos.y - tableY, 0.0), overTable);
    let contactAO = mix(select(0.76, 0.80, isClothMat), 1.0, smoothstep(0.0, 0.055, contactHeight));

    var color = vec3<f32>(0.0);

    if (in.material >= 1u && in.material <= 3u) {
        // --- Woven Linen / Cotton Sheets (Cloth Sphere) ---
        let dyes = array<vec3<f32>, 3>(
            vec3<f32>(0.44, 0.085, 0.042), // terracotta crimson
            vec3<f32>(0.78, 0.49, 0.17),   // warm ochre linen
            vec3<f32>(0.048, 0.27, 0.30),  // deep slate-teal
        );
        var albedo = dyes[in.material - 1u];

        // Fine anti-aliased plain weave + yarn micro-bump
        let weaveFade = 1.0 - smoothstep(0.22, 0.72, fineWeaveFw);
        let weave = evalPlainWeave(fineWeaveUV, weaveFade);

        // Subtle natural linen slub variation along warp & weft yarns
        let warpSlub = (valueNoise2D(vec2<f32>(in.uv.x * 110.0, in.uv.y * 7.0)) - 0.5) * 0.065;
        let weftSlub = (valueNoise2D(vec2<f32>(in.uv.x * 7.0, in.uv.y * 110.0)) - 0.5) * 0.065;
        let macroTone = (fbm2D(in.uv * 10.0) - 0.5) * 0.05;
        albedo *= 1.0 + macroTone + mix(weftSlub, warpSlub, weave.w) * (0.45 + 0.55 * weaveFade);

        // Subtle two-tone warp/weft yarn contrast & delicate thread micro-shadowing
        let yarnLight = mix(albedo * 0.94, mix(albedo, vec3<f32>(0.78, 0.74, 0.66), 0.10), weave.w);
        albedo = mix(albedo, yarnLight, 0.55 * weaveFade);
        albedo *= 1.0 + weave.x * 0.045;

        // Back side of woven fabric is slightly lighter/softer weft-dominant
        if (!isFront) {
            albedo = mix(albedo, vec3<f32>(0.68, 0.64, 0.58), 0.14);
        }

        // Woven plaid check lines (track shear clearly over the rotating sphere)
        let yarn = abs(fract(checkUV + 0.5) - 0.5);
        let check = 1.0 - smoothstep(vec2<f32>(0.004), 0.004 + checkWidth, yarn);
        albedo = mix(albedo, vec3<f32>(0.78, 0.73, 0.60), 0.22 * max(check.x, check.y));

        // Subtle running-stitch cream hem border
        let hemLine = 1.0 - smoothstep(0.0022, 0.0022 + hemWidth, abs(hem - 0.028));
        let stitchCoord = select(in.uv.x, in.uv.y, edge.x < edge.y) * 140.0;
        let stitchDash = smoothstep(-0.15, 0.25, cos(TWO_PI * stitchCoord));
        albedo = mix(albedo, vec3<f32>(0.90, 0.83, 0.67), hemLine * mix(0.52, 0.86, stitchDash));

        // Delicate linen weave micro-normal perturbation
        N = perturbNormalUV(N, dPosX, dPosY, dUvX * 250.0, dUvY * 250.0, weave.yz, 0.045);

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.28;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.35, 1.0, shadow);

        // Oren-Nayar matte cloth diffuse + gentle wrap for rich, sculptural folds
        let diffKey = orenNayar(N, V, L, 0.88);
        let wrapKey = max((dot(N, L) + 0.20) / 1.20, 0.0);
        let softDiff = mix(diffKey, wrapKey, 0.24);
        let diffFill = orenNayar(N, V, L2, 0.88) * 0.18;

        // Subtle warm subsurface scatter at fold terminators & backlit edges
        let backScatter = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0) * (1.0 - 0.60 * max(dot(N, L), 0.0));
        let sssCol = pow(max(albedo, vec3<f32>(0.005)), vec3<f32>(0.75));
        let sss = sssCol * (backScatter * 0.10 * shadow + max(wrapKey - diffKey, 0.0) * 0.12 * shadowFactor);

        // Charlie microfiber grazing sheen (soft velvety edges, zero rubbery GGX!)
        let sheenColor = mix(albedo, vec3<f32>(0.96, 0.94, 0.90), 0.45);
        let sheenKey = charlieSheen(N, V, L, 0.54) * 0.30 * mix(0.25, 1.0, shadow);
        let sheenRim = charlieSheen(N, V, Lrim, 0.60) * 0.13;
        let sheenEnv = pow(1.0 - NdotV, 3.0) * 0.095 * (0.40 + 0.60 * hemi);

        let diffuseAtten = 1.0 - min(sheenKey * 0.32 + sheenEnv * 0.35, 0.30);
        color = albedo * diffuseAtten * (ambient * contactAO + keyCol * softDiff * 0.88 * shadowFactor + fillCol * diffFill);
        color += sss * keyCol + sheenColor * (keyCol * sheenKey + skyCol * (sheenRim + sheenEnv) * contactAO);

    } else if (in.material == 5u) {
        // --- Heavyweight Cotton Jersey T-Shirt (Manipulation) ---
        var albedo = vec3<f32>(0.042, 0.225, 0.275);

        // Pick dominant rest-space projection axis for fine jersey knit bump
        let pickY = absRN.y >= absRN.x && absRN.y >= absRN.z;
        let pickZ = !pickY && absRN.z >= absRN.x;
        let knitUV = select(select(kUvX, kUvZ, pickZ), kUvY, pickY);
        let dKnitX = select(select(dKnitX_x, dKnitZ_x, pickZ), dKnitY_x, pickY);
        let dKnitY = select(select(dKnitX_y, dKnitZ_y, pickZ), dKnitY_y, pickY);
        let knitFw = select(select(fwKnitX, fwKnitZ, pickZ), fwKnitY, pickY);

        let knitFade = 1.0 - smoothstep(0.20, 0.68, knitFw);
        let knit = evalJerseyKnit(knitUV, knitFade);

        // Soft multi-scale heather cotton melange locked to restPos (organic cotton depth at all zooms)
        let triW = pow(absRN, vec3<f32>(4.0));
        let triNorm = triW / max(triW.x + triW.y + triW.z, 1.0e-5);
        let heatherCoarse =
            fbm2D(in.restPos.xz * 22.0) * triNorm.y +
            fbm2D(in.restPos.xy * 22.0) * triNorm.z +
            fbm2D(in.restPos.zy * 22.0) * triNorm.x;
        let heatherFine =
            valueNoise2D(in.restPos.xz * 120.0) * triNorm.y +
            valueNoise2D(in.restPos.xy * 120.0) * triNorm.z +
            valueNoise2D(in.restPos.zy * 120.0) * triNorm.x;
        let heather = (heatherCoarse - 0.5) * 0.095 + (heatherFine - 0.5) * 0.055;

        // Blend gentle cotton melange fleck into the dyed teal jersey
        albedo = mix(albedo, vec3<f32>(0.22, 0.35, 0.38), clamp(heather + 0.035, 0.0, 0.18));
        albedo *= 1.0 + knit.x * 0.032;

        // Inner side of the cotton jersey is slightly lighter/softer grey-teal
        if (!isFront) {
            albedo = mix(albedo, vec3<f32>(0.32, 0.42, 0.45), 0.24);
        }

        // Subtle fine cotton jersey micro-normal perturbation
        N = perturbNormalUV(N, dPosX, dPosY, dKnitX, dKnitY, knit.yz, 0.032);

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.29;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.36, 1.0, shadow);

        // Oren-Nayar high-roughness cotton diffuse + controlled fold softness
        let diffKey = orenNayar(N, V, L, 0.92);
        let wrapKey = max((dot(N, L) + 0.22) / 1.22, 0.0);
        let softDiff = mix(diffKey, wrapKey, 0.26);
        let diffFill = orenNayar(N, V, L2, 0.92) * 0.19;

        // Gentle warm tabletop bounce on underside of lifted folds
        let tableBounce = max(-N.y, 0.0) * vec3<f32>(0.46, 0.34, 0.22) * 0.12 * smoothstep(0.30, 0.0, contactHeight);

        // Subsurface softness across thin cotton creases
        let backScatter = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0) * (1.0 - 0.60 * max(dot(N, L), 0.0));
        let sssCol = pow(max(albedo, vec3<f32>(0.005)), vec3<f32>(0.78));
        let sss = sssCol * (backScatter * 0.09 * shadow + max(wrapKey - diffKey, 0.0) * 0.12 * shadowFactor);

        // Charlie cotton fuzz sheen (soft luminous grazing folds, zero glossy plastic dot!)
        let sheenColor = mix(albedo, vec3<f32>(0.88, 0.93, 0.95), 0.50);
        let sheenKey = charlieSheen(N, V, L, 0.56) * 0.32 * mix(0.25, 1.0, shadow);
        let sheenRim = charlieSheen(N, V, Lrim, 0.62) * 0.15;
        let sheenEnv = pow(1.0 - NdotV, 2.8) * 0.11 * (0.40 + 0.60 * hemi);

        let diffuseAtten = 1.0 - min(sheenKey * 0.32 + sheenEnv * 0.35, 0.30);
        color = albedo * diffuseAtten * (ambient * contactAO + keyCol * softDiff * 0.88 * shadowFactor + fillCol * diffFill + tableBounce);
        color += sss * keyCol + sheenColor * (keyCol * sheenKey + skyCol * (sheenRim + sheenEnv) * contactAO);

    } else if (in.material == 6u) {
        // --- Architectural Matte Oak Tabletop (Manipulation) ---
        let isTop = abs(restN.y) > 0.5;
        let woodUV = select(vec2<f32>(in.restPos.x + in.restPos.z, in.restPos.y), in.restPos.xz, isTop);
        let warp = fbm2D(woodUV * vec2<f32>(2.5, 14.0)) * 0.35;
        let rings = sin((woodUV.y * 28.0 + warp * 12.0) * PI) * 0.5 + 0.5;
        let fineGrain = valueNoise2D(woodUV * vec2<f32>(8.0, 95.0));
        let grain = mix(rings, fineGrain, 0.42);

        var albedo = mix(vec3<f32>(0.42, 0.30, 0.19), vec3<f32>(0.53, 0.40, 0.27), grain);
        // Subtle edge bevel framing near tabletop rim
        let rimDist = max(abs(in.restPos.x), abs(in.restPos.z));
        let bevelShade = mix(1.0, 0.88, smoothstep(0.386, 0.400, rimDist));
        albedo *= bevelShade;

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.35;
        let shadowFactor = mix(0.46, 1.0, shadow);
        let diffKey = max(dot(N, L), 0.0);
        let diffFill = max(dot(N, L2), 0.0) * 0.18;
        let spec = ggxSpecular(N, V, L, 0.62, 0.03) * 0.45 * shadow;
        let floorAO = mix(0.78, 1.0, smoothstep(0.0, 0.05, in.worldPos.y));

        color = albedo * (ambient * floorAO + keyCol * diffKey * 0.88 * shadowFactor + fillCol * diffFill);
        color += keyCol * spec;

    } else if (in.material == 4u) {
        // --- Satin Anodized Rotating Sphere (Cloth Sphere) ---
        let local = vec3<f32>(
            r.sceneExtra.x * geomN.x - r.sceneExtra.y * geomN.z,
            geomN.y,
            r.sceneExtra.y * geomN.x + r.sceneExtra.x * geomN.z,
        );
        // Single meridian band and vermilion registration mark make the 360-deg turn clear
        let stripe = (1.0 - smoothstep(0.035, 0.055, abs(local.x))) * smoothstep(-0.02, 0.02, local.z);
        let mark = smoothstep(0.977, 0.983, dot(local, normalize(vec3<f32>(0.45, -0.44, 0.78))));
        let brush = (valueNoise2D(vec2<f32>(atan2(local.z, local.x) * 10.0, local.y * 85.0)) - 0.5) * 0.035;
        var albedo = mix(vec3<f32>(0.47, 0.55, 0.64), vec3<f32>(0.04, 0.067, 0.11), stripe);
        albedo = mix(albedo, vec3<f32>(0.70, 0.15, 0.038), mark) * (1.0 + brush);

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.34;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.42, 1.0, shadow);
        let diffKey = max(dot(N, L), 0.0);
        let diffFill = max(dot(N, L2), 0.0) * 0.20;
        let spec = ggxSpecular(N, V, L, 0.28, 0.055) * shadow;
        let rim = pow(1.0 - NdotV, 3.5) * 0.14 * (0.4 + 0.6 * hemi);

        color = albedo * (ambient * contactAO + keyCol * diffKey * 0.88 * shadowFactor + fillCol * diffFill);
        color += keyCol * spec + skyCol * rim * contactAO;

    } else {
        // --- Tactile Matte-Silicone Squishy Ball (Material 0) ---
        let albedo = r.baseColor.rgb;
        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.34;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.45, 1.0, shadow);
        let wrapDiff = max((dot(N, L) + 0.20) / 1.20, 0.0);
        let diffFill = max(dot(N, L2), 0.0) * 0.18;
        let spec = ggxSpecular(N, V, L, 0.36, 0.038) * shadow;
        let rim = pow(1.0 - NdotV, 3.2) * 0.14 * (0.4 + 0.6 * hemi);
        // Subtle warm silicone subsurface glow in deep shadow cavities
        let sss = vec3<f32>(0.92, 0.28, 0.10) * max(wrapDiff - max(dot(N, L), 0.0), 0.0) * 0.22 * shadowFactor;

        color = albedo * (ambient * contactAO + keyCol * wrapDiff * 0.88 * shadowFactor + fillCol * diffFill);
        color += sss + keyCol * spec + skyCol * rim * contactAO;
    }

    // Gentle ACES filmic tone map + exact sRGB encode
    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = linearToSrgb(color);
    return vec4<f32>(color, 1.0);
}

// --- Studio Ground Plane Pass ---
struct GroundVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
};

@vertex
fn ground_vs(@builtin(vertex_index) vid: u32) -> GroundVSOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.5, -1.5),
        vec2<f32>( 1.5, -1.5),
        vec2<f32>( 1.5,  1.5),
        vec2<f32>(-1.5, -1.5),
        vec2<f32>( 1.5,  1.5),
        vec2<f32>(-1.5,  1.5),
    );
    let scale = r.sceneExtra.z / 1.5;
    let c = corners[vid] * scale;
    let wp = vec3<f32>(c.x, 0.0, c.y);
    var out: GroundVSOut;
    out.clipPos = r.viewProj * vec4<f32>(wp, 1.0);
    out.worldPos = wp;
    return out;
}

@fragment
fn ground_fs(in: GroundVSOut) -> @location(0) vec4<f32> {
    let p = in.worldPos.xz;
    let dist = length(p);
    let fade = 1.0 - smoothstep(0.65, 1.48, dist);

    // Subtle metric grid every 10 cm (0.1 m) with anti-aliased derivatives
    let coord = p / 0.10;
    let grid = abs(fract(coord - 0.5) - 0.5) / max(fwidth(coord), vec2<f32>(1.0e-4));
    let line = 1.0 - min(min(grid.x, grid.y), 1.0);

    let shadow = sampleShadow(in.worldPos + vec3<f32>(0.0, 0.001, 0.0), 0.0007, in.clipPos.xy, 2.4);
    let isDark = r.baseColor.w > 0.5;
    let shadowStrength = select(0.28, 0.44, isDark);
    var lit = mix(1.0 - shadowStrength, 1.0, shadow);

    // Soft ambient occlusion around tabletop base in Manipulation mode
    if (r.sceneMeta.x == 2u) {
        let boxGap = max(abs(p) - vec2<f32>(0.40, 0.40), vec2<f32>(0.0));
        let tableDist = length(boxGap);
        lit *= mix(0.80, 1.0, smoothstep(0.0, 0.12, tableDist));
    }

    var base = mix(r.groundColor.rgb, r.gridColor.rgb, line * r.gridColor.a * fade);
    base *= lit;
    var color = mix(r.bgColor.rgb, base, fade);
    color = linearToSrgb(color);
    return vec4<f32>(color, 1.0);
}

// --- Live GPU Pull Tether Line Pass (rendered only while dragging in Pull mode) ---
@vertex
fn tether_vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let go = r.sceneMeta.z * 3u;
    let anchor = vec3<f32>(livePos[go], livePos[go + 1u], livePos[go + 2u]);
    let pt = select(r.grabTarget.xyz, anchor, vid == 0u);
    return r.viewProj * vec4<f32>(pt, 1.0);
}

@fragment
fn tether_fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.22, 0.52, 0.96, 0.92);
}
`;
