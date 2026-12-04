// WebGPU 3D studio renderer for the NeDO simulations.
// Renders directly from the solver's GPU position buffer (zero CPU vertex copies),
// with GPU smooth normals, static rest-space attributes for cloth weave/knit shading,
// 2048x2048 Vogel-disk PCF shadow mapping, 4x MSAA, back-face culling for solid meshes,
// live GPU pull tether, shared compiled pipelines, and zero per-frame JS allocations.

import { getRenderPipelines, type RenderPipelines } from "./gpu-context";
import {
    type CameraState,
    CLOTH_GROUND_SIDE,
    CLOTH_GRID,
    isShellScene,
    SCENE_CONFIGS,
    sphereAngle,
    TABLE_TOP_Y,
} from "./scenes";
import type { NedoSolver } from "./solver";

const SHADOW_MAP_SIZE = 2048;

function mat4PerspectiveInto(
    out: Float32Array,
    fovY: number,
    aspect: number,
    near: number,
    far: number,
): void {
    const f = 1.0 / Math.tan(fovY * 0.5);
    const nf = 1.0 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = far * nf;
    out[11] = -1.0;
    out[14] = far * near * nf;
}

function mat4Ortho(
    left: number,
    right: number,
    bottom: number,
    top: number,
    near: number,
    far: number,
): Float32Array {
    const out = new Float32Array(16);
    out[0] = 2 / (right - left);
    out[5] = 2 / (top - bottom);
    out[10] = 1 / (near - far);
    out[12] = (left + right) / (left - right);
    out[13] = (bottom + top) / (bottom - top);
    out[14] = near / (near - far);
    out[15] = 1;
    return out;
}

function mat4LookAtInto(
    out: Float32Array,
    eye: readonly [number, number, number],
    target: readonly [number, number, number],
): void {
    let zx = eye[0] - target[0],
        zy = eye[1] - target[1],
        zz = eye[2] - target[2];
    const zLen = Math.hypot(zx, zy, zz) || 1;
    zx /= zLen;
    zy /= zLen;
    zz /= zLen;

    let xx = zz,
        xy = 0,
        xz = -zx;
    const xLen = Math.hypot(xx, xy, xz) || 1;
    xx /= xLen;
    xy /= xLen;
    xz /= xLen;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    out[0] = xx;
    out[1] = yx;
    out[2] = zx;
    out[3] = 0;
    out[4] = xy;
    out[5] = yy;
    out[6] = zy;
    out[7] = 0;
    out[8] = xz;
    out[9] = yz;
    out[10] = zz;
    out[11] = 0;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
}

function mat4MulInto(
    out: Float32Array,
    a: Float32Array,
    b: Float32Array,
): void {
    for (let col = 0; col < 4; col++) {
        const o = col * 4;
        const b0 = b[o],
            b1 = b[o + 1],
            b2 = b[o + 2],
            b3 = b[o + 3];
        out[o] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
        out[o + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
        out[o + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
        out[o + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
}

function srgbToLinear(c: number): number {
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

// Precomputed linear palette constants matching the page light/dark surface tokens
const THEME_LIGHT = {
    bgSrgb: [0.957, 0.945, 0.918] as const,
    bgLin: [
        srgbToLinear(0.957),
        srgbToLinear(0.945),
        srgbToLinear(0.918),
    ] as const,
    gndLin: [
        srgbToLinear(0.885),
        srgbToLinear(0.882),
        srgbToLinear(0.875),
    ] as const,
    gridLin: [
        srgbToLinear(0.68),
        srgbToLinear(0.69),
        srgbToLinear(0.71),
        0.38,
    ] as const,
};
const THEME_DARK = {
    bgSrgb: [0.115, 0.117, 0.125] as const,
    bgLin: [
        srgbToLinear(0.115),
        srgbToLinear(0.117),
        srgbToLinear(0.125),
    ] as const,
    gndLin: [
        srgbToLinear(0.165),
        srgbToLinear(0.168),
        srgbToLinear(0.18),
    ] as const,
    gridLin: [
        srgbToLinear(0.32),
        srgbToLinear(0.33),
        srgbToLinear(0.36),
        0.34,
    ] as const,
};
const BALL_LIN = [
    srgbToLinear(0.886),
    srgbToLinear(0.439),
    srgbToLinear(0.227),
] as const;

export function cameraEye(cam: CameraState): [number, number, number] {
    const ce = Math.cos(cam.elevation);
    return [
        cam.target[0] + cam.distance * ce * Math.sin(cam.azimuth),
        cam.target[1] + cam.distance * Math.sin(cam.elevation),
        cam.target[2] + cam.distance * ce * Math.cos(cam.azimuth),
    ];
}

export function unprojectRay(
    cam: CameraState,
    aspect: number,
    ndcX: number,
    ndcY: number,
): { origin: [number, number, number]; dir: [number, number, number] } {
    const eye = cameraEye(cam);
    let fx = cam.target[0] - eye[0],
        fy = cam.target[1] - eye[1],
        fz = cam.target[2] - eye[2];
    const fLen = Math.hypot(fx, fy, fz) || 1;
    fx /= fLen;
    fy /= fLen;
    fz /= fLen;

    let rx = -fz,
        ry = 0,
        rz = fx;
    const rLen = Math.hypot(rx, ry, rz) || 1;
    rx /= rLen;
    ry /= rLen;
    rz /= rLen;

    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const tanHalf = Math.tan(cam.fovY * 0.5);
    const sx = ndcX * aspect * tanHalf;
    const sy = ndcY * tanHalf;

    const dx = fx + rx * sx + ux * sy;
    const dy = fy + ry * sx + uy * sy;
    const dz = fz + rz * sx + uz * sy;
    const dLen = Math.hypot(dx, dy, dz) || 1;
    return { origin: eye, dir: [dx / dLen, dy / dLen, dz / dLen] };
}

function uploadStaticMesh(
    device: GPUDevice,
    mesh: { renderVertices: Float32Array; indices: Uint16Array },
) {
    const make = (data: Float32Array | Uint16Array, usage: number) => {
        const b = device.createBuffer({
            size: Math.max(16, (data.byteLength + 3) & ~3),
            usage: usage | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(b, 0, data);
        return b;
    };
    return {
        vertices: make(mesh.renderVertices, GPUBufferUsage.VERTEX),
        indices: make(mesh.indices, GPUBufferUsage.INDEX),
        count: mesh.indices.length,
    };
}

/**
 * Build a static interleaved [restPos.xyz, restNormal.xyz] vertex buffer for
 * the simulated surface so material-space fabric coordinates stay locked to
 * the mesh under arbitrary folding and stretching.
 */
function buildRestSurfaceVertices(solver: NedoSolver): Float32Array {
    const {
        restPositions,
        surfaceIds,
        surfaceFacesLocal,
        surfaceVertexCount,
        surfaceFaceCount,
    } = solver.mesh;
    const out = new Float32Array(surfaceVertexCount * 6);

    for (let sv = 0; sv < surfaceVertexCount; sv++) {
        const gv = surfaceIds[sv] * 3;
        const vo = sv * 6;
        out[vo] = restPositions[gv];
        out[vo + 1] = restPositions[gv + 1];
        out[vo + 2] = restPositions[gv + 2];
    }

    for (let f = 0; f < surfaceFaceCount; f++) {
        const fo = f * 3;
        const la = surfaceFacesLocal[fo];
        const lb = surfaceFacesLocal[fo + 1];
        const lc = surfaceFacesLocal[fo + 2];
        const oa = la * 6;
        const ob = lb * 6;
        const oc = lc * 6;

        const abx = out[ob] - out[oa];
        const aby = out[ob + 1] - out[oa + 1];
        const abz = out[ob + 2] - out[oa + 2];
        const acx = out[oc] - out[oa];
        const acy = out[oc + 1] - out[oa + 1];
        const acz = out[oc + 2] - out[oa + 2];

        const nx = aby * acz - abz * acy;
        const ny = abz * acx - abx * acz;
        const nz = abx * acy - aby * acx;

        out[oa + 3] += nx;
        out[oa + 4] += ny;
        out[oa + 5] += nz;
        out[ob + 3] += nx;
        out[ob + 4] += ny;
        out[ob + 5] += nz;
        out[oc + 3] += nx;
        out[oc + 4] += ny;
        out[oc + 5] += nz;
    }

    for (let sv = 0; sv < surfaceVertexCount; sv++) {
        const vo = sv * 6;
        const nx = out[vo + 3];
        const ny = out[vo + 4];
        const nz = out[vo + 5];
        const len = Math.hypot(nx, ny, nz);
        if (len > 1e-12) {
            out[vo + 3] = nx / len;
            out[vo + 4] = ny / len;
            out[vo + 5] = nz / len;
        } else {
            out[vo + 3] = 0;
            out[vo + 4] = 1;
            out[vo + 5] = 0;
        }
    }

    return out;
}

export class SimulationRenderer {
    private readonly device: GPUDevice;
    private readonly context: GPUCanvasContext;
    private readonly format: GPUTextureFormat;
    private readonly solver: NedoSolver;
    private readonly pipelines: RenderPipelines;
    private readonly isThinShell: boolean;

    private readonly bodyMesh: ReturnType<typeof uploadStaticMesh> | null;
    private readonly bodyInstance: number;
    private readonly normUniformBuf: GPUBuffer;
    private readonly faceNormalsBuf: GPUBuffer;
    private readonly renderVertsBuf: GPUBuffer;
    private readonly restVertsBuf: GPUBuffer;
    private readonly renderUniformBuf: GPUBuffer;

    private readonly bgFaceNormals: GPUBindGroup;
    private readonly bgVertNormals: GPUBindGroup;

    private readonly shadowTex: GPUTexture;
    private readonly shadowView: GPUTextureView;
    private readonly shadowSampler: GPUSampler;

    private readonly bgShadowDouble: GPUBindGroup;
    private readonly bgShadowBack: GPUBindGroup;
    private readonly bgSurfaceDouble: GPUBindGroup;
    private readonly bgSurfaceBack: GPUBindGroup;
    private readonly bgGround: GPUBindGroup;
    private readonly bgTether: GPUBindGroup;

    private msaaTex: GPUTexture | null = null;
    private msaaView: GPUTextureView | null = null;
    private depthTex: GPUTexture | null = null;
    private depthView: GPUTextureView | null = null;
    private renderedPositionVersion = -1;
    private texW = 0;
    private texH = 0;

    private readonly wgFaces: number;
    private readonly wgSurfVerts: number;
    private readonly lightViewProj: Float32Array;
    private readonly lightDir: [number, number, number];

    // Pre-allocated per-frame scratch buffers (zero GC churn at 60/120 FPS)
    private readonly viewMat = new Float32Array(16);
    private readonly projMat = new Float32Array(16);
    private readonly viewProjMat = new Float32Array(16);
    private readonly uniformAB = new ArrayBuffer(272);
    private readonly ub = new Float32Array(this.uniformAB);
    private readonly ubU32 = new Uint32Array(this.uniformAB);
    private readonly eyeScratch: [number, number, number] = [0, 0, 0];

    static async create(
        canvas: HTMLCanvasElement,
        solver: NedoSolver,
        format: GPUTextureFormat,
    ): Promise<SimulationRenderer> {
        const pipelines = await getRenderPipelines(solver.device, format);
        return new SimulationRenderer(canvas, solver, format, pipelines);
    }

    private constructor(
        canvas: HTMLCanvasElement,
        solver: NedoSolver,
        format: GPUTextureFormat,
        pipelines: RenderPipelines,
    ) {
        this.device = solver.device;
        this.solver = solver;
        this.format = format;
        this.pipelines = pipelines;
        this.isThinShell = isShellScene(solver.scene);

        if (solver.mesh.scene === "cloth") {
            this.bodyMesh = uploadStaticMesh(this.device, solver.mesh.sphere);
            this.bodyInstance = 1;
        } else if (solver.mesh.scene === "manipulation") {
            this.bodyMesh = uploadStaticMesh(this.device, solver.mesh.table);
            this.bodyInstance = 2;
        } else {
            this.bodyMesh = null;
            this.bodyInstance = 0;
        }

        const ctx = canvas.getContext("webgpu");
        if (!ctx) {
            throw new Error("Could not acquire WebGPU canvas context");
        }
        this.context = ctx;
        this.context.configure({
            device: this.device,
            format: this.format,
            alphaMode: "opaque",
        });

        const F = solver.mesh.surfaceFaceCount;
        const N_surf = solver.mesh.surfaceVertexCount;
        this.wgFaces = Math.ceil(F / 64);
        this.wgSurfVerts = Math.ceil(N_surf / 64);

        this.normUniformBuf = this.device.createBuffer({
            label: "normUniforms",
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(
            this.normUniformBuf,
            0,
            new Uint32Array([F, N_surf, 0, 0]),
        );

        this.faceNormalsBuf = this.device.createBuffer({
            label: "faceNormals",
            size: F * 12,
            usage: GPUBufferUsage.STORAGE,
        });
        this.renderVertsBuf = this.device.createBuffer({
            label: "renderVerts",
            size: N_surf * 24,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
        });

        const restVerts = buildRestSurfaceVertices(solver);
        this.restVertsBuf = this.device.createBuffer({
            label: "restVerts",
            size: restVerts.byteLength,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.restVertsBuf, 0, restVerts);

        this.bgFaceNormals = this.device.createBindGroup({
            layout: pipelines.pFaceNormals.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.normUniformBuf } },
                { binding: 1, resource: { buffer: solver.posBuf } },
                { binding: 2, resource: { buffer: solver.surfaceIdsBuf } },
                {
                    binding: 3,
                    resource: { buffer: solver.surfaceFacesLocalBuf },
                },
                { binding: 6, resource: { buffer: this.faceNormalsBuf } },
            ],
        });
        this.bgVertNormals = this.device.createBindGroup({
            layout: pipelines.pVertNormals.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.normUniformBuf } },
                { binding: 1, resource: { buffer: solver.posBuf } },
                { binding: 2, resource: { buffer: solver.surfaceIdsBuf } },
                { binding: 4, resource: { buffer: solver.surfVFaceRowPtrBuf } },
                { binding: 5, resource: { buffer: solver.surfVFaceIdsBuf } },
                { binding: 6, resource: { buffer: this.faceNormalsBuf } },
                { binding: 7, resource: { buffer: this.renderVertsBuf } },
            ],
        });

        // Scene-tuned directional shadow map frustum for crisp fold & contact shadows
        const sceneCfg = SCENE_CONFIGS[solver.scene];
        const lx = 1.45,
            ly = 3.1,
            lz = 1.95;
        const lLen = Math.hypot(lx, ly, lz);
        this.lightDir = [lx / lLen, ly / lLen, lz / lLen];
        const lView = new Float32Array(16);
        mat4LookAtInto(lView, [lx, ly, lz], [0, sceneCfg.shadowCenterY, 0]);
        const sExt = sceneCfg.shadowHalfExtent;
        const lProj = mat4Ortho(-sExt, sExt, -sExt, sExt, 0.4, 6.5);
        this.lightViewProj = new Float32Array(16);
        mat4MulInto(this.lightViewProj, lProj, lView);

        this.shadowTex = this.device.createTexture({
            label: "shadowMap",
            size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE],
            format: "depth32float",
            usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING,
        });
        this.shadowView = this.shadowTex.createView();
        this.shadowSampler = this.device.createSampler({
            compare: "less",
            magFilter: "linear",
            minFilter: "linear",
        });

        this.renderUniformBuf = this.device.createBuffer({
            label: "renderUniforms",
            size: 272,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.bgShadowDouble = this.device.createBindGroup({
            layout: pipelines.pShadowDouble.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuf } },
            ],
        });
        this.bgShadowBack = this.device.createBindGroup({
            layout: pipelines.pShadowBack.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuf } },
            ],
        });
        this.bgSurfaceDouble = this.device.createBindGroup({
            layout: pipelines.pSurfaceDouble.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuf } },
                { binding: 1, resource: this.shadowView },
                { binding: 2, resource: this.shadowSampler },
            ],
        });
        this.bgSurfaceBack = this.device.createBindGroup({
            layout: pipelines.pSurfaceBack.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuf } },
                { binding: 1, resource: this.shadowView },
                { binding: 2, resource: this.shadowSampler },
            ],
        });
        this.bgGround = this.device.createBindGroup({
            layout: pipelines.pGround.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuf } },
                { binding: 1, resource: this.shadowView },
                { binding: 2, resource: this.shadowSampler },
            ],
        });
        this.bgTether = this.device.createBindGroup({
            layout: pipelines.pTether.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.renderUniformBuf } },
                { binding: 3, resource: { buffer: solver.posBuf } },
            ],
        });

        // Pre-fill constant uniform fields once
        this.ub.set(this.lightViewProj, 16);
        this.ub[36] = this.lightDir[0];
        this.ub[37] = this.lightDir[1];
        this.ub[38] = this.lightDir[2];
        this.ub[39] = 1.0 / SHADOW_MAP_SIZE;
        this.ub[52] = BALL_LIN[0];
        this.ub[53] = BALL_LIN[1];
        this.ub[54] = BALL_LIN[2];
    }

    private ensureAttachments(width: number, height: number): void {
        if (
            this.texW === width &&
            this.texH === height &&
            this.msaaView &&
            this.depthView
        ) {
            return;
        }
        this.msaaTex?.destroy();
        this.depthTex?.destroy();
        this.texW = width;
        this.texH = height;
        this.msaaTex = this.device.createTexture({
            label: "msaaColor",
            size: [width, height],
            sampleCount: 4,
            format: this.format,
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.msaaView = this.msaaTex.createView();
        this.depthTex = this.device.createTexture({
            label: "msaaDepth",
            size: [width, height],
            sampleCount: 4,
            format: "depth24plus",
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.depthView = this.depthTex.createView();
    }

    render(
        camera: CameraState,
        width: number,
        height: number,
        isDark: boolean,
    ): void {
        if (width <= 0 || height <= 0) return;
        this.ensureAttachments(width, height);

        const ce = Math.cos(camera.elevation);
        const eye = this.eyeScratch;
        eye[0] =
            camera.target[0] + camera.distance * ce * Math.sin(camera.azimuth);
        eye[1] =
            camera.target[1] + camera.distance * Math.sin(camera.elevation);
        eye[2] =
            camera.target[2] + camera.distance * ce * Math.cos(camera.azimuth);

        mat4LookAtInto(this.viewMat, eye, camera.target);
        mat4PerspectiveInto(
            this.projMat,
            camera.fovY,
            width / height,
            0.05,
            25.0,
        );
        mat4MulInto(this.viewProjMat, this.projMat, this.viewMat);

        const theme = isDark ? THEME_DARK : THEME_LIGHT;
        const ub = this.ub;
        const u32 = this.ubU32;
        ub.set(this.viewProjMat, 0);

        ub[32] = eye[0];
        ub[33] = eye[1];
        ub[34] = eye[2];
        ub[35] = 1;

        ub[40] = theme.bgLin[0];
        ub[41] = theme.bgLin[1];
        ub[42] = theme.bgLin[2];
        ub[43] = 1;

        ub[44] = theme.gndLin[0];
        ub[45] = theme.gndLin[1];
        ub[46] = theme.gndLin[2];
        ub[47] = 1;

        ub[48] = theme.gridLin[0];
        ub[49] = theme.gridLin[1];
        ub[50] = theme.gridLin[2];
        ub[51] = theme.gridLin[3];

        ub[55] = isDark ? 1 : 0;

        ub[56] = this.solver.grab.target[0];
        ub[57] = this.solver.grab.target[1];
        ub[58] = this.solver.grab.target[2];
        ub[59] = this.solver.grab.active ? 1 : 0;

        if (this.solver.scene === "cloth") {
            const angle = sphereAngle(
                this.solver.stepCount * this.solver.params.timestep,
            );
            u32[60] = 1;
            u32[61] = CLOTH_GRID;
            u32[62] = this.solver.grab.vertex;
            u32[63] = 0;
            ub[64] = Math.cos(angle);
            ub[65] = Math.sin(angle);
            ub[66] = CLOTH_GROUND_SIDE / 2;
            ub[67] = 0;
        } else if (this.solver.scene === "manipulation") {
            u32[60] = 2;
            u32[61] = 0;
            u32[62] = this.solver.grab.vertex;
            u32[63] = 0;
            ub[64] = 1;
            ub[65] = 0;
            ub[66] = 1.5;
            ub[67] = TABLE_TOP_Y;
        } else {
            u32[60] = 0;
            u32[61] = 0;
            u32[62] = this.solver.grab.vertex;
            u32[63] = 0;
            ub[64] = 1;
            ub[65] = 0;
            ub[66] = 1.5;
            ub[67] = 0;
        }

        this.device.queue.writeBuffer(this.renderUniformBuf, 0, this.uniformAB);

        const encoder = this.device.createCommandEncoder({
            label: "render_frame",
        });

        const indexCount = this.solver.mesh.surfaceFaceCount * 3;
        const p = this.pipelines;

        // Surface normals and the fixed-light shadow depend only on committed positions.
        if (this.renderedPositionVersion !== this.solver.positionVersion) {
            const cpass = encoder.beginComputePass({
                label: "surface_normals",
            });
            cpass.setPipeline(p.pFaceNormals);
            cpass.setBindGroup(0, this.bgFaceNormals);
            cpass.dispatchWorkgroups(this.wgFaces);

            cpass.setPipeline(p.pVertNormals);
            cpass.setBindGroup(0, this.bgVertNormals);
            cpass.dispatchWorkgroups(this.wgSurfVerts);
            cpass.end();

            const shadowPass = encoder.beginRenderPass({
                label: "shadow_pass",
                colorAttachments: [],
                depthStencilAttachment: {
                    view: this.shadowView,
                    depthClearValue: 1.0,
                    depthLoadOp: "clear",
                    depthStoreOp: "store",
                },
            });
            shadowPass.setPipeline(
                this.isThinShell ? p.pShadowDouble : p.pShadowBack,
            );
            shadowPass.setBindGroup(
                0,
                this.isThinShell ? this.bgShadowDouble : this.bgShadowBack,
            );
            shadowPass.setVertexBuffer(0, this.renderVertsBuf);
            shadowPass.setIndexBuffer(
                this.solver.surfaceFacesLocalBuf,
                "uint32",
            );
            shadowPass.drawIndexed(indexCount);

            // Solid static bodies (icosphere / tabletop) use back-face culling
            if (this.bodyMesh) {
                if (this.isThinShell) {
                    shadowPass.setPipeline(p.pShadowBack);
                    shadowPass.setBindGroup(0, this.bgShadowBack);
                }
                shadowPass.setVertexBuffer(0, this.bodyMesh.vertices);
                shadowPass.setIndexBuffer(this.bodyMesh.indices, "uint16");
                shadowPass.drawIndexed(
                    this.bodyMesh.count,
                    1,
                    0,
                    0,
                    this.bodyInstance,
                );
            }
            shadowPass.end();
            this.renderedPositionVersion = this.solver.positionVersion;
        }

        // Main 4x MSAA studio render pass
        const swapView = this.context.getCurrentTexture().createView();
        const mainPass = encoder.beginRenderPass({
            label: "main_pass",
            colorAttachments: [
                {
                    view: this.msaaView!,
                    resolveTarget: swapView,
                    clearValue: {
                        r: theme.bgSrgb[0],
                        g: theme.bgSrgb[1],
                        b: theme.bgSrgb[2],
                        a: 1.0,
                    },
                    loadOp: "clear",
                    storeOp: "discard",
                },
            ],
            depthStencilAttachment: {
                view: this.depthView!,
                depthClearValue: 1.0,
                depthLoadOp: "clear",
                depthStoreOp: "discard",
            },
        });

        mainPass.setPipeline(p.pGround);
        mainPass.setBindGroup(0, this.bgGround);
        mainPass.draw(6);

        // Primary simulated mesh (back-face culled for solid ball, double-sided for thin cloth)
        mainPass.setPipeline(
            this.isThinShell ? p.pSurfaceDouble : p.pSurfaceBack,
        );
        mainPass.setBindGroup(
            0,
            this.isThinShell ? this.bgSurfaceDouble : this.bgSurfaceBack,
        );
        mainPass.setVertexBuffer(0, this.renderVertsBuf);
        mainPass.setVertexBuffer(1, this.restVertsBuf);
        mainPass.setIndexBuffer(this.solver.surfaceFacesLocalBuf, "uint32");
        mainPass.drawIndexed(indexCount);

        // Closed static rigid bodies (rotating sphere / tabletop) always use back-face culling
        if (this.bodyMesh) {
            if (this.isThinShell) {
                mainPass.setPipeline(p.pSurfaceBack);
                mainPass.setBindGroup(0, this.bgSurfaceBack);
            }
            mainPass.setVertexBuffer(0, this.bodyMesh.vertices);
            mainPass.setVertexBuffer(1, this.bodyMesh.vertices);
            mainPass.setIndexBuffer(this.bodyMesh.indices, "uint16");
            mainPass.drawIndexed(
                this.bodyMesh.count,
                1,
                0,
                0,
                this.bodyInstance,
            );
        }

        if (
            this.solver.grab.active &&
            this.solver.grab.vertex < this.solver.mesh.vertexCount
        ) {
            mainPass.setPipeline(p.pTether);
            mainPass.setBindGroup(0, this.bgTether);
            mainPass.draw(2);
        }

        mainPass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    destroy(): void {
        this.bodyMesh?.vertices.destroy();
        this.bodyMesh?.indices.destroy();
        this.msaaTex?.destroy();
        this.depthTex?.destroy();
        this.shadowTex.destroy();
        this.normUniformBuf.destroy();
        this.faceNormalsBuf.destroy();
        this.renderVertsBuf.destroy();
        this.restVertsBuf.destroy();
        this.renderUniformBuf.destroy();
        this.context.unconfigure();
    }
}
