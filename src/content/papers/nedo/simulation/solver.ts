// Complete WebGPU NeDO Simulation Engine
// Supports:
// - Squishy Ball (volumetric Stable Neo-Hookean tetrahedra)
// - Cloth Sphere (3-layer woven cloth + rotating analytic sphere)
// - Manipulation (interactive T-shirt folding on an analytic tabletop)

import {
    float16BitsToFloat32,
    float32ToFloat16Bits,
    packDenseWeights,
    type WeightsAsset,
} from "./assets";
import {
    CLOTH_GROUND_SIDE,
    CLOTH_GROUND_THICKNESS,
    isShellScene,
    type SimScene,
    SPHERE_RADIUS,
    SPIN_DURATION,
    SPIN_START,
    sphereAngle,
} from "./scenes";
import {
    getSolverPipelines,
    type SimulationMesh,
    type SolverPipelines,
} from "./gpu-context";
import { orderSurfacePrimitives } from "./mesh";
import { CLUSTER_BYTES, PRIMITIVES_PER_CLUSTER } from "./shaders/collision";

export type DampingPreset = "off" | "minimal" | "low" | "medium" | "high";

export interface SimParams {
    youngModulus: number; // Pa (default 100_000)
    poissonRatio: number; // default 0.4
    density: number; // kg/m^3 (default 1000)
    friction: number; // default 0.6
    iterations: number; // default 5
    timestep: number; // default 1/300
    gravity: number; // default 9.81
    damping: DampingPreset; // default "low"
}

export interface SimDiagnostics {
    step: number;
    simTime: number;
    gradRms: number;
    vtPairs: number;
    eePairs: number;
    detections: number;
    invertedTets: number;
    lowestY: number;
    maxSpeed: number;
    vtOverflow: boolean;
    eeOverflow: boolean;
    logScale: [number, number, number];
}

export interface GrabState {
    active: boolean;
    vertex: number;
    stiffness: number;
    radius: number;
    target: [number, number, number];
}

export const DEFAULT_SIM_PARAMS: SimParams = {
    youngModulus: 100000.0,
    poissonRatio: 0.4,
    density: 1000.0,
    friction: 0.6,
    iterations: 5,
    timestep: 1.0 / 300.0,
    gravity: 9.81,
    damping: "low",
};

const PREDICTOR_CYCLES = 8;
const MAX_CONTACT_CONTRIBS = 262_144; // 4 MiB compact dynamic pool (vs 88 MiB static)

const INDIRECT_STRIDE = 16; // bytes (4 u32s per slot)
const SLOT_VT_PAIRS = 0 * INDIRECT_STRIDE;
const SLOT_EE_PAIRS = 1 * INDIRECT_STRIDE;
const SLOT_PRED_VERTS = 2 * INDIRECT_STRIDE;
const SLOT_PRED_VT = 3 * INDIRECT_STRIDE;
const SLOT_PRED_EE = 4 * INDIRECT_STRIDE;
const SLOT_QUERY_VT = 5 * INDIRECT_STRIDE;
const SLOT_QUERY_EE = 6 * INDIRECT_STRIDE;

const _u32Scratch = new Uint32Array(1);
const _f32Scratch = new Float32Array(_u32Scratch.buffer);

function orderedU32ToFloat(u: number): number {
    const mask = (u & 0x80000000) !== 0 ? 0x80000000 : 0xffffffff;
    _u32Scratch[0] = (u ^ mask) >>> 0;
    return _f32Scratch[0];
}

function makeBuffer(
    device: GPUDevice,
    size: number,
    usage: number,
    label: string,
    initialData?: ArrayBufferView,
): GPUBuffer {
    const alignedSize = Math.max(16, (size + 3) & ~3);
    const buf = device.createBuffer({ label, size: alignedSize, usage });
    if (initialData) {
        device.queue.writeBuffer(buf, 0, initialData);
    }
    return buf;
}

export class NedoSolver {
    private readonly maxVtPairs: number;
    private readonly maxEePairs: number;
    readonly device: GPUDevice;
    readonly mesh: SimulationMesh;
    readonly weights: WeightsAsset;
    readonly scene: SimScene;
    params: SimParams;
    grab: GrabState = {
        active: false,
        vertex: 0xffffffff,
        stiffness: 0,
        radius: 0.045,
        target: [0, 0.5, 0],
    };

    // Step state machine (allows chunked submission for 60 FPS UI/camera responsiveness)
    stepCount = 0;
    positionVersion = 0;
    private resetGeneration = 0;
    private phase: "idle" | "iterating" = "idle";
    private iterIndex = 0;
    private targetIterations = DEFAULT_SIM_PARAMS.iterations;
    private readbackPending = false;
    private latestDiag: SimDiagnostics;
    private readonly restMinY: number;

    // Public GPU buffers used by renderer
    readonly posBuf: GPUBuffer;
    readonly restPosBuf: GPUBuffer;
    readonly surfaceIdsBuf: GPUBuffer;
    readonly surfaceFacesLocalBuf: GPUBuffer;
    readonly surfVFaceRowPtrBuf: GPUBuffer;
    readonly surfVFaceIdsBuf: GPUBuffer;

    // Internal simulation GPU buffers
    private readonly uniformBuf: GPUBuffer;
    private readonly uniformAB = new ArrayBuffer(176);
    private readonly uniformU32 = new Uint32Array(this.uniformAB);
    private readonly uniformF32 = new Float32Array(this.uniformAB);
    private readonly grabTargetView = new Float32Array(
        this.uniformAB,
        32 * 4,
        3,
    );
    private readonly topoUniformBuf: GPUBuffer;
    private readonly scalarsBuf: GPUBuffer;
    private readonly scalarsReadBuf: GPUBuffer;
    private readonly posReadBuf: GPUBuffer;
    private readonly indirectBuf: GPUBuffer;
    private readonly predRefitIndirectBuf: GPUBuffer;

    private readonly velBuf: GPUBuffer;
    private readonly inertialBuf: GPUBuffer;
    private readonly candidateBuf: GPUBuffer;
    private readonly snapshotRefBuf: GPUBuffer;
    private readonly bodyContactBuf: GPUBuffer;
    private readonly displacementBuf: GPUBuffer;
    private readonly fractionsBuf: GPUBuffer;

    private readonly elementIndicesBuf: GPUBuffer;
    private readonly inverseRestBuf: GPUBuffer;
    private readonly elementWeightsBuf: GPUBuffer;
    private readonly vertexMassBuf: GPUBuffer;
    private readonly cornerGradBuf: GPUBuffer;
    private readonly elementRowPtrBuf: GPUBuffer;
    private readonly elementCornersBuf: GPUBuffer;
    private readonly contactHeadsBuf: GPUBuffer;
    private readonly gradBuf: GPUBuffer;

    private readonly facesGlobalBuf: GPUBuffer;
    private readonly edgesGlobalBuf: GPUBuffer;
    private readonly surfTopoU32Buf: GPUBuffer;
    private readonly clustersBuf: GPUBuffer;
    private readonly primitiveOrderBuf: GPUBuffer;
    private readonly wgRefit: number;
    private readonly vtVBuf: GPUBuffer;
    private readonly vtFBuf: GPUBuffer;
    private readonly ee0Buf: GPUBuffer;
    private readonly ee1Buf: GPUBuffer;

    private readonly weightsBuf: GPUBuffer;
    private readonly graphRowPtrBuf: GPUBuffer;
    private readonly graphSrcBuf: GPUBuffer;
    private readonly lastGradBuf: GPUBuffer;
    private readonly lastUpdateBuf: GPUBuffer;
    private readonly rmsPartialBuf: GPUBuffer;
    private readonly hiddenBuf: GPUBuffer;
    private readonly norm1Buf: GPUBuffer;
    private readonly meanBuf: GPUBuffer;
    private readonly dirBuf: GPUBuffer;
    private readonly poolPartialBuf: GPUBuffer;

    // Shared compiled compute pipelines
    private readonly pipelines: SolverPipelines;

    // Pre-built bind groups
    private readonly bgPrepareStep: GPUBindGroup;
    private readonly bgFinishStep: GPUBindGroup;
    private readonly bgDampVelocity: GPUBindGroup;
    private readonly bgElasticity: GPUBindGroup;
    private readonly bgMeasureStep: GPUBindGroup;
    private readonly bgContactVT: GPUBindGroup;
    private readonly bgContactEE: GPUBindGroup;
    private readonly bgGatherGrad: GPUBindGroup;
    private readonly bgVertexEnergy: GPUBindGroup;

    private readonly bgRefitPos: GPUBindGroup;
    private readonly bgRefitCand: GPUBindGroup;
    private readonly bgUpdatePairs: GPUBindGroup;
    private readonly bgEndPredictor: GPUBindGroup;
    private readonly bgQueryG0: GPUBindGroup;
    private readonly bgQueryEEG0: GPUBindGroup;
    private readonly bgQueryVTG1: GPUBindGroup;
    private readonly bgQueryEEG1: GPUBindGroup;

    private readonly bgDatPrepare: GPUBindGroup;
    private readonly bgDatPred: GPUBindGroup;
    private readonly bgDatApplyPrepare: GPUBindGroup;
    private readonly bgDatIter: GPUBindGroup;
    private readonly bgApplyPredictor: GPUBindGroup;
    private readonly bgDatPlanarVTFromPos: GPUBindGroup;
    private readonly bgDatPlanarEEFromPos: GPUBindGroup;
    private readonly bgDatPlanarVTFromCand: GPUBindGroup;
    private readonly bgDatPlanarEEFromCand: GPUBindGroup;

    private readonly bgRmsFinalize: GPUBindGroup;
    private readonly bgNnEncode: GPUBindGroup;
    private readonly bgNnCsrMean: GPUBindGroup;
    private readonly bgNnBlockHeads: GPUBindGroup;
    private readonly bgNnScale: GPUBindGroup;
    private readonly bgNnPropose: GPUBindGroup;

    private readonly allBuffers: GPUBuffer[] = [];
    private readonly numPoolGroups: number;
    private readonly wgVerts64: number;
    private readonly wgElastic64: number;
    private readonly wgTets64: number;
    private readonly wgNnEncode16: number;
    private readonly wgNnCsr4: number;
    private readonly sphereTurnBuf = new Float32Array(1);
    private lastSphereTurn = 0;

    static async create(
        device: GPUDevice,
        mesh: SimulationMesh,
        weights: WeightsAsset,
        params: Partial<SimParams> = {},
    ): Promise<NedoSolver> {
        const scene = mesh.scene;
        const useF16 = device.features.has("shader-f16");
        const pipelines = await getSolverPipelines(device, scene, useF16);
        return new NedoSolver(device, mesh, weights, scene, pipelines, params);
    }

    private constructor(
        device: GPUDevice,
        mesh: SimulationMesh,
        weights: WeightsAsset,
        scene: SimScene,
        pipelines: SolverPipelines,
        params: Partial<SimParams> = {},
    ) {
        this.device = device;
        this.mesh = mesh;
        this.weights = weights;
        this.scene = scene;
        this.pipelines = pipelines;
        const isShell = "shell" in mesh;
        this.params = { ...DEFAULT_SIM_PARAMS, ...params };

        // Pair caps scaled for mesh resolution (supports multi-folded shells up to 4K verts)
        this.maxVtPairs = isShell
            ? mesh.vertexCount > 3200
                ? 196_608
                : 131_072
            : 65_536;
        this.maxEePairs = isShell
            ? mesh.vertexCount > 3200
                ? 655_360
                : 524_288
            : 131_072;

        const N = mesh.vertexCount;
        const initialPositions = mesh.restPositions;
        let restMinY = Infinity;
        for (let i = 1; i < initialPositions.length; i += 3) {
            if (initialPositions[i] < restMinY) restMinY = initialPositions[i];
        }
        this.restMinY = restMinY;

        const elements = isShell
            ? mesh.shell
            : {
                  indices: mesh.tets,
                  inverseRest: mesh.tetDmInv,
                  weights: mesh.tetVolume,
                  rowPtr: mesh.vTetRowPtr,
                  corners: mesh.vTetCorner,
              };
        const elementCount = elements.indices.length / 4;
        this.wgElastic64 = Math.ceil(elementCount / 64);
        const T = mesh.tetCount;
        const F = mesh.surfaceFaceCount;
        const E = mesh.surfaceEdgeCount;
        const N_surf = mesh.surfaceVertexCount;
        this.numPoolGroups = Math.ceil(N / 16);
        this.wgVerts64 = Math.ceil(N / 64);
        this.wgTets64 = Math.ceil(T / 64);
        this.wgNnEncode16 = this.numPoolGroups;
        this.wgNnCsr4 = Math.ceil(N / 4);

        const initLogScale = Math.log(weights.initialScale);
        this.latestDiag = {
            step: 0,
            simTime: 0,
            gradRms: 0,
            vtPairs: 0,
            eePairs: 0,
            detections: 0,
            invertedTets: 0,
            lowestY: this.restMinY,
            maxSpeed: 0,
            vtOverflow: false,
            eeOverflow: false,
            logScale: [initLogScale, initLogScale, initLogScale],
        };

        const track = (b: GPUBuffer) => {
            this.allBuffers.push(b);
            return b;
        };

        const ST_RW =
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_DST |
            GPUBufferUsage.COPY_SRC;
        const ST_R = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

        // Uniform & scalar buffers
        this.uniformBuf = track(
            makeBuffer(
                device,
                176,
                GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                "simUniforms",
            ),
        );
        this.scalarsBuf = track(makeBuffer(device, 112, ST_RW, "simScalars"));
        this.scalarsReadBuf = track(
            makeBuffer(
                device,
                112,
                GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                "simScalarsRead",
            ),
        );
        this.posReadBuf = track(
            makeBuffer(
                device,
                N * 12,
                GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                "posRead",
            ),
        );
        this.indirectBuf = track(
            makeBuffer(
                device,
                7 * INDIRECT_STRIDE,
                GPUBufferUsage.STORAGE |
                    GPUBufferUsage.INDIRECT |
                    GPUBufferUsage.COPY_DST,
                "simIndirect",
            ),
        );
        this.predRefitIndirectBuf = track(
            makeBuffer(
                device,
                INDIRECT_STRIDE,
                GPUBufferUsage.STORAGE |
                    GPUBufferUsage.INDIRECT |
                    GPUBufferUsage.COPY_DST,
                "predRefitIndirect",
            ),
        );

        // State buffers
        this.restPosBuf = track(
            makeBuffer(device, N * 12, ST_R, "restPos", initialPositions),
        );
        this.posBuf = track(
            makeBuffer(device, N * 12, ST_RW, "pos", initialPositions),
        );
        this.velBuf = track(makeBuffer(device, N * 12, ST_RW, "vel"));
        this.inertialBuf = track(makeBuffer(device, N * 12, ST_RW, "inertial"));
        this.candidateBuf = track(
            makeBuffer(device, N * 12, ST_RW, "candidate", initialPositions),
        );
        this.snapshotRefBuf = track(
            makeBuffer(device, N * 12, ST_RW, "snapshotRef", initialPositions),
        );
        this.bodyContactBuf = track(
            makeBuffer(device, N * 24, ST_RW, "bodyContact"),
        );
        this.displacementBuf = track(
            makeBuffer(device, N * 12, ST_RW, "displacement"),
        );
        this.fractionsBuf = track(
            makeBuffer(device, N * 4, ST_RW, "fractions"),
        );

        // Elasticity & energy buffers
        this.elementIndicesBuf = track(
            makeBuffer(
                device,
                elements.indices.byteLength,
                ST_R,
                "elementIndices",
                elements.indices,
            ),
        );
        this.inverseRestBuf = track(
            makeBuffer(
                device,
                elements.inverseRest.byteLength,
                ST_R,
                "inverseRest",
                elements.inverseRest,
            ),
        );
        this.elementWeightsBuf = track(
            makeBuffer(
                device,
                elements.weights.byteLength,
                ST_R,
                "elementWeights",
                elements.weights,
            ),
        );
        this.vertexMassBuf = track(
            makeBuffer(device, N * 4, ST_R, "vertexMass", mesh.vertexMass),
        );
        this.cornerGradBuf = track(
            makeBuffer(device, elementCount * 48, ST_RW, "cornerGrad"),
        );
        this.elementRowPtrBuf = track(
            makeBuffer(
                device,
                (N + 1) * 4,
                ST_R,
                "vElemRowPtr",
                elements.rowPtr,
            ),
        );
        this.elementCornersBuf = track(
            makeBuffer(
                device,
                elements.corners.byteLength,
                ST_R,
                "elementCorners",
                elements.corners,
            ),
        );
        this.contactHeadsBuf = track(
            makeBuffer(device, N * 4, ST_R, "contactHeads"),
        );
        // Dynamic pool for active contact contributions (4 MiB vs 88 MiB static)
        const contactContributions = track(
            makeBuffer(
                device,
                MAX_CONTACT_CONTRIBS * 16,
                GPUBufferUsage.STORAGE,
                "contactContributions",
            ),
        );
        this.gradBuf = track(makeBuffer(device, N * 12, ST_RW, "grad"));

        // Surface render & collision topology buffers
        this.surfaceIdsBuf = track(
            makeBuffer(device, N_surf * 4, ST_R, "surfaceIds", mesh.surfaceIds),
        );
        this.surfaceFacesLocalBuf = track(
            makeBuffer(
                device,
                F * 12,
                ST_R | GPUBufferUsage.INDEX,
                "surfaceFacesLocal",
                mesh.surfaceFacesLocal,
            ),
        );
        this.surfVFaceRowPtrBuf = track(
            makeBuffer(
                device,
                (N_surf + 1) * 4,
                ST_R,
                "surfVFaceRowPtr",
                mesh.surfVFaceRowPtr,
            ),
        );
        this.surfVFaceIdsBuf = track(
            makeBuffer(device, F * 12, ST_R, "surfVFaceIds", mesh.surfVFaceIds),
        );
        this.facesGlobalBuf = track(
            makeBuffer(
                device,
                F * 12,
                ST_R,
                "facesGlobal",
                mesh.surfaceFacesGlobal,
            ),
        );
        this.edgesGlobalBuf = track(
            makeBuffer(
                device,
                E * 8,
                ST_R,
                "edgesGlobal",
                mesh.surfaceEdgesGlobal,
            ),
        );

        // Pack all surface topology u32 arrays into one combined buffer so query shaders use <= 8 storage buffers
        const surfIdsOff = 0;
        const facesLocalOff = surfIdsOff + mesh.surfaceIds.length;
        const edgesLocalOff = facesLocalOff + mesh.surfaceFacesLocal.length;
        const surfAdjRowPtrOff = edgesLocalOff + mesh.surfaceEdgesLocal.length;
        const surfAdjNeighborsOff =
            surfAdjRowPtrOff + mesh.surfAdjRowPtr.length;
        const edgeOppsLocalOff =
            surfAdjNeighborsOff + mesh.surfAdjNeighbors.length;
        const totalTopoU32 = edgeOppsLocalOff + mesh.edgeOppsLocal.length;
        const packedTopo = new Uint32Array(totalTopoU32);
        packedTopo.set(mesh.surfaceIds, surfIdsOff);
        packedTopo.set(mesh.surfaceFacesLocal, facesLocalOff);
        packedTopo.set(mesh.surfaceEdgesLocal, edgesLocalOff);
        packedTopo.set(mesh.surfAdjRowPtr, surfAdjRowPtrOff);
        packedTopo.set(mesh.surfAdjNeighbors, surfAdjNeighborsOff);
        packedTopo.set(mesh.edgeOppsLocal, edgeOppsLocalOff);
        this.surfTopoU32Buf = track(
            makeBuffer(
                device,
                totalTopoU32 * 4,
                ST_R,
                "surfTopoU32",
                packedTopo,
            ),
        );
        this.topoUniformBuf = track(
            makeBuffer(
                device,
                32,
                GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                "topoUniforms",
                new Uint32Array([
                    surfIdsOff,
                    facesLocalOff,
                    edgesLocalOff,
                    surfAdjRowPtrOff,
                    surfAdjNeighborsOff,
                    edgeOppsLocalOff,
                    0,
                    0,
                ]),
            ),
        );

        const clusterCount =
            Math.ceil(F / PRIMITIVES_PER_CLUSTER) +
            Math.ceil(E / PRIMITIVES_PER_CLUSTER);
        this.wgRefit = Math.max(this.wgVerts64, clusterCount);
        const order = new Uint32Array(F + E + N_surf);
        order.set(
            orderSurfacePrimitives(
                initialPositions,
                mesh.surfaceFacesGlobal,
                3,
            ),
        );
        order.set(
            orderSurfacePrimitives(
                initialPositions,
                mesh.surfaceEdgesGlobal,
                2,
            ),
            F,
        );
        order.set(
            orderSurfacePrimitives(initialPositions, mesh.surfaceIds, 1),
            F + E,
        );
        this.primitiveOrderBuf = track(
            makeBuffer(device, order.byteLength, ST_R, "primitiveOrder", order),
        );
        this.clustersBuf = track(
            makeBuffer(
                device,
                clusterCount * CLUSTER_BYTES,
                ST_RW,
                "collisionClusters",
            ),
        );
        this.vtVBuf = track(
            makeBuffer(device, this.maxVtPairs * 4, ST_RW, "vtV"),
        );
        this.vtFBuf = track(
            makeBuffer(device, this.maxVtPairs * 4, ST_RW, "vtF"),
        );
        this.ee0Buf = track(
            makeBuffer(device, this.maxEePairs * 4, ST_RW, "ee0"),
        );
        this.ee1Buf = track(
            makeBuffer(device, this.maxEePairs * 4, ST_RW, "ee1"),
        );

        // Upload NN weights in native precision without requiring ES2025 Float16Array.
        const useF16 = device.features.has("shader-f16");
        let networkWeights: Float32Array | Uint16Array = weights.weights;
        if (!weights.isF16) {
            const packed = packDenseWeights(networkWeights as Float32Array);
            networkWeights = useF16 ? float32ToFloat16Bits(packed) : packed;
        } else if (!useF16) {
            networkWeights = float16BitsToFloat32(
                networkWeights as Uint16Array,
            );
        }
        const activationBytes = N * 96 * (useF16 ? 2 : 4);

        this.weightsBuf = track(
            makeBuffer(
                device,
                networkWeights.byteLength,
                ST_R,
                "nnWeights",
                networkWeights,
            ),
        );
        this.graphRowPtrBuf = track(
            makeBuffer(
                device,
                (N + 1) * 4,
                ST_R,
                "graphRowPtr",
                mesh.graphRowPtr,
            ),
        );
        this.graphSrcBuf = track(
            makeBuffer(
                device,
                mesh.graphSrc.byteLength,
                ST_R,
                "graphSrc",
                mesh.graphSrc,
            ),
        );
        this.lastGradBuf = track(makeBuffer(device, N * 12, ST_RW, "lastGrad"));
        this.lastUpdateBuf = track(
            makeBuffer(device, N * 12, ST_RW, "lastUpdate"),
        );
        this.rmsPartialBuf = track(
            makeBuffer(device, this.wgVerts64 * 8, ST_RW, "rmsPartial"),
        );
        this.hiddenBuf = track(
            makeBuffer(device, activationBytes, ST_RW, "nnHidden"),
        );
        this.norm1Buf = track(
            makeBuffer(device, activationBytes, ST_RW, "nnNorm1"),
        );
        this.meanBuf = track(
            makeBuffer(device, activationBytes, ST_RW, "nnMean"),
        );
        this.dirBuf = track(makeBuffer(device, N * 12, ST_RW, "nnDir"));
        this.poolPartialBuf = track(
            makeBuffer(
                device,
                this.numPoolGroups * 96 * 4,
                ST_RW,
                "nnPoolPartial",
            ),
        );

        const p = this.pipelines;
        const bg = (
            pipeline: GPUComputePipeline,
            groupIdx: number,
            entries: Array<[number, GPUBuffer]>,
        ) =>
            device.createBindGroup({
                layout: pipeline.getBindGroupLayout(groupIdx),
                entries: entries.map(([binding, buffer]) => ({
                    binding,
                    resource: { buffer },
                })),
            });

        this.bgPrepareStep = bg(p.pPrepareStep, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.posBuf],
            [3, this.velBuf],
            [4, this.inertialBuf],
            [6, this.bodyContactBuf],
        ]);
        this.bgFinishStep = bg(p.pFinishStep, 0, [
            [0, this.uniformBuf],
            [2, this.posBuf],
            [3, this.velBuf],
            [5, this.candidateBuf],
            [7, this.displacementBuf],
        ]);
        this.bgDampVelocity = bg(p.pDampVelocity, 0, [
            [0, this.uniformBuf],
            [1, this.displacementBuf],
            [2, this.graphRowPtrBuf],
            [3, this.graphSrcBuf],
            [4, this.velBuf],
        ]);
        this.bgElasticity = bg(p.pElasticity, 0, [
            [0, this.uniformBuf],
            [1, this.candidateBuf],
            [2, this.elementIndicesBuf],
            [3, this.inverseRestBuf],
            [4, this.elementWeightsBuf],
            [5, this.cornerGradBuf],
            [6, this.scalarsBuf],
        ]);
        const measureEntries: Array<[number, GPUBuffer]> = [
            [0, this.uniformBuf],
            [1, this.posBuf],
            [2, this.scalarsBuf],
            [3, this.velBuf],
        ];
        if (!isShell) {
            measureEntries.push(
                [4, this.elementIndicesBuf],
                [5, this.inverseRestBuf],
            );
        }
        this.bgMeasureStep = bg(p.pMeasureStep, 0, measureEntries);

        this.bgContactVT = bg(p.pContactVT, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.candidateBuf],
            [3, this.posBuf],
            [4, this.facesGlobalBuf],
            [5, this.vtVBuf],
            [6, this.vtFBuf],
            [7, this.contactHeadsBuf],
            [8, contactContributions],
        ]);
        this.bgContactEE = bg(p.pContactEE, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.candidateBuf],
            [3, this.posBuf],
            [4, this.edgesGlobalBuf],
            [5, this.ee0Buf],
            [6, this.ee1Buf],
            [7, this.contactHeadsBuf],
            [8, contactContributions],
        ]);
        this.bgGatherGrad = bg(p.pGatherGrad, 0, [
            [0, this.uniformBuf],
            [1, this.cornerGradBuf],
            [2, this.elementRowPtrBuf],
            [3, this.elementCornersBuf],
            [4, this.contactHeadsBuf],
            [5, this.gradBuf],
            [6, contactContributions],
        ]);
        this.bgVertexEnergy = bg(p.pVertexEnergy, 0, [
            [0, this.uniformBuf],
            [1, this.candidateBuf],
            [2, this.inertialBuf],
            [3, this.posBuf],
            [4, this.restPosBuf],
            [5, this.vertexMassBuf],
            [6, this.bodyContactBuf],
            [7, this.gradBuf],
            [8, this.rmsPartialBuf],
        ]);

        const refitGroup = (positions: GPUBuffer) =>
            bg(p.pRefit, 0, [
                [0, this.uniformBuf],
                [1, this.scalarsBuf],
                [2, positions],
                [3, this.snapshotRefBuf],
                [4, this.facesGlobalBuf],
                [5, this.edgesGlobalBuf],
                [6, this.primitiveOrderBuf],
                [7, this.clustersBuf],
                [8, this.indirectBuf],
            ]);
        this.bgRefitPos = refitGroup(this.posBuf);
        this.bgRefitCand = refitGroup(this.candidateBuf);
        this.bgUpdatePairs = bg(p.pUpdatePairs, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.indirectBuf],
            [3, this.predRefitIndirectBuf],
        ]);
        this.bgEndPredictor = bg(p.pEndPredictor, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.indirectBuf],
            [3, this.predRefitIndirectBuf],
        ]);
        this.bgQueryG0 = bg(p.pQueryVT, 0, [
            [0, this.uniformBuf],
            [1, this.topoUniformBuf],
            [2, this.scalarsBuf],
            [3, this.snapshotRefBuf],
            [4, this.restPosBuf],
            [5, this.surfTopoU32Buf],
            [6, this.clustersBuf],
            [7, this.primitiveOrderBuf],
        ]);
        this.bgQueryEEG0 = bg(p.pQueryEE, 0, [
            [0, this.uniformBuf],
            [1, this.topoUniformBuf],
            [2, this.scalarsBuf],
            [3, this.snapshotRefBuf],
            [4, this.restPosBuf],
            [5, this.surfTopoU32Buf],
            [6, this.clustersBuf],
            [7, this.primitiveOrderBuf],
        ]);
        this.bgQueryVTG1 = bg(p.pQueryVT, 1, [
            [0, this.vtVBuf],
            [1, this.vtFBuf],
        ]);
        this.bgQueryEEG1 = bg(p.pQueryEE, 1, [
            [0, this.ee0Buf],
            [1, this.ee1Buf],
        ]);

        this.bgDatPrepare = bg(p.pDatInit, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [3, this.posBuf],
            [4, this.inertialBuf],
            [5, this.displacementBuf],
            [6, this.fractionsBuf],
        ]);
        this.bgDatPred = bg(p.pDatInitPred, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [3, this.candidateBuf],
            [4, this.inertialBuf],
            [5, this.displacementBuf],
            [6, this.fractionsBuf],
        ]);
        const projectionBindings: [number, GPUBuffer][] = [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.snapshotRefBuf],
            [5, this.displacementBuf],
            [6, this.fractionsBuf],
            [7, this.candidateBuf],
        ];
        this.bgDatApplyPrepare = bg(p.pDatApply, 0, [
            ...projectionBindings,
            [3, this.posBuf],
        ]);
        this.bgApplyPredictor = bg(p.pApplyPredictor, 0, projectionBindings);
        this.bgDatIter = bg(p.pCommitIteration, 0, [
            ...projectionBindings,
            [8, this.gradBuf],
            [9, this.lastGradBuf],
            [10, this.lastUpdateBuf],
        ]);

        this.bgDatPlanarVTFromPos = bg(p.pDatTruncVT, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.posBuf],
            [3, this.displacementBuf],
            [4, this.facesGlobalBuf],
            [5, this.vtVBuf],
            [6, this.vtFBuf],
            [7, this.fractionsBuf],
        ]);
        this.bgDatPlanarEEFromPos = bg(p.pDatTruncEE, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.posBuf],
            [3, this.displacementBuf],
            [4, this.edgesGlobalBuf],
            [5, this.ee0Buf],
            [6, this.ee1Buf],
            [7, this.fractionsBuf],
        ]);
        this.bgDatPlanarVTFromCand = bg(p.pDatTruncVT, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.candidateBuf],
            [3, this.displacementBuf],
            [4, this.facesGlobalBuf],
            [5, this.vtVBuf],
            [6, this.vtFBuf],
            [7, this.fractionsBuf],
        ]);
        this.bgDatPlanarEEFromCand = bg(p.pDatTruncEE, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.candidateBuf],
            [3, this.displacementBuf],
            [4, this.edgesGlobalBuf],
            [5, this.ee0Buf],
            [6, this.ee1Buf],
            [7, this.fractionsBuf],
        ]);

        this.bgRmsFinalize = bg(p.pRmsFinalize, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [3, this.rmsPartialBuf],
        ]);
        this.bgNnEncode = bg(p.pNnEncode, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.weightsBuf],
            [3, this.gradBuf],
            [4, this.lastGradBuf],
            [5, this.lastUpdateBuf],
            [6, this.hiddenBuf],
            [7, this.norm1Buf],
        ]);
        this.bgNnCsrMean = bg(p.pNnCsrMean, 0, [
            [0, this.uniformBuf],
            [1, this.norm1Buf],
            [2, this.graphRowPtrBuf],
            [3, this.graphSrcBuf],
            [4, this.meanBuf],
        ]);
        this.bgNnBlockHeads = bg(p.pNnBlockHeads, 0, [
            [0, this.uniformBuf],
            [1, this.weightsBuf],
            [2, this.hiddenBuf],
            [3, this.meanBuf],
            [4, this.dirBuf],
            [5, this.poolPartialBuf],
        ]);
        this.bgNnScale = bg(p.pNnScale, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.weightsBuf],
            [3, this.poolPartialBuf],
        ]);
        this.bgNnPropose = bg(p.pNnPropose, 0, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.dirBuf],
            [3, this.displacementBuf],
            [4, this.fractionsBuf],
        ]);

        this.uploadUniforms();
        this.reset();
    }

    uploadUniforms(): void {
        const p = this.params;
        const m = this.mesh;
        const muLin = p.youngModulus / (2.0 * (1.0 + p.poissonRatio));
        const lamLin =
            (p.youngModulus * p.poissonRatio) /
            ((1.0 + p.poissonRatio) * (1.0 - 2.0 * p.poissonRatio));
        const isShell = isShellScene(this.scene);
        const manip = this.scene === "manipulation";
        const mu = manip ? 25 : isShell ? 20 : muLin;
        const lam = manip ? 65 : isShell ? 60 : lamLin + muLin;
        const alpha = 1.0 + mu / lam;

        const dt = p.timestep;
        const queryRadius = manip
            ? m.vertexCount > 2500
                ? 0.01
                : 0.012
            : isShell
              ? 0.02
              : 0.005;
        const datGamma = manip ? 0.75 : 0.85;
        const datRadius = 0.5 * datGamma * queryRadius;
        const contactScale = this.weights.contactScale;

        const u32 = this.uniformU32;
        const f32 = this.uniformF32;

        u32[0] = m.vertexCount;
        u32[1] = m.tetCount;
        u32[2] = m.surfaceVertexCount;
        u32[3] = m.surfaceFaceCount;

        u32[4] = m.surfaceEdgeCount;
        u32[5] = this.maxVtPairs;
        u32[6] = this.maxEePairs;
        u32[7] = this.numPoolGroups;

        f32[8] = dt;
        f32[9] = 1.0 / (dt * dt);
        f32[10] = p.gravity;
        f32[11] = mu;

        f32[12] = lam;
        f32[13] = alpha;
        f32[14] = manip ? 0.005 : 0.002; // body_contact_radius
        f32[15] = 1000 * contactScale; // body_contact_stiffness

        f32[16] = 0.002; // cloth_contact_radius
        f32[17] = (manip ? 400 : 1000) * contactScale; // cloth_contact_stiffness
        f32[18] = manip ? 0.5 : p.friction;
        f32[19] = 0.01 * dt; // friction_smoothing_velocity * dt

        f32[20] = queryRadius;
        f32[21] = isShell ? 0 : 0.0025; // collision_rest_exclusion_radius
        f32[22] = datGamma;
        f32[23] = datRadius;

        f32[24] = 1.0e-5; // edge_parallel_epsilon
        f32[25] = isShell ? CLOTH_GROUND_SIDE / 2 : 1.5;
        f32[26] = isShell ? CLOTH_GROUND_THICKNESS / 2 : 0.25;
        f32[27] = f32[25];

        u32[28] = this.grab.active ? this.grab.vertex : 0xffffffff;
        f32[29] = this.grab.active ? this.grab.stiffness : 0.0;
        f32[30] = this.grab.radius;
        f32[31] = this.scene === "cloth" ? SPHERE_RADIUS : 0;

        f32[32] = this.grab.target[0];
        f32[33] = this.grab.target[1];
        f32[34] = this.grab.target[2];
        f32[35] = this.lastSphereTurn;

        u32[36] = MAX_CONTACT_CONTRIBS;
        u32[37] = this.wgRefit;
        f32[38] = manip ? 0.85 : p.friction;
        u32[39] = manip ? 1 : 2;

        // Smooth five-level damping presets:
        // [40] variational IP mass damping (s^-1) -> smooth exponential decay of bounces
        // [41] 1-ring relative velocity damping   -> suppresses elastic mesh oscillation
        // [42] micro-settling speed threshold     -> kept low (4.5-7.5 cm/s) so visible
        //                                            motion never freezes abruptly
        // [43] micro-settling retention near v=0  -> quadratic onset crushes resting jitter
        if (p.damping === "off") {
            f32[40] = 0.0;
            f32[41] = 0.0;
            f32[42] = 0.0;
            f32[43] = 1.0;
        } else if (p.damping === "minimal") {
            f32[40] = 0.4;
            f32[41] = isShell ? 0.025 : 0.04;
            f32[42] = isShell ? 0.045 : 0.055;
            f32[43] = isShell ? 0.84 : 0.78;
        } else if (p.damping === "medium") {
            f32[40] = 1.8;
            f32[41] = isShell ? 0.08 : 0.12;
            f32[42] = isShell ? 0.055 : 0.07;
            f32[43] = isShell ? 0.72 : 0.62;
        } else if (p.damping === "high") {
            f32[40] = 3.2;
            f32[41] = isShell ? 0.12 : 0.18;
            f32[42] = isShell ? 0.06 : 0.075;
            f32[43] = isShell ? 0.65 : 0.55;
        } else {
            // "low" (default): lively silicone bounce, natural slowdown, calm at rest
            f32[40] = 0.9;
            f32[41] = isShell ? 0.045 : 0.075;
            f32[42] = isShell ? 0.05 : 0.065;
            f32[43] = isShell ? 0.78 : 0.7;
        }

        this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformAB);
    }

    /** Fast partial upload of grab target xyz (12 bytes at offset 128). */
    setGrabTarget(x: number, y: number, z: number): void {
        this.grab.target[0] = x;
        this.grab.target[1] = y;
        this.grab.target[2] = z;
        this.grabTargetView[0] = x;
        this.grabTargetView[1] = y;
        this.grabTargetView[2] = z;
        this.device.queue.writeBuffer(
            this.uniformBuf,
            128,
            this.grabTargetView,
        );
    }

    reset(): void {
        this.positionVersion++;
        this.resetGeneration++;
        this.stepCount = 0;
        this.phase = "idle";
        this.iterIndex = 0;
        if (this.lastSphereTurn !== 0) {
            this.lastSphereTurn = 0;
            this.sphereTurnBuf[0] = 0;
            this.device.queue.writeBuffer(
                this.uniformBuf,
                140,
                this.sphereTurnBuf,
            );
        }

        const q = this.device.queue;
        const N = this.mesh.vertexCount;
        const zerosN3 = new Float32Array(N * 3);
        const initial = this.mesh.restPositions;
        q.writeBuffer(this.posBuf, 0, initial);
        q.writeBuffer(this.candidateBuf, 0, initial);
        q.writeBuffer(this.snapshotRefBuf, 0, initial);
        q.writeBuffer(this.velBuf, 0, zerosN3);
        q.writeBuffer(this.lastGradBuf, 0, zerosN3);
        q.writeBuffer(this.lastUpdateBuf, 0, zerosN3);
        q.writeBuffer(this.contactHeadsBuf, 0, zerosN3.subarray(0, N));

        const initLogScale = Math.log(this.weights.initialScale);
        const sBuf = new ArrayBuffer(112);
        const sf = new Float32Array(sBuf);
        const su = new Uint32Array(sBuf);
        sf[4] = initLogScale;
        sf[5] = initLogScale;
        sf[6] = initLogScale;
        sf[8] = initLogScale;
        sf[9] = initLogScale;
        sf[10] = initLogScale;
        sf[21] = this.restMinY;
        su[21] ^= this.restMinY < 0 ? 0xffffffff : 0x80000000;
        q.writeBuffer(this.scalarsBuf, 0, sBuf);

        this.latestDiag = {
            step: 0,
            simTime: 0,
            gradRms: 0,
            vtPairs: 0,
            eePairs: 0,
            detections: 0,
            invertedTets: 0,
            lowestY: this.restMinY,
            maxSpeed: 0,
            vtOverflow: false,
            eeOverflow: false,
            logScale: [initLogScale, initLogScale, initLogScale],
        };
    }

    get diagnostics(): SimDiagnostics {
        return this.latestDiag;
    }

    get isMidStep(): boolean {
        return this.phase === "iterating";
    }

    get remainingIterations(): number {
        return this.isMidStep
            ? this.targetIterations - this.iterIndex
            : Math.max(1, Math.round(this.params.iterations));
    }

    /** True when the Cloth Sphere spin uniform changes per timestep. */
    get needsPerStepUniform(): boolean {
        if (this.scene !== "cloth") return false;
        const t = this.stepCount * this.params.timestep;
        const dt = this.params.timestep;
        return t + dt >= SPIN_START && t <= SPIN_START + SPIN_DURATION + dt;
    }

    private encodeDetect(
        pass: GPUComputePassEncoder,
        from: "pos" | "cand",
        endPredictor = false,
    ): void {
        const p = this.pipelines;
        pass.setPipeline(p.pRefit);
        pass.setBindGroup(
            0,
            from === "pos" ? this.bgRefitPos : this.bgRefitCand,
        );
        if (endPredictor) {
            pass.dispatchWorkgroupsIndirect(this.predRefitIndirectBuf, 0);
        } else {
            pass.dispatchWorkgroups(this.wgRefit);
        }

        pass.setPipeline(p.pQueryVT);
        pass.setBindGroup(0, this.bgQueryG0);
        pass.setBindGroup(1, this.bgQueryVTG1);
        pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_QUERY_VT);

        pass.setPipeline(p.pQueryEE);
        pass.setBindGroup(0, this.bgQueryEEG0);
        pass.setBindGroup(1, this.bgQueryEEG1);
        pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_QUERY_EE);

        pass.setPipeline(endPredictor ? p.pEndPredictor : p.pUpdatePairs);
        pass.setBindGroup(
            0,
            endPredictor ? this.bgEndPredictor : this.bgUpdatePairs,
        );
        pass.dispatchWorkgroups(1);
    }

    private encodeGradient(pass: GPUComputePassEncoder): void {
        const p = this.pipelines;
        const ind = this.indirectBuf;
        // 1. Material gradient at each element corner (also resets contribCount = 0).
        pass.setPipeline(p.pElasticity);
        pass.setBindGroup(0, this.bgElasticity);
        pass.dispatchWorkgroups(this.wgElastic64);

        // 2. Record active VT and directed EE contributions compactly.
        pass.setPipeline(p.pContactVT);
        pass.setBindGroup(0, this.bgContactVT);
        pass.dispatchWorkgroupsIndirect(ind, SLOT_VT_PAIRS);

        pass.setPipeline(p.pContactEE);
        pass.setBindGroup(0, this.bgContactEE);
        pass.dispatchWorkgroupsIndirect(ind, SLOT_EE_PAIRS);

        // 3. Gather material and contact gradients, clearing each vertex's list head.
        pass.setPipeline(p.pGatherGrad);
        pass.setBindGroup(0, this.bgGatherGrad);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 4. Add inertia + gravity + body contact/friction + optional grab force -> grad + partial RMS
        pass.setPipeline(p.pVertexEnergy);
        pass.setBindGroup(0, this.bgVertexEnergy);
        pass.dispatchWorkgroups(this.wgVerts64);
    }

    private encodeGradientRms(pass: GPUComputePassEncoder): void {
        pass.setPipeline(this.pipelines.pRmsFinalize);
        pass.setBindGroup(0, this.bgRmsFinalize);
        pass.dispatchWorkgroups(1);
    }

    private encodeOneNeDOIteration(pass: GPUComputePassEncoder): void {
        const p = this.pipelines;
        const ind = this.indirectBuf;
        this.encodeGradientRms(pass);

        // 2. Fused 9D Features + Input Encoder + LayerNorm1
        pass.setPipeline(p.pNnEncode);
        pass.setBindGroup(0, this.bgNnEncode);
        pass.dispatchWorkgroups(this.wgNnEncode16);

        // 3. Coalesced CSR neighbor mean aggregation
        pass.setPipeline(p.pNnCsrMean);
        pass.setBindGroup(0, this.bgNnCsrMean);
        pass.dispatchWorkgroups(this.wgNnCsr4);

        // 4. Mega-fused Projection + Norm2 + MLP(96->384->GELU->96) + OutNorm + PoolSum + DirHead
        pass.setPipeline(p.pNnBlockHeads);
        pass.setBindGroup(0, this.bgNnBlockHeads);
        pass.dispatchWorkgroups(this.wgNnEncode16);

        // 5. Global Scale Head -> newLogScale
        pass.setPipeline(p.pNnScale);
        pass.setBindGroup(0, this.bgNnScale);
        pass.dispatchWorkgroups(1);

        // 6. Propose update & init DAT
        pass.setPipeline(p.pNnPropose);
        pass.setBindGroup(0, this.bgNnPropose);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 7. Truncate the proposal, update the candidate, and commit history.
        pass.setPipeline(p.pDatTruncVT);
        pass.setBindGroup(0, this.bgDatPlanarVTFromCand);
        pass.dispatchWorkgroupsIndirect(ind, SLOT_VT_PAIRS);

        pass.setPipeline(p.pDatTruncEE);
        pass.setBindGroup(0, this.bgDatPlanarEEFromCand);
        pass.dispatchWorkgroupsIndirect(ind, SLOT_EE_PAIRS);

        pass.setPipeline(p.pCommitIteration);
        pass.setBindGroup(0, this.bgDatIter);
        pass.dispatchWorkgroups(this.wgVerts64);
    }

    private encodePrepareStep(pass: GPUComputePassEncoder): void {
        const p = this.pipelines;
        if (this.scene === "cloth") {
            const dt = this.params.timestep;
            const delta = Math.fround(
                sphereAngle((this.stepCount + 1) * dt) -
                    sphereAngle(this.stepCount * dt),
            );
            if (delta !== this.lastSphereTurn) {
                this.lastSphereTurn = delta;
                this.sphereTurnBuf[0] = delta;
                this.device.queue.writeBuffer(
                    this.uniformBuf,
                    140,
                    this.sphereTurnBuf,
                );
            }
        }
        this.targetIterations = Math.max(1, Math.round(this.params.iterations));
        this.iterIndex = 0;

        pass.setPipeline(p.pPrepareStep);
        pass.setBindGroup(0, this.bgPrepareStep);
        pass.dispatchWorkgroups(this.wgVerts64);

        this.encodeDetect(pass, "pos");

        pass.setPipeline(p.pDatInit);
        pass.setBindGroup(0, this.bgDatPrepare);
        pass.dispatchWorkgroups(this.wgVerts64);

        pass.setPipeline(p.pDatTruncVT);
        pass.setBindGroup(0, this.bgDatPlanarVTFromPos);
        pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_VT_PAIRS);

        pass.setPipeline(p.pDatTruncEE);
        pass.setBindGroup(0, this.bgDatPlanarEEFromPos);
        pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_EE_PAIRS);

        pass.setPipeline(p.pDatApply);
        pass.setBindGroup(0, this.bgDatApplyPrepare);
        pass.dispatchWorkgroups(this.wgVerts64);

        this.encodeDetect(pass, "cand");

        // Up to 8 predictor DAT cycles; inactive cycles launch 0 workgroups via indirect slots
        for (let c = 0; c < PREDICTOR_CYCLES; c++) {
            pass.setPipeline(p.pDatInitPred);
            pass.setBindGroup(0, this.bgDatPred);
            pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_PRED_VERTS);

            pass.setPipeline(p.pDatTruncVT);
            pass.setBindGroup(0, this.bgDatPlanarVTFromCand);
            pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_PRED_VT);

            pass.setPipeline(p.pDatTruncEE);
            pass.setBindGroup(0, this.bgDatPlanarEEFromCand);
            pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_PRED_EE);

            pass.setPipeline(p.pApplyPredictor);
            pass.setBindGroup(0, this.bgApplyPredictor);
            pass.dispatchWorkgroupsIndirect(this.indirectBuf, SLOT_PRED_VERTS);

            this.encodeDetect(pass, "cand", true);
        }

        this.encodeGradient(pass);
        this.phase = "iterating";
    }

    /**
     * Advance up to `maxIterations` NeDO iterations (across up to `maxSteps` timesteps)
     * in a single command buffer. Batches multiple timesteps on fast GPUs while still
     * allowing mid-step splitting on slower GPUs.
     */
    advanceSteps(
        maxIterations: number,
        maxSteps: number,
        requestDiagReadback = false,
    ): { stepsCompleted: number; iterationsRun: number } {
        const encoder = this.device.createCommandEncoder({
            label: "nedo_batch",
        });
        const pass = encoder.beginComputePass({ label: "nedo_compute" });

        let budget = Math.max(1, maxIterations);
        let stepsCompleted = 0;
        let iterationsRun = 0;
        const canSample = requestDiagReadback && !this.readbackPending;
        let didSample = false;

        while (budget > 0 && stepsCompleted < maxSteps) {
            if (this.phase === "idle") {
                this.encodePrepareStep(pass);
            }

            const remaining = this.targetIterations - this.iterIndex;
            const itersNow = Math.min(budget, remaining);
            const finishesStep =
                this.iterIndex + itersNow >= this.targetIterations;
            // Only sample diagnostics on the final step of the batch
            const willStopAfterStep =
                stepsCompleted + 1 >= maxSteps ||
                budget - itersNow <
                    Math.max(1, Math.round(this.params.iterations)) ||
                this.needsPerStepUniform;
            const sampleThisStep =
                canSample && finishesStep && willStopAfterStep;

            for (let k = 0; k < itersNow; k++) {
                this.encodeOneNeDOIteration(pass);
                this.iterIndex++;
                iterationsRun++;
                if (this.iterIndex < this.targetIterations || sampleThisStep) {
                    this.encodeDetect(pass, "cand");
                    this.encodeGradient(pass);
                }
            }
            budget -= itersNow;

            if (finishesStep) {
                if (sampleThisStep) {
                    this.encodeGradientRms(pass);
                }

                pass.setPipeline(this.pipelines.pFinishStep);
                pass.setBindGroup(0, this.bgFinishStep);
                pass.dispatchWorkgroups(this.wgVerts64);

                if (this.params.damping !== "off") {
                    pass.setPipeline(this.pipelines.pDampVelocity);
                    pass.setBindGroup(0, this.bgDampVelocity);
                    pass.dispatchWorkgroups(this.wgVerts64);
                }

                if (sampleThisStep) {
                    pass.setPipeline(this.pipelines.pMeasureStep);
                    pass.setBindGroup(0, this.bgMeasureStep);
                    pass.dispatchWorkgroups(
                        Math.max(this.wgTets64, this.wgVerts64),
                    );
                    didSample = true;
                }

                this.stepCount++;
                this.positionVersion++;
                this.phase = "idle";
                this.iterIndex = 0;
                stepsCompleted++;

                // Stop batching if the next step needs a per-step uniform update or
                // doesn't fit cleanly in the remaining iteration budget.
                if (
                    this.needsPerStepUniform ||
                    budget < Math.max(1, Math.round(this.params.iterations))
                ) {
                    break;
                }
            }
        }

        pass.end();

        if (didSample) {
            encoder.copyBufferToBuffer(
                this.scalarsBuf,
                0,
                this.scalarsReadBuf,
                0,
                112,
            );
        }

        this.device.queue.submit([encoder.finish()]);

        if (didSample) {
            this.readbackPending = true;
            const generation = this.resetGeneration;
            const snapStep = this.stepCount;
            const snapTime = snapStep * this.params.timestep;
            this.scalarsReadBuf
                .mapAsync(GPUMapMode.READ)
                .then(() => {
                    if (generation !== this.resetGeneration) {
                        this.scalarsReadBuf.unmap();
                        this.readbackPending = false;
                        return;
                    }
                    const mapped = this.scalarsReadBuf.getMappedRange();
                    const f32 = new Float32Array(mapped);
                    const u32 = new Uint32Array(mapped);
                    this.latestDiag = {
                        step: snapStep,
                        simTime: snapTime,
                        gradRms: f32[1],
                        vtPairs: u32[12],
                        eePairs: u32[13],
                        detections: u32[23],
                        invertedTets: u32[20],
                        lowestY: orderedU32ToFloat(u32[21]),
                        maxSpeed: Math.sqrt(Math.max(0, f32[22])),
                        vtOverflow: u32[24] !== 0,
                        eeOverflow: u32[25] !== 0,
                        logScale: [f32[4], f32[5], f32[6]],
                    };
                    this.scalarsReadBuf.unmap();
                    this.readbackPending = false;
                })
                .catch(() => {
                    this.readbackPending = false;
                });
        }

        return { stepsCompleted, iterationsRun };
    }

    /** Read current committed positions back to CPU (used for interactive raycast picking). */
    async readPositions(): Promise<Float32Array> {
        const N = this.mesh.vertexCount;
        const encoder = this.device.createCommandEncoder({ label: "read_pos" });
        encoder.copyBufferToBuffer(this.posBuf, 0, this.posReadBuf, 0, N * 12);
        this.device.queue.submit([encoder.finish()]);
        await this.posReadBuf.mapAsync(GPUMapMode.READ);
        const out = new Float32Array(this.posReadBuf.getMappedRange()).slice();
        this.posReadBuf.unmap();
        return out;
    }

    destroy(): void {
        for (const buf of this.allBuffers) {
            buf.destroy();
        }
    }
}
