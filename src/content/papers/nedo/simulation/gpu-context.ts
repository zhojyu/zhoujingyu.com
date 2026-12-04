// Shared WebGPU device, async pipeline caches, and in-memory asset caches.
// Keeps tab switches near-instant by reusing the GPUDevice, compiled WGSL
// pipelines, 9D weights, and built scene meshes across tabs.

import { loadMeshAsset, loadWeightsAsset, type WeightsAsset } from "./assets";
import { loadManipulation } from "./manipulation";
import { buildTetMesh, type BuiltTetMesh } from "./mesh";
import { isShellScene, type SimScene } from "./scenes";
import { buildLayeredCloth } from "./shell-mesh";
import {
    COLLISION_CONTROL_WGSL,
    QUERY_CONTACTS_WGSL,
    REFIT_WGSL,
} from "./shaders/collision";
import { DAT_INIT_APPLY_WGSL, DAT_PLANAR_WGSL } from "./shaders/dat";
import {
    FREE_RMS_WGSL,
    NN_BLOCK_HEADS_WGSL,
    NN_CSR_MEAN_WGSL,
    NN_ENCODE_NORM1_WGSL,
    NN_SCALE_AND_APPLY_WGSL,
    NN_STEP_UTIL_WGSL,
    networkShader,
} from "./shaders/nn";
import {
    DAMP_VELOCITY_WGSL,
    SELF_CONTACT_WGSL,
    TET_ELASTICITY_WGSL,
    VERTEX_ENERGY_WGSL,
    VERTEX_GATHER_WGSL,
    measureStepShader,
    prepareFinishShader,
} from "./shaders/physics";
import { SCENE_RENDER_WGSL, SURFACE_NORMALS_WGSL } from "./shaders/render";
import { SHELL_ELASTICITY_WGSL } from "./shaders/shell";

export type SimulationMesh =
    | BuiltTetMesh
    | ReturnType<typeof buildLayeredCloth>
    | Awaited<ReturnType<typeof loadManipulation>>;

export interface SharedGPUContext {
    device: GPUDevice;
    adapterLabel: string;
    useF16: boolean;
    format: GPUTextureFormat;
}

export interface SolverPipelines {
    pPrepareStep: GPUComputePipeline;
    pFinishStep: GPUComputePipeline;
    pDampVelocity: GPUComputePipeline;
    pElasticity: GPUComputePipeline;
    pMeasureStep: GPUComputePipeline;
    pContactVT: GPUComputePipeline;
    pContactEE: GPUComputePipeline;
    pGatherGrad: GPUComputePipeline;
    pVertexEnergy: GPUComputePipeline;
    pRefit: GPUComputePipeline;
    pUpdatePairs: GPUComputePipeline;
    pEndPredictor: GPUComputePipeline;
    pQueryVT: GPUComputePipeline;
    pQueryEE: GPUComputePipeline;
    pDatInit: GPUComputePipeline;
    pDatInitPred: GPUComputePipeline;
    pDatApply: GPUComputePipeline;
    pDatTruncVT: GPUComputePipeline;
    pDatTruncEE: GPUComputePipeline;
    pRmsFinalize: GPUComputePipeline;
    pNnEncode: GPUComputePipeline;
    pNnCsrMean: GPUComputePipeline;
    pNnBlockHeads: GPUComputePipeline;
    pNnScale: GPUComputePipeline;
    pNnPropose: GPUComputePipeline;
    pCommitIteration: GPUComputePipeline;
    pApplyPredictor: GPUComputePipeline;
}

export interface RenderPipelines {
    pFaceNormals: GPUComputePipeline;
    pVertNormals: GPUComputePipeline;
    pShadowDouble: GPURenderPipeline;
    pShadowBack: GPURenderPipeline;
    pSurfaceDouble: GPURenderPipeline;
    pSurfaceBack: GPURenderPipeline;
    pGround: GPURenderPipeline;
    pTether: GPURenderPipeline;
}

type CommonSolverPipelines = Omit<
    SolverPipelines,
    "pPrepareStep" | "pFinishStep" | "pElasticity" | "pMeasureStep"
>;

let sharedContextPromise: Promise<SharedGPUContext> | null = null;
const commonSolverCache = new WeakMap<
    GPUDevice,
    Promise<CommonSolverPipelines>
>();
const prepFinishCache = new WeakMap<
    GPUDevice,
    Map<
        SimScene,
        Promise<{
            pPrepareStep: GPUComputePipeline;
            pFinishStep: GPUComputePipeline;
        }>
    >
>();
const elasticityCache = new WeakMap<
    GPUDevice,
    Map<
        boolean,
        Promise<{
            pElasticity: GPUComputePipeline;
            pMeasureStep: GPUComputePipeline;
        }>
    >
>();
const renderPipelineCache = new WeakMap<GPUDevice, Promise<RenderPipelines>>();

const weightsCache = new Map<string, Promise<WeightsAsset>>();
const meshCache = new Map<string, Promise<SimulationMesh>>();

export function getSharedGPUContext(): Promise<SharedGPUContext> {
    if (!sharedContextPromise) {
        sharedContextPromise = (async () => {
            if (!navigator.gpu) {
                throw new Error(
                    "WebGPU is not available in this browser. Open this page in Chrome, Edge, or Safari with WebGPU enabled to run the live GPU simulation.",
                );
            }
            const adapter = await navigator.gpu.requestAdapter({
                powerPreference: "high-performance",
            });
            if (!adapter) {
                throw new Error(
                    "No compatible WebGPU hardware adapter was found on this device.",
                );
            }
            const adapterLabel =
                adapter.info?.description ||
                [adapter.info?.vendor, adapter.info?.architecture]
                    .filter(Boolean)
                    .join(" ") ||
                "WebGPU";

            // Use shader-f16 whenever the GPU supports it (weights upload as raw Uint16Array bits,
            // so ES2025 Float16Array is not required).
            const useF16 = adapter.features.has("shader-f16");
            const device = await adapter.requestDevice({
                label: "nedo_shared_device",
                requiredFeatures: useF16 ? ["shader-f16"] : [],
            });
            const format = navigator.gpu.getPreferredCanvasFormat();

            device.addEventListener("uncapturederror", (ev) => {
                console.error(
                    "[NeDO WebGPU Runtime Error]",
                    ev.error?.message ?? ev,
                );
            });

            device.lost.then(() => {
                sharedContextPromise = null;
            });

            return { device, adapterLabel, useF16, format };
        })().catch((err) => {
            sharedContextPromise = null;
            throw err;
        });
    }
    return sharedContextPromise;
}

function getCommonSolverPipelines(
    device: GPUDevice,
    useF16: boolean,
): Promise<CommonSolverPipelines> {
    let cached = commonSolverCache.get(device);
    if (!cached) {
        const mod = (label: string, code: string) =>
            device.createShaderModule({ label, code });
        const pipe = (module: GPUShaderModule, entryPoint: string) =>
            device.createComputePipelineAsync({
                label: entryPoint,
                layout: "auto",
                compute: { module, entryPoint },
            });

        const mContact = mod("self_contact", SELF_CONTACT_WGSL);
        const mDampVel = mod("damp_velocity", DAMP_VELOCITY_WGSL);
        const mGather = mod("vertex_gather", VERTEX_GATHER_WGSL);
        const mVertEnergy = mod("vertex_energy", VERTEX_ENERGY_WGSL);
        const mCollCtrl = mod("collision_control", COLLISION_CONTROL_WGSL);
        const mRefit = mod("collision_refit", REFIT_WGSL);
        const mQuery = mod("query_vt_ee", QUERY_CONTACTS_WGSL);
        const mDatInit = mod("dat_init_apply", DAT_INIT_APPLY_WGSL);
        const mDatPlanar = mod("dat_planar", DAT_PLANAR_WGSL);
        const mRms = mod("free_rms", FREE_RMS_WGSL);
        const mNnEnc = mod(
            "nn_encode_norm1",
            networkShader(NN_ENCODE_NORM1_WGSL, useF16),
        );
        const mNnCsr = mod(
            "nn_csr_mean",
            networkShader(NN_CSR_MEAN_WGSL, useF16),
        );
        const mNnBlk = mod(
            "nn_block_heads",
            networkShader(NN_BLOCK_HEADS_WGSL, useF16),
        );
        const mNnScale = mod(
            "nn_scale_head",
            networkShader(NN_SCALE_AND_APPLY_WGSL, useF16),
        );
        const mNnProp = mod("nn_propose", NN_STEP_UTIL_WGSL);

        cached = Promise.all([
            pipe(mContact, "self_contact_vt"),
            pipe(mContact, "self_contact_ee"),
            pipe(mDampVel, "damp_velocity"),
            pipe(mGather, "gather_gradients"),
            pipe(mVertEnergy, "vertex_energy_add"),
            pipe(mRefit, "refit_snapshot"),
            pipe(mCollCtrl, "update_pair_dispatch"),
            pipe(mCollCtrl, "end_predictor_cycle"),
            pipe(mQuery, "query_vt"),
            pipe(mQuery, "query_ee"),
            pipe(mDatInit, "dat_init"),
            pipe(mDatInit, "dat_init_predictor"),
            pipe(mDatInit, "dat_apply_incremental"),
            pipe(mDatInit, "dat_commit_iteration"),
            pipe(mDatInit, "dat_apply_predictor"),
            pipe(mDatPlanar, "dat_truncate_vt"),
            pipe(mDatPlanar, "dat_truncate_ee"),
            pipe(mRms, "rms_finalize"),
            pipe(mNnEnc, "nn_encode_norm1"),
            pipe(mNnCsr, "nn_csr_mean"),
            pipe(mNnBlk, "nn_block_and_heads"),
            pipe(mNnScale, "nn_scale_head"),
            pipe(mNnProp, "nn_propose_dat_init"),
        ]).then(
            ([
                pContactVT,
                pContactEE,
                pDampVelocity,
                pGatherGrad,
                pVertexEnergy,
                pRefit,
                pUpdatePairs,
                pEndPredictor,
                pQueryVT,
                pQueryEE,
                pDatInit,
                pDatInitPred,
                pDatApply,
                pCommitIteration,
                pApplyPredictor,
                pDatTruncVT,
                pDatTruncEE,
                pRmsFinalize,
                pNnEncode,
                pNnCsrMean,
                pNnBlockHeads,
                pNnScale,
                pNnPropose,
            ]) => ({
                pContactVT,
                pContactEE,
                pDampVelocity,
                pGatherGrad,
                pVertexEnergy,
                pRefit,
                pUpdatePairs,
                pEndPredictor,
                pQueryVT,
                pQueryEE,
                pDatInit,
                pDatInitPred,
                pDatApply,
                pCommitIteration,
                pApplyPredictor,
                pDatTruncVT,
                pDatTruncEE,
                pRmsFinalize,
                pNnEncode,
                pNnCsrMean,
                pNnBlockHeads,
                pNnScale,
                pNnPropose,
            }),
        );
        commonSolverCache.set(device, cached);
    }
    return cached;
}

export async function getSolverPipelines(
    device: GPUDevice,
    scene: SimScene,
    useF16: boolean,
): Promise<SolverPipelines> {
    const isShell = isShellScene(scene);

    let pfMap = prepFinishCache.get(device);
    if (!pfMap) {
        pfMap = new Map();
        prepFinishCache.set(device, pfMap);
    }
    let pfPromise = pfMap.get(scene);
    if (!pfPromise) {
        const mod = device.createShaderModule({
            label: `prepare_finish_${scene}`,
            code: prepareFinishShader(scene),
        });
        pfPromise = Promise.all([
            device.createComputePipelineAsync({
                label: `prepare_step_${scene}`,
                layout: "auto",
                compute: { module: mod, entryPoint: "prepare_step" },
            }),
            device.createComputePipelineAsync({
                label: `finish_step_${scene}`,
                layout: "auto",
                compute: { module: mod, entryPoint: "finish_step" },
            }),
        ]).then(([pPrepareStep, pFinishStep]) => ({
            pPrepareStep,
            pFinishStep,
        }));
        pfMap.set(scene, pfPromise);
    }

    let elMap = elasticityCache.get(device);
    if (!elMap) {
        elMap = new Map();
        elasticityCache.set(device, elMap);
    }
    let elPromise = elMap.get(isShell);
    if (!elPromise) {
        const elMod = device.createShaderModule({
            label: isShell ? "shell_elasticity" : "tet_elasticity",
            code: isShell ? SHELL_ELASTICITY_WGSL : TET_ELASTICITY_WGSL,
        });
        const measMod = device.createShaderModule({
            label: isShell ? "measure_step_shell" : "measure_step_tet",
            code: measureStepShader(!isShell),
        });
        elPromise = Promise.all([
            device.createComputePipelineAsync({
                label: isShell ? "shell_elasticity" : "tet_elasticity",
                layout: "auto",
                compute: {
                    module: elMod,
                    entryPoint: isShell ? "shell_elasticity" : "tet_elasticity",
                },
            }),
            device.createComputePipelineAsync({
                label: isShell ? "measure_step_shell" : "measure_step_tet",
                layout: "auto",
                compute: { module: measMod, entryPoint: "measure_step" },
            }),
        ]).then(([pElasticity, pMeasureStep]) => ({
            pElasticity,
            pMeasureStep,
        }));
        elMap.set(isShell, elPromise);
    }

    const [common, pf, el] = await Promise.all([
        getCommonSolverPipelines(device, useF16),
        pfPromise,
        elPromise,
    ]);
    return { ...common, ...pf, ...el };
}

export function getRenderPipelines(
    device: GPUDevice,
    format: GPUTextureFormat,
): Promise<RenderPipelines> {
    let cached = renderPipelineCache.get(device);
    if (!cached) {
        const normMod = device.createShaderModule({
            label: "surface_normals",
            code: SURFACE_NORMALS_WGSL,
        });
        const sceneMod = device.createShaderModule({
            label: "scene_render",
            code: SCENE_RENDER_WGSL,
        });

        const posNormalLayout = {
            arrayStride: 24,
            attributes: [
                { format: "float32x3", offset: 0, shaderLocation: 0 },
                { format: "float32x3", offset: 12, shaderLocation: 1 },
            ],
        };
        const restPosNormalLayout = {
            arrayStride: 24,
            attributes: [
                { format: "float32x3", offset: 0, shaderLocation: 2 },
                { format: "float32x3", offset: 12, shaderLocation: 3 },
            ],
        };
        const shadowDesc = (
            cullMode: "none" | "back",
        ): GPURenderPipelineDescriptor => ({
            label: `shadow_${cullMode}`,
            layout: "auto",
            vertex: {
                module: sceneMod,
                entryPoint: "shadow_vs",
                buffers: [
                    {
                        arrayStride: 24,
                        attributes: [
                            {
                                format: "float32x3",
                                offset: 0,
                                shaderLocation: 0,
                            },
                        ],
                    },
                ],
            },
            primitive: { topology: "triangle-list", cullMode },
            depthStencil: {
                format: "depth32float",
                depthWriteEnabled: true,
                depthCompare: "less",
                depthBias: 2,
                depthBiasSlopeScale: 2,
            },
        });
        const surfaceDesc = (
            cullMode: "none" | "back",
        ): GPURenderPipelineDescriptor => ({
            label: `surface_${cullMode}`,
            layout: "auto",
            vertex: {
                module: sceneMod,
                entryPoint: "surface_vs",
                buffers: [posNormalLayout, restPosNormalLayout],
            },
            fragment: {
                module: sceneMod,
                entryPoint: "surface_fs",
                targets: [{ format }],
            },
            primitive: { topology: "triangle-list", cullMode },
            depthStencil: {
                format: "depth24plus",
                depthWriteEnabled: true,
                depthCompare: "less",
            },
            multisample: { count: 4 },
        });

        cached = Promise.all([
            device.createComputePipelineAsync({
                label: "compute_face_normals",
                layout: "auto",
                compute: {
                    module: normMod,
                    entryPoint: "compute_face_normals",
                },
            }),
            device.createComputePipelineAsync({
                label: "gather_vertex_normals",
                layout: "auto",
                compute: {
                    module: normMod,
                    entryPoint: "gather_vertex_normals",
                },
            }),
            device.createRenderPipelineAsync(shadowDesc("none")),
            device.createRenderPipelineAsync(shadowDesc("back")),
            device.createRenderPipelineAsync(surfaceDesc("none")),
            device.createRenderPipelineAsync(surfaceDesc("back")),
            device.createRenderPipelineAsync({
                label: "ground_pipeline",
                layout: "auto",
                vertex: { module: sceneMod, entryPoint: "ground_vs" },
                fragment: {
                    module: sceneMod,
                    entryPoint: "ground_fs",
                    targets: [{ format }],
                },
                primitive: { topology: "triangle-list", cullMode: "none" },
                depthStencil: {
                    format: "depth24plus",
                    depthWriteEnabled: true,
                    depthCompare: "less",
                },
                multisample: { count: 4 },
            }),
            device.createRenderPipelineAsync({
                label: "tether_pipeline",
                layout: "auto",
                vertex: { module: sceneMod, entryPoint: "tether_vs" },
                fragment: {
                    module: sceneMod,
                    entryPoint: "tether_fs",
                    targets: [
                        {
                            format,
                            blend: {
                                color: {
                                    srcFactor: "src-alpha",
                                    dstFactor: "one-minus-src-alpha",
                                },
                                alpha: {
                                    srcFactor: "one",
                                    dstFactor: "one-minus-src-alpha",
                                },
                            },
                        },
                    ],
                },
                primitive: { topology: "line-list" },
                depthStencil: {
                    format: "depth24plus",
                    depthWriteEnabled: false,
                    depthCompare: "always",
                },
                multisample: { count: 4 },
            }),
        ]).then(
            ([
                pFaceNormals,
                pVertNormals,
                pShadowDouble,
                pShadowBack,
                pSurfaceDouble,
                pSurfaceBack,
                pGround,
                pTether,
            ]) => ({
                pFaceNormals,
                pVertNormals,
                pShadowDouble,
                pShadowBack,
                pSurfaceDouble,
                pSurfaceBack,
                pGround,
                pTether,
            }),
        );
        renderPipelineCache.set(device, cached);
    }
    return cached;
}

export function getCachedWeights(url: string): Promise<WeightsAsset> {
    let cached = weightsCache.get(url);
    if (!cached) {
        cached = loadWeightsAsset(url).catch((err) => {
            weightsCache.delete(url);
            throw err;
        });
        weightsCache.set(url, cached);
    }
    return cached;
}

export function getCachedSceneMesh(
    scene: SimScene,
    meshUrl?: string,
): Promise<SimulationMesh> {
    const key = `${scene}:${meshUrl ?? ""}`;
    let cached = meshCache.get(key);
    if (!cached) {
        cached = (async (): Promise<SimulationMesh> => {
            if (scene === "cloth") {
                return buildLayeredCloth();
            }
            if (scene === "manipulation") {
                return loadManipulation(meshUrl!);
            }
            const raw = await loadMeshAsset(meshUrl!);
            return buildTetMesh(raw);
        })().catch((err) => {
            meshCache.delete(key);
            throw err;
        });
        meshCache.set(key, cached);
    }
    return cached;
}
