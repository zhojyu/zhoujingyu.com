// Interactive UI controller for the WebGPU NeDO simulations.
// Uses a shared GPUDevice + async pipeline/asset caches for near-instant tab
// switching, 2-in-flight GPU pipelining, damped camera orbit/zoom, and
// freeform Pull interaction (default mode for Manipulation shirt folding).

import type { WeightsAsset } from "./assets";
import { CLOTH_END_TIME, sphereAngle } from "./cloth-scene";
import {
    getCachedSceneMesh,
    getCachedWeights,
    getSharedGPUContext,
} from "./gpu-context";
import { TABLE_TOP_Y } from "./manipulation";
import {
    type CameraState,
    DEFAULT_CAMERA,
    SquishyBallRenderer,
    unprojectRay,
} from "./renderer";
import type { SimScene } from "./shaders/physics";
import type { DampingPreset, SimParams, SquishyBallSolver } from "./solver";

export interface DemoMountOptions {
    root: HTMLElement;
    meshUrl?: string;
    weightsUrl: string;
    halfWeightsUrl?: string;
}

type InteractionMode = "orbit" | "pull";

export function mountSquishyBallDemo({
    root,
    meshUrl,
    weightsUrl,
    halfWeightsUrl,
}: DemoMountOptions): () => void {
    const rawScene = root.dataset.nedoDemo;
    const scene: SimScene =
        rawScene === "manipulation"
            ? "manipulation"
            : rawScene === "cloth"
              ? "cloth"
              : "ball";
    const manip = scene === "manipulation";
    const layered = scene === "cloth";
    const cloth = layered || manip;
    const endTime = layered ? CLOTH_END_TIME : Infinity;

    const canvas = root.querySelector<HTMLCanvasElement>(
        "[data-role='canvas']",
    )!;
    const overlay = root.querySelector<HTMLElement>("[data-role='overlay']")!;
    const overlayText = root.querySelector<HTMLElement>(
        "[data-role='overlay-text']",
    )!;
    const fallbackEl = root.querySelector<HTMLElement>(
        "[data-role='fallback']",
    )!;
    const fallbackReason = root.querySelector<HTMLElement>(
        "[data-role='fallback-reason']",
    )!;

    const playBtn = root.querySelector<HTMLButtonElement>(
        "[data-action='toggle-play']",
    )!;
    const stepBtn = root.querySelector<HTMLButtonElement>(
        "[data-action='step']",
    )!;
    const resetBtn = root.querySelector<HTMLButtonElement>(
        "[data-action='reset']",
    )!;
    const resetViewBtn = root.querySelector<HTMLButtonElement>(
        "[data-action='reset-view']",
    )!;
    const zoomInBtn = root.querySelector<HTMLButtonElement>(
        "[data-action='zoom-in']",
    )!;
    const zoomOutBtn = root.querySelector<HTMLButtonElement>(
        "[data-action='zoom-out']",
    )!;
    const modeButtons = Array.from(
        root.querySelectorAll<HTMLButtonElement>("[data-mode]"),
    );
    const iterButtons = Array.from(
        root.querySelectorAll<HTMLButtonElement>("[data-iters]"),
    );
    const dampingButtons = Array.from(
        root.querySelectorAll<HTMLButtonElement>("[data-damping]"),
    );
    const meshResButtons = Array.from(
        root.querySelectorAll<HTMLButtonElement>("[data-mesh-res]"),
    );
    const youngButtons = Array.from(
        root.querySelectorAll<HTMLButtonElement>("[data-young]"),
    );
    const meshResUrls: Record<string, string | undefined> = {};
    for (const btn of meshResButtons) {
        if (btn.dataset.meshRes && btn.dataset.meshUrl) {
            meshResUrls[btn.dataset.meshRes] = btn.dataset.meshUrl;
        }
    }
    let activeMeshRes = root.dataset.meshDefault || "3k";

    const hudDot = root.querySelector<HTMLElement>("[data-role='hud-dot']")!;
    const hudTime = root.querySelector<HTMLElement>("[data-role='hud-time']")!;
    const hudPerf = root.querySelector<HTMLElement>("[data-role='hud-perf']")!;
    const statMesh = root.querySelector<HTMLElement>("[data-role='stat-mesh']");
    const statContacts = root.querySelector<HTMLElement>(
        "[data-role='stat-contacts']",
    )!;
    const statResidual = root.querySelector<HTMLElement>(
        "[data-role='stat-residual']",
    )!;
    const statMotion = root.querySelector<HTMLElement>(
        "[data-role='stat-motion']",
    )!;
    const statGpu = root.querySelector<HTMLElement>("[data-role='stat-gpu']")!;

    let destroyed = false;
    let initialized = false;
    let initializing = false;
    let inViewport = false;
    let userPaused = false;
    let pausedAtEnd = false;
    let singleStepRequested = false;
    let mode: InteractionMode = manip ? "pull" : "orbit";

    let solver: SquishyBallSolver | null = null;
    let renderer: SquishyBallRenderer | null = null;
    let device: GPUDevice | null = null;
    let canvasFormat: GPUTextureFormat | null = null;
    let loadedWeights: WeightsAsset | null = null;
    let solverCtor: (typeof import("./solver"))["SquishyBallSolver"] | null =
        null;
    let swapping = false;
    let swapGeneration = 0;
    let activeSwap: Promise<void> | null = null;
    let simLoopPromise: Promise<void> | null = null;
    let pullPickPromise: Promise<void> | null = null;

    // Camera state with critically damped smoothing
    const home: CameraState = manip
        ? {
              ...DEFAULT_CAMERA,
              target: [0, 0.22, 0],
              distance: 1.62,
              elevation: 0.72,
              azimuth: Math.PI - 0.12,
          }
        : layered
          ? {
                ...DEFAULT_CAMERA,
                target: [0, 0.29, 0],
                distance: 2.32,
                elevation: Math.atan2(1.2, Math.hypot(2, 3)),
                azimuth: Math.atan2(2, 3),
            }
          : DEFAULT_CAMERA;
    const cam: CameraState = {
        ...home,
        target: [...home.target],
    };
    const camTarget: CameraState = {
        ...home,
        target: [...home.target],
    };

    const darkMql = window.matchMedia("(prefers-color-scheme: dark)");
    let isDark = darkMql.matches;
    const onThemeChange = (e: MediaQueryListEvent) => {
        isDark = e.matches;
        requestRender();
    };
    darkMql.addEventListener("change", onThemeChange);

    let canvasW = 1;
    let canvasH = 1;
    let resetGeneration = 0;
    let gpuBusy = false;
    let firstStepChecked = false;
    let chunkSize = 10;
    let emaMsPerIter = 0;
    let lastDoneTime = 0;
    let perfWindowStart = 0;
    let perfWindowSteps = 0;
    let nextDiagnosticTime = 0;
    let nextHudTime = 0;
    let emaStepsPerSec = 0;
    let rafId = 0;

    // Pointer interaction state (orbit or pull)
    let activePointerId: number | null = null;
    let activeDragKind: "orbit" | "pull" | null = null;
    let lastPx = 0;
    let lastPy = 0;
    let pullDepth = 1.5;
    let pullStart: [number, number, number] = [0, TABLE_TOP_Y, 0];
    let pullPicking = false;

    let failed = false;
    const showFallback = (reason: string) => {
        failed = true;
        overlay.hidden = true;
        fallbackReason.textContent = reason;
        fallbackEl.hidden = false;
        playBtn.disabled = true;
        stepBtn.disabled = true;
        resetBtn.disabled = true;
    };

    const updatePlayUI = () => {
        const running =
            initialized &&
            !failed &&
            !swapping &&
            !userPaused &&
            inViewport &&
            !document.hidden;
        playBtn.textContent = pausedAtEnd
            ? "Replay"
            : userPaused
              ? "Play"
              : "Pause";
        playBtn.setAttribute("aria-pressed", String(!userPaused));
        hudDot.dataset.state = swapping
            ? "loading"
            : running
              ? "running"
              : initialized
                ? "paused"
                : "loading";
        stepBtn.disabled =
            failed || !initialized || swapping || !userPaused || pausedAtEnd;
    };

    const setMode = (next: InteractionMode) => {
        mode = next;
        for (const btn of modeButtons) {
            const active = btn.dataset.mode === next;
            btn.setAttribute("aria-pressed", String(active));
            btn.classList.toggle("is-active", active);
        }
        canvas.dataset.cursor = next;
    };

    const setIterations = (iters: number) => {
        if (solver) {
            solver.params.iterations = iters;
        }
        for (const btn of iterButtons) {
            const active = Number(btn.dataset.iters) === iters;
            btn.setAttribute("aria-pressed", String(active));
            btn.classList.toggle("is-active", active);
        }
    };

    const setDamping = (preset: DampingPreset) => {
        if (solver) {
            solver.params.damping = preset;
            solver.uploadUniforms();
        }
        for (const btn of dampingButtons) {
            const active = btn.dataset.damping === preset;
            btn.setAttribute("aria-pressed", String(active));
            btn.classList.toggle("is-active", active);
        }
    };

    const setYoungModulus = (pa: number) => {
        if (solver) {
            solver.params.youngModulus = pa;
            solver.uploadUniforms();
        }
        for (const btn of youngButtons) {
            const active = Number(btn.dataset.young) === pa;
            btn.setAttribute("aria-pressed", String(active));
            btn.classList.toggle("is-active", active);
        }
    };

    const updateMeshResUI = (res: string) => {
        for (const btn of meshResButtons) {
            const active = btn.dataset.meshRes === res;
            btn.setAttribute("aria-pressed", String(active));
            btn.classList.toggle("is-active", active);
        }
    };

    const setMeshRes = (nextRes: string) => {
        const nextUrl = meshResUrls[nextRes];
        if (!nextUrl || destroyed || failed) return;
        if (nextRes === activeMeshRes && !swapping) return;
        activeMeshRes = nextRes;
        updateMeshResUI(nextRes);
        if (
            !initialized ||
            !device ||
            !loadedWeights ||
            !solverCtor ||
            !canvasFormat
        ) {
            return;
        }

        const gen = ++swapGeneration;
        swapping = true;
        window.cancelAnimationFrame(rafId);
        rafId = 0;
        releasePull();
        activePointerId = null;
        activeDragKind = null;
        canvas.classList.remove("is-dragging");
        updatePlayUI();

        // Only show overlay if fetch+build exceeds 120 ms (cached switches stay instant)
        const overlayTimer = window.setTimeout(() => {
            if (!destroyed && swapping && gen === swapGeneration) {
                overlayText.textContent = `Loading ${nextRes.toUpperCase()} T-shirt mesh…`;
                overlay.hidden = false;
                overlay.classList.remove("is-hidden");
            }
        }, 120);

        const prevSwap = activeSwap;
        const runSwap = (async () => {
            try {
                const meshPromise = getCachedSceneMesh(scene, nextUrl);
                await Promise.all([
                    meshPromise,
                    simLoopPromise,
                    pullPickPromise,
                    prevSwap,
                ]);
                const builtMesh = await meshPromise;
                if (destroyed || failed || gen !== swapGeneration) return;

                const preservedParams: Partial<SimParams> | undefined = solver
                    ? { ...solver.params }
                    : undefined;

                renderer?.destroy();
                renderer = null;
                solver?.destroy();
                solver = null;

                device!.pushErrorScope("validation");
                const nextSolver = await solverCtor!.create(
                    device!,
                    builtMesh,
                    loadedWeights!,
                    preservedParams,
                );
                if (destroyed || failed || gen !== swapGeneration) {
                    nextSolver.destroy();
                    await device!.popErrorScope();
                    return;
                }
                const nextRenderer = await SquishyBallRenderer.create(
                    canvas,
                    nextSolver,
                    canvasFormat!,
                );
                if (destroyed || failed || gen !== swapGeneration) {
                    nextRenderer.destroy();
                    nextSolver.destroy();
                    await device!.popErrorScope();
                    return;
                }
                resizeCanvas();
                nextRenderer.render(cam, canvasW, canvasH, isDark);
                const validationErr = await device!.popErrorScope();
                if (destroyed || failed || gen !== swapGeneration) {
                    nextRenderer.destroy();
                    nextSolver.destroy();
                    return;
                }
                if (validationErr) {
                    nextRenderer.destroy();
                    nextSolver.destroy();
                    console.error(
                        "[NeDO WebGPU Validation Error]",
                        validationErr.message,
                    );
                    showFallback(
                        `WebGPU shader/pipeline error: ${validationErr.message}`,
                    );
                    return;
                }

                solver = nextSolver;
                renderer = nextRenderer;
                resetGeneration++;
                firstStepChecked = false;
                singleStepRequested = false;
                pausedAtEnd = false;
                lastDoneTime = 0;
                perfWindowStart = 0;
                perfWindowSteps = 0;
                nextDiagnosticTime = 0;
                nextHudTime = 0;
                emaStepsPerSec = 0;
                emaMsPerIter = 0;

                if (statMesh) {
                    statMesh.textContent = `${builtMesh.vertexCount.toLocaleString()} verts · ${builtMesh.surfaceFaceCount.toLocaleString()} tris`;
                }
                updateTelemetryUI();
            } catch (err) {
                if (!destroyed && gen === swapGeneration) {
                    console.error("[NeDO WebGPU Mesh Switch Error]", err);
                    showFallback(
                        err instanceof Error
                            ? err.message
                            : "Failed to switch mesh resolution.",
                    );
                }
            } finally {
                window.clearTimeout(overlayTimer);
                if (gen === swapGeneration) {
                    swapping = false;
                    if (!destroyed && !failed) {
                        overlay.classList.add("is-hidden");
                        window.setTimeout(() => {
                            if (!destroyed && !swapping) overlay.hidden = true;
                        }, 240);
                        resumeVisibleWork();
                    }
                }
            }
        })();
        activeSwap = runSwap.finally(() => {
            if (activeSwap === runSwap) activeSwap = null;
        });
    };

    const updateTelemetryUI = () => {
        if (!solver) return;
        const d = solver.diagnostics;
        const simSec = solver.stepCount * solver.params.timestep;
        hudTime.textContent = `t = ${simSec.toFixed(2)} s`;
        if (emaMsPerIter > 0) {
            const sps =
                emaStepsPerSec > 0
                    ? `${emaStepsPerSec.toFixed(1)} steps/s`
                    : `${emaMsPerIter.toFixed(1)} ms/it`;
            // Frame time: GPU wall time to solve one simulation time step.
            const frameMs = emaMsPerIter * solver.params.iterations;
            hudPerf.textContent = `${sps} · ${frameMs.toFixed(frameMs < 10 ? 2 : 1)} ms/frame`;
        }
        const vtStr =
            d.vtPairs >= 1000
                ? `${(d.vtPairs / 1000).toFixed(1)}K`
                : String(d.vtPairs);
        const eeStr =
            d.eePairs >= 1000
                ? `${(d.eePairs / 1000).toFixed(1)}K`
                : String(d.eePairs);
        statContacts.textContent = `VT ${vtStr} · EE ${eeStr}`;
        statResidual.textContent =
            d.gradRms > 0 ? d.gradRms.toExponential(2) : "—";
        statMotion.textContent = manip
            ? `${d.maxSpeed.toFixed(2)} m/s`
            : layered
              ? `${Math.round((sphereAngle(simSec) * 180) / Math.PI)}° / 360°`
              : String(d.invertedTets);
    };

    const resizeCanvas = () => {
        const rect = canvas.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, Math.round(rect.width * dpr));
        const h = Math.max(1, Math.round(rect.height * dpr));
        if (w !== canvasW || h !== canvasH) {
            canvasW = w;
            canvasH = h;
            canvas.width = w;
            canvas.height = h;
            if (cloth) {
                // Reserve enough horizontal space for all corners on narrow screens.
                cam.fovY =
                    2 *
                    Math.atan(
                        Math.tan(home.fovY / 2) * Math.max(1, (1.5 * h) / w),
                    );
            }
            requestRender();
        }
    };

    const ro = new ResizeObserver(resizeCanvas);
    ro.observe(canvas);
    resizeCanvas();

    const initWebGPU = async () => {
        if (initialized || initializing || destroyed || failed) return;
        initializing = true;
        try {
            overlayText.textContent = "Acquiring WebGPU device…";
            const ctx = await getSharedGPUContext();
            if (destroyed) return;
            device = ctx.device;
            canvasFormat = ctx.format;
            statGpu.textContent = `${ctx.adapterLabel} · ${ctx.useF16 ? "FP16" : "FP32"}`;

            device.lost.then((info) => {
                if (!destroyed && info.reason !== "destroyed") {
                    showFallback(
                        `WebGPU device lost (${info.message || info.reason}). Reload the page to restart.`,
                    );
                }
            });

            overlayText.textContent = "Loading mesh & 9D NeDO weights…";
            const initRes = activeMeshRes;
            const initialMeshUrl =
                (manip && meshResUrls[initRes]) || meshUrl;
            const [
                builtMesh,
                weights,
                { DEFAULT_SIM_PARAMS, SquishyBallSolver },
            ] = await Promise.all([
                getCachedSceneMesh(scene, initialMeshUrl),
                getCachedWeights(
                    ctx.useF16 && halfWeightsUrl ? halfWeightsUrl : weightsUrl,
                ),
                import("./solver"),
            ]);
            if (destroyed) return;
            loadedWeights = weights;
            solverCtor = SquishyBallSolver;

            if (statMesh) {
                statMesh.textContent = `${builtMesh.vertexCount.toLocaleString()} verts · ${cloth ? builtMesh.surfaceFaceCount.toLocaleString() + " tris" : builtMesh.tetCount.toLocaleString() + " tets"}`;
            }

            overlayText.textContent =
                "Compiling WGSL compute & render pipelines…";
            device.pushErrorScope("validation");
            solver = await SquishyBallSolver.create(device, builtMesh, weights);
            if (destroyed) {
                solver.destroy();
                solver = null;
                await device.popErrorScope();
                return;
            }
            renderer = await SquishyBallRenderer.create(
                canvas,
                solver,
                ctx.format,
            );
            if (destroyed) {
                renderer.destroy();
                renderer = null;
                solver.destroy();
                solver = null;
                await device.popErrorScope();
                return;
            }
            resizeCanvas();
            renderer.render(cam, canvasW, canvasH, isDark);
            const validationErr = await device.popErrorScope();
            if (destroyed || failed) return;
            if (validationErr) {
                console.error(
                    "[NeDO WebGPU Validation Error]",
                    validationErr.message,
                );
                showFallback(
                    `WebGPU shader/pipeline error: ${validationErr.message}`,
                );
                return;
            }

            initialized = true;
            overlay.classList.add("is-hidden");
            window.setTimeout(() => {
                if (!destroyed) overlay.hidden = true;
            }, 240);

            playBtn.disabled = false;
            resetBtn.disabled = false;
            setMode(manip ? "pull" : "orbit");
            setIterations(solver.params.iterations);
            setDamping(solver.params.damping);
            setYoungModulus(DEFAULT_SIM_PARAMS.youngModulus);
            updateMeshResUI(activeMeshRes);
            updateTelemetryUI();
            if (manip && activeMeshRes !== initRes) {
                const pendingRes = activeMeshRes;
                activeMeshRes = initRes;
                setMeshRes(pendingRes);
            } else {
                resumeVisibleWork();
            }
        } catch (err) {
            if (destroyed) return;
            console.error("[NeDO WebGPU Init Error]", err);
            showFallback(
                err instanceof Error
                    ? err.message
                    : "Failed to initialize WebGPU simulation.",
            );
        } finally {
            initializing = false;
        }
    };

    // Raycast against live surface vertices to pick nearest vertex for Pull interaction
    const beginPullAt = (clientX: number, clientY: number) => {
        if (!solver || !renderer || pullPicking || swapping) return;
        pullPicking = true;
        const pickSolver = solver;
        const run = (async () => {
            try {
                const rect = canvas.getBoundingClientRect();
                const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
                const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
                const aspect = rect.width / Math.max(rect.height, 1);
                const ray = unprojectRay(cam, aspect, ndcX, ndcY);

                const pos = await pickSolver.readPositions();
                if (
                    activeDragKind !== "pull" ||
                    destroyed ||
                    swapping ||
                    solver !== pickSolver ||
                    !renderer
                ) {
                    return;
                }

                const surfIds = solver.mesh.surfaceIds;
                const pickRadius = manip ? 0.042 : layered ? 0.032 : 0.025;
                const pickRadiusSq = pickRadius * pickRadius;
                let bestVert = -1;
                let bestScore = Infinity;
                let bestT = 1.5;

                for (let s = 0; s < surfIds.length; s++) {
                    const v = surfIds[s];
                    const px = pos[v * 3],
                        py = pos[v * 3 + 1],
                        pz = pos[v * 3 + 2];
                    const vx = px - ray.origin[0],
                        vy = py - ray.origin[1],
                        vz = pz - ray.origin[2];
                    const t =
                        vx * ray.dir[0] + vy * ray.dir[1] + vz * ray.dir[2];
                    if (t <= 0.1) continue;
                    const cx = vx - t * ray.dir[0],
                        cy = vy - t * ray.dir[1],
                        cz = vz - t * ray.dir[2];
                    const perpSq = cx * cx + cy * cy + cz * cz;
                    if (perpSq > pickRadiusSq) continue;
                    // Prefer front-most point close to the cursor ray
                    const score = perpSq * 100.0 + t * 0.05;
                    if (score < bestScore) {
                        bestScore = score;
                        bestVert = v;
                        bestT = t;
                    }
                }

                if (bestVert >= 0) {
                    const gx = pos[bestVert * 3],
                        gy = pos[bestVert * 3 + 1],
                        gz = pos[bestVert * 3 + 2];
                    pullDepth = bestT;
                    pullStart = [gx, gy, gz];
                    solver.grab.active = true;
                    solver.grab.vertex = bestVert;
                    // Keep total fingertip spring stiffness invariant across 2K/3K/4K vertex densities
                    solver.grab.stiffness = manip
                        ? Math.max(5, (15 * 1650) / solver.mesh.vertexCount)
                        : cloth
                          ? 8
                          : 60;
                    solver.grab.radius = manip ? 0.018 : cloth ? 0.022 : 0.04;
                    solver.grab.target = [gx, gy, gz];
                    renderer.grabAnchor = [gx, gy, gz];
                    solver.uploadUniforms();
                    if (lastPx !== clientX || lastPy !== clientY) {
                        updatePullTarget(lastPx, lastPy);
                    }
                    // Automatically resume if paused so user sees the pull immediately
                    if (userPaused) {
                        pausedAtEnd = false;
                        userPaused = false;
                        resumeVisibleWork();
                    }
                } else {
                    // Clicked empty background in pull mode -> gracefully orbit instead
                    activeDragKind = "orbit";
                }
            } catch (error) {
                if (!destroyed && !swapping) throw error;
            } finally {
                pullPicking = false;
            }
        })();
        pullPickPromise = run.finally(() => {
            if (pullPickPromise === run) pullPickPromise = null;
        });
    };

    const updatePullTarget = (clientX: number, clientY: number) => {
        if (!solver || !solver.grab.active) return;
        const rect = canvas.getBoundingClientRect();
        const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
        const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
        const aspect = rect.width / Math.max(rect.height, 1);
        const ray = unprojectRay(cam, aspect, ndcX, ndcY);

        let tx: number;
        let ty: number;
        let tz: number;
        if (manip && ray.dir[1] < -0.18) {
            // Intersect the tabletop folding plane and automatically arch upward
            // as you drag across the shirt so sleeves & hems clear the cloth cleanly.
            const baseY = Math.max(pullStart[1], TABLE_TOP_Y + 0.02);
            const s0 = (baseY - ray.origin[1]) / ray.dir[1];
            const hx = ray.origin[0] + ray.dir[0] * s0;
            const hz = ray.origin[2] + ray.dir[2] * s0;
            const dragDist = Math.hypot(hx - pullStart[0], hz - pullStart[2]);
            const archLift = Math.min(0.075, dragDist * 0.45);
            ty = baseY + archLift;
            const s = (ty - ray.origin[1]) / ray.dir[1];
            tx = Math.max(-0.55, Math.min(0.55, ray.origin[0] + ray.dir[0] * s));
            tz = Math.max(-0.55, Math.min(0.55, ray.origin[2] + ray.dir[2] * s));
        } else {
            tx = ray.origin[0] + ray.dir[0] * pullDepth;
            tz = ray.origin[2] + ray.dir[2] * pullDepth;
            const overTable = manip && Math.abs(tx) < 0.44 && Math.abs(tz) < 0.44;
            const minY = overTable ? TABLE_TOP_Y + 0.015 : 0.02;
            ty = Math.max(minY, ray.origin[1] + ray.dir[1] * pullDepth);
        }
        solver.grab.target = [tx, ty, tz];
        solver.uploadUniforms();
        requestRender();
    };

    const releasePull = () => {
        if (solver && solver.grab.active) {
            solver.grab.active = false;
            solver.grab.stiffness = 0;
            solver.uploadUniforms();
            requestRender();
        }
    };

    // Pointer events (left drag = active mode, Shift + left drag = Pull, right drag = Orbit)
    const onPointerDown = (e: PointerEvent) => {
        if (
            swapping ||
            (e.button !== 0 && e.button !== 2) ||
            activePointerId !== null
        )
            return;
        activePointerId = e.pointerId;
        canvas.setPointerCapture(e.pointerId);
        lastPx = e.clientX;
        lastPy = e.clientY;
        const wantPull = e.button === 0 && (mode === "pull" || e.shiftKey);
        activeDragKind = wantPull ? "pull" : "orbit";
        canvas.classList.add("is-dragging");
        if (wantPull) {
            beginPullAt(e.clientX, e.clientY);
        }
    };

    const onContextMenu = (e: MouseEvent) => {
        e.preventDefault();
    };

    const onPointerMove = (e: PointerEvent) => {
        if (e.pointerId !== activePointerId) return;
        const dx = e.clientX - lastPx;
        const dy = e.clientY - lastPy;
        lastPx = e.clientX;
        lastPy = e.clientY;
        if (activeDragKind === "pull") {
            updatePullTarget(e.clientX, e.clientY);
        } else if (activeDragKind === "orbit") {
            camTarget.azimuth -= dx * 0.0065;
            camTarget.elevation = Math.max(
                -0.08,
                Math.min(1.42, camTarget.elevation + dy * 0.0065),
            );
            requestRender();
        }
    };

    const onPointerUp = (e: PointerEvent) => {
        if (e.pointerId !== activePointerId) return;
        activePointerId = null;
        activeDragKind = null;
        canvas.classList.remove("is-dragging");
        if (canvas.hasPointerCapture(e.pointerId)) {
            canvas.releasePointerCapture(e.pointerId);
        }
        releasePull();
    };

    // Only zoom on Ctrl/Cmd + wheel (pinch-to-zoom on trackpads) so page scrolling is never trapped!
    const onWheel = (e: WheelEvent) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.004);
        camTarget.distance = Math.max(
            0.75,
            Math.min(4.2, camTarget.distance * factor),
        );
        requestRender();
    };

    const onDblClick = () => {
        camTarget.azimuth = home.azimuth;
        camTarget.elevation = home.elevation;
        camTarget.distance = home.distance;
        camTarget.target = [...home.target];
        requestRender();
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("contextmenu", onContextMenu);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("dblclick", onDblClick);

    // Control bar buttons
    const onTogglePlay = () => {
        if (!initialized || swapping) return;
        if (pausedAtEnd) {
            onReset();
            return;
        }
        userPaused = !userPaused;
        updatePlayUI();
        if (userPaused) updateTelemetryUI();
        startSimulation();
    };
    const onStep = () => {
        if (!initialized || swapping || !userPaused) return;
        singleStepRequested = true;
        startSimulation();
    };
    const onReset = () => {
        if (!solver || swapping) return;
        releasePull();
        resetGeneration++;
        singleStepRequested = false;
        solver.reset();
        lastDoneTime = 0;
        perfWindowStart = 0;
        perfWindowSteps = 0;
        nextDiagnosticTime = 0;
        nextHudTime = 0;
        emaStepsPerSec = 0;
        requestRender();
        updateTelemetryUI();
        if (pausedAtEnd) {
            pausedAtEnd = false;
            userPaused = false;
            resumeVisibleWork();
        }
    };
    const onResetView = () => onDblClick();
    const onZoomIn = () => {
        camTarget.distance = Math.max(0.75, camTarget.distance * 0.84);
        requestRender();
    };
    const onZoomOut = () => {
        camTarget.distance = Math.min(4.2, camTarget.distance * 1.19);
        requestRender();
    };

    playBtn.addEventListener("click", onTogglePlay);
    stepBtn.addEventListener("click", onStep);
    resetBtn.addEventListener("click", onReset);
    resetViewBtn.addEventListener("click", onResetView);
    zoomInBtn.addEventListener("click", onZoomIn);
    zoomOutBtn.addEventListener("click", onZoomOut);

    const modeHandlers = modeButtons.map((btn) => {
        const fn = () =>
            setMode(btn.dataset.mode === "pull" ? "pull" : "orbit");
        btn.addEventListener("click", fn);
        return [btn, fn] as const;
    });
    const iterHandlers = iterButtons.map((btn) => {
        const fn = () => setIterations(Number(btn.dataset.iters));
        btn.addEventListener("click", fn);
        return [btn, fn] as const;
    });
    const dampingHandlers = dampingButtons.map((btn) => {
        const val = btn.dataset.damping;
        const preset: DampingPreset =
            val === "off" ||
            val === "minimal" ||
            val === "medium" ||
            val === "high"
                ? val
                : "low";
        const fn = () => setDamping(preset);
        btn.addEventListener("click", fn);
        return [btn, fn] as const;
    });
    const meshResHandlers = meshResButtons.map((btn) => {
        const res = btn.dataset.meshRes ?? "3k";
        const fn = () => setMeshRes(res);
        btn.addEventListener("click", fn);
        return [btn, fn] as const;
    });
    const youngHandlers = youngButtons.map((btn) => {
        const fn = () => setYoungModulus(Number(btn.dataset.young));
        btn.addEventListener("click", fn);
        return [btn, fn] as const;
    });

    // Visibility & IntersectionObserver (lazy load + auto-pause when off-screen)
    const io = new IntersectionObserver(
        (entries) => {
            inViewport = entries.some((e) => e.isIntersecting);
            if (inViewport && !initialized && !initializing) {
                void initWebGPU();
            }
            resumeVisibleWork();
        },
        { rootMargin: "240px 0px" },
    );
    io.observe(root);

    function startSimulation() {
        if (gpuBusy || swapping || !initialized || !solver || !device) return;
        const p = advanceSimulation().finally(() => {
            if (simLoopPromise === p) simLoopPromise = null;
        });
        simLoopPromise = p;
    }

    function resumeVisibleWork() {
        updatePlayUI();
        requestRender();
        startSimulation();
    }
    document.addEventListener("visibilitychange", resumeVisibleWork);

    // 2-in-flight GPU pipelining + multi-step command batching: submits the next
    // chunk before awaiting the previous one so the GPU stays saturated while
    // keeping individual submissions short (~10 ms) for responsive UI & camera.
    async function advanceSimulation() {
        if (gpuBusy || swapping || !initialized || !solver || !device) return;
        gpuBusy = true;

        type BatchMeta = {
            generation: number;
            t0: number;
            iterationsRun: number;
            stepsCompleted: number;
        };

        const shouldContinue = () =>
            !destroyed &&
            !failed &&
            !swapping &&
            inViewport &&
            !document.hidden &&
            (!userPaused || singleStepRequested || solver!.isMidStep);

        const updatePacing = (meta: BatchMeta) => {
            if (meta.generation !== resetGeneration) return;
            const now = performance.now();
            const sliceMs = Math.max(0.5, now - Math.max(meta.t0, lastDoneTime));
            lastDoneTime = now;
            const msPerIter = sliceMs / Math.max(1, meta.iterationsRun);
            emaMsPerIter =
                emaMsPerIter === 0
                    ? msPerIter
                    : emaMsPerIter * 0.8 + msPerIter * 0.2;
            chunkSize = Math.max(
                1,
                Math.min(20, Math.round(10 / Math.max(0.15, emaMsPerIter))),
            );
            if (meta.stepsCompleted > 0) {
                if (perfWindowStart === 0) {
                    perfWindowStart = now;
                    perfWindowSteps = 0;
                } else {
                    perfWindowSteps += meta.stepsCompleted;
                    const winMs = now - perfWindowStart;
                    if (winMs >= 250) {
                        const sps = (1000 * perfWindowSteps) / winMs;
                        emaStepsPerSec =
                            emaStepsPerSec === 0
                                ? sps
                                : emaStepsPerSec * 0.6 + sps * 0.4;
                        perfWindowStart = now;
                        perfWindowSteps = 0;
                    }
                }
                if (now >= nextHudTime || userPaused) {
                    updateTelemetryUI();
                    nextHudTime = now + 100;
                }
            }
        };

        let prevDone: Promise<void> | null = null;
        let prevMeta: BatchMeta | null = null;
        let wallSyncTime = performance.now();
        let wallSyncStep = solver.stepCount;
        let lastSyncGen = resetGeneration;

        try {
            while (shouldContinue()) {
                const generation = resetGeneration;
                if (generation !== lastSyncGen) {
                    wallSyncTime = performance.now();
                    wallSyncStep = solver.stepCount;
                    lastSyncGen = generation;
                }

                // Cap simulation speed at 1.0x real time (300 steps/s) so fast GPUs
                // keep natural Earth gravity instead of fast-forwarding interactive physics.
                let dueSteps = 4;
                if (!singleStepRequested && !userPaused && !solver.isMidStep) {
                    const stepMs = solver.params.timestep * 1000;
                    const now = performance.now();
                    dueSteps =
                        wallSyncStep +
                        Math.floor((now - wallSyncTime) / stepMs) -
                        solver.stepCount;
                    if (dueSteps <= 0) {
                        if (prevDone && prevMeta) {
                            await prevDone;
                            if (destroyed || failed) return;
                            updatePacing(prevMeta);
                            prevDone = null;
                            prevMeta = null;
                        }
                        const nextDueMs =
                            wallSyncTime +
                            (solver.stepCount - wallSyncStep + 1) * stepMs;
                        const waitMs = Math.max(
                            1,
                            Math.min(12, nextDueMs - performance.now()),
                        );
                        await new Promise<void>((resolve) =>
                            window.setTimeout(resolve, waitMs),
                        );
                        continue;
                    }
                    if (dueSteps > 24) {
                        wallSyncTime = now;
                        wallSyncStep = solver.stepCount;
                        dueSteps = 4;
                    }
                }

                const t0 = performance.now();
                const endStep = Number.isFinite(endTime)
                    ? Math.round(endTime / solver.params.timestep)
                    : Infinity;
                const stepsLeft = Math.max(1, endStep - solver.stepCount);
                const maxSteps =
                    singleStepRequested || userPaused || solver.needsPerStepUniform
                        ? 1
                        : Math.min(4, dueSteps, stepsLeft);
                const iterBudget =
                    maxSteps === 1
                        ? Math.min(chunkSize, solver.remainingIterations)
                        : chunkSize;

                const willHitEnd =
                    Number.isFinite(endStep) &&
                    solver.stepCount + maxSteps >= endStep;
                const sample =
                    t0 >= nextDiagnosticTime ||
                    userPaused ||
                    singleStepRequested ||
                    willHitEnd;

                if (!firstStepChecked) device.pushErrorScope("validation");
                const { stepsCompleted, iterationsRun } = solver.advanceSteps(
                    iterBudget,
                    maxSteps,
                    sample,
                );
                if (stepsCompleted > 0) {
                    if (sample) nextDiagnosticTime = t0 + 250;
                    singleStepRequested = false;
                    if (Number.isFinite(endStep) && solver.stepCount >= endStep) {
                        userPaused = true;
                        pausedAtEnd = true;
                        updatePlayUI();
                    }
                    requestRender();
                }

                if (!firstStepChecked) {
                    firstStepChecked = true;
                    const err = await device.popErrorScope();
                    if (err) throw new Error(err.message);
                }

                const curDone = device.queue.onSubmittedWorkDone();
                const curMeta: BatchMeta = {
                    generation,
                    t0,
                    iterationsRun,
                    stepsCompleted,
                };

                // Await previous chunk while GPU works on the chunk we just submitted
                if (prevDone && prevMeta) {
                    await prevDone;
                    if (destroyed || failed) return;
                    updatePacing(prevMeta);
                }
                prevDone = curDone;
                prevMeta = curMeta;

                if (!shouldContinue()) {
                    await prevDone;
                    if (destroyed || failed) return;
                    updatePacing(prevMeta);
                    prevDone = null;
                    prevMeta = null;
                }
            }

            if (prevDone && prevMeta) {
                await prevDone;
                if (!destroyed && !failed) {
                    updatePacing(prevMeta);
                }
            }
        } catch (err) {
            if (!destroyed)
                showFallback(
                    `WebGPU runtime error: ${err instanceof Error ? err.message : err}`,
                );
        } finally {
            gpuBusy = false;
        }
    }

    function requestRender() {
        if (
            !rafId &&
            initialized &&
            !swapping &&
            !destroyed &&
            !failed &&
            inViewport &&
            !document.hidden
        ) {
            rafId = window.requestAnimationFrame(renderFrame);
        }
    }

    function renderFrame() {
        rafId = 0;
        if (
            !renderer ||
            !solver ||
            swapping ||
            destroyed ||
            failed ||
            !inViewport ||
            document.hidden
        )
            return;

        // Smooth camera damping (critically damped exponential ease)
        const lerp = 0.22;
        const dAz = camTarget.azimuth - cam.azimuth;
        const dEl = camTarget.elevation - cam.elevation;
        const dDist = camTarget.distance - cam.distance;
        if (
            Math.abs(dAz) > 1e-4 ||
            Math.abs(dEl) > 1e-4 ||
            Math.abs(dDist) > 1e-4
        ) {
            cam.azimuth += dAz * lerp;
            cam.elevation += dEl * lerp;
            cam.distance += dDist * lerp;
            requestRender();
        }

        // Keep pull tether anchor visually near target while pulling
        if (solver.grab.active) {
            renderer.grabAnchor[0] =
                renderer.grabAnchor[0] * 0.85 + solver.grab.target[0] * 0.15;
            renderer.grabAnchor[1] =
                renderer.grabAnchor[1] * 0.85 + solver.grab.target[1] * 0.15;
            renderer.grabAnchor[2] =
                renderer.grabAnchor[2] * 0.85 + solver.grab.target[2] * 0.15;
        }
        renderer.render(cam, canvasW, canvasH, isDark);
    }

    return () => {
        destroyed = true;
        window.cancelAnimationFrame(rafId);
        io.disconnect();
        ro.disconnect();
        darkMql.removeEventListener("change", onThemeChange);
        document.removeEventListener("visibilitychange", resumeVisibleWork);
        canvas.removeEventListener("pointerdown", onPointerDown);
        canvas.removeEventListener("pointermove", onPointerMove);
        canvas.removeEventListener("pointerup", onPointerUp);
        canvas.removeEventListener("pointercancel", onPointerUp);
        canvas.removeEventListener("contextmenu", onContextMenu);
        canvas.removeEventListener("wheel", onWheel);
        canvas.removeEventListener("dblclick", onDblClick);
        playBtn.removeEventListener("click", onTogglePlay);
        stepBtn.removeEventListener("click", onStep);
        resetBtn.removeEventListener("click", onReset);
        resetViewBtn.removeEventListener("click", onResetView);
        zoomInBtn.removeEventListener("click", onZoomIn);
        zoomOutBtn.removeEventListener("click", onZoomOut);
        for (const [btn, fn] of modeHandlers)
            btn.removeEventListener("click", fn);
        for (const [btn, fn] of iterHandlers)
            btn.removeEventListener("click", fn);
        for (const [btn, fn] of dampingHandlers)
            btn.removeEventListener("click", fn);
        for (const [btn, fn] of meshResHandlers)
            btn.removeEventListener("click", fn);
        for (const [btn, fn] of youngHandlers)
            btn.removeEventListener("click", fn);
        // Destroy only this scene's buffers/attachments; keep the shared GPUDevice & pipelines alive
        renderer?.destroy();
        solver?.destroy();
    };
}
