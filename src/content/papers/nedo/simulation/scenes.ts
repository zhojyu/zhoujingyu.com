// Single source of truth for all NeDO WebGPU simulation scenes:
// - "manipulation": interactive T-shirt folding on an analytic tabletop
// - "cloth": three woven cloth sheets draping over a rotating sphere
// - "ball": volumetric Stable Neo-Hookean squishy ball

export type SimScene = "manipulation" | "cloth" | "ball";
export type InteractionMode = "orbit" | "pull";

export interface CameraState {
    target: [number, number, number];
    azimuth: number; // radians
    elevation: number; // radians
    distance: number; // meters
    fovY: number; // radians
}

// --- Cloth Sphere scene constants (matches examples/configs/cloth_sphere.yaml) ---
export const CLOTH_LAYERS = 3;
export const CLOTH_GRID = 31;
export const CLOTH_SIDE = 1.1;
export const CLOTH_GAP = 0.008;
export const CLOTH_CLEARANCE = 0.1;
export const SPHERE_RADIUS = 0.2;
export const CLOTH_GROUND_SIDE = 3.6;
export const CLOTH_GROUND_THICKNESS = 0.1;
export const SPIN_START = 1;
export const SPIN_DURATION = 2;
export const CLOTH_END_TIME = SPIN_START + SPIN_DURATION + 2;

export function sphereAngle(time: number): number {
    const t = Math.max(0, Math.min(1, (time - SPIN_START) / SPIN_DURATION));
    return 2 * Math.PI * t ** 3 * (10 + t * (-15 + 6 * t));
}

// --- Manipulation tabletop constants ---
export const TABLE_HALF_X = 0.4;
export const TABLE_HALF_Y = 0.1;
export const TABLE_HALF_Z = 0.4;
export const TABLE_TOP_Y = TABLE_HALF_Y * 2;
export const MANIP_DEFAULT_RES = "3k";

// --- Shared helpers ---
export function isShellScene(scene: SimScene): boolean {
    return scene !== "ball";
}

export function parseSimScene(value: string | undefined): SimScene {
    if (value === "manipulation" || value === "cloth" || value === "ball") {
        return value;
    }
    return "ball";
}

// --- Scene tab definitions ---
export interface SceneTabEntry {
    readonly scene: SimScene;
    readonly id: string;
    readonly legacyIds?: readonly string[];
    readonly label: string;
}

export const SCENE_TABS: readonly SceneTabEntry[] = [
    { scene: "manipulation", id: "manipulation", label: "Manipulation" },
    { scene: "cloth", id: "layered-cloth", label: "Cloth Sphere" },
    {
        scene: "ball",
        id: "squishy-ball",
        legacyIds: ["squishy-ball-heading"],
        label: "Squishy Ball",
    },
];

// --- Interaction constants ---
export const MAX_PULL_SPEED = 2.0; // m/s in simulation time

// --- Per-scene runtime & UI configuration ---
export interface SceneConfig {
    readonly scene: SimScene;
    readonly isShell: boolean;
    readonly defaultMode: InteractionMode;
    readonly endTime: number;
    readonly camera: CameraState;
    readonly shadowHalfExtent: number;
    readonly shadowCenterY: number;
    readonly pickRadius: number;
    readonly grabRadius: number;
    readonly ariaLabel: string;
    readonly pullTitle: string;
    readonly resetLabel: string;
    readonly motionStatLabel: string;
    readonly initialMotionStat: string;
    readonly initialMeshStat: string;
}

const DEFAULT_FOV_Y = (30.0 * Math.PI) / 180.0;
const CLOTH_VERTS = (CLOTH_LAYERS * CLOTH_GRID * CLOTH_GRID).toLocaleString();
const CLOTH_TRIS = (
    CLOTH_LAYERS *
    (CLOTH_GRID - 1) *
    (CLOTH_GRID - 1) *
    2
).toLocaleString();

export const SCENE_CONFIGS: Readonly<Record<SimScene, SceneConfig>> = {
    manipulation: {
        scene: "manipulation",
        isShell: true,
        defaultMode: "pull",
        endTime: Infinity,
        camera: {
            target: [0, 0.24, 0],
            azimuth: Math.PI - 0.12,
            elevation: 0.72,
            distance: 1.58,
            fovY: DEFAULT_FOV_Y,
        },
        shadowHalfExtent: 0.72,
        shadowCenterY: 0.24,
        pickRadius: 0.042,
        grabRadius: 0.018,
        ariaLabel:
            "Interactive T-shirt folding simulation on a tabletop using NeDO",
        pullTitle:
            "Drag the T-shirt to lift and fold; drag empty space or right-click to orbit",
        resetLabel: "Reset Shirt",
        motionStatLabel: "Peak speed",
        initialMotionStat: "0.00 m/s",
        initialMeshStat: "3,000 verts · 5,887 tris",
    },
    cloth: {
        scene: "cloth",
        isShell: true,
        defaultMode: "orbit",
        endTime: CLOTH_END_TIME,
        camera: {
            target: [0, 0.29, 0],
            azimuth: Math.atan2(2, 3),
            elevation: Math.atan2(1.2, Math.hypot(2, 3)),
            distance: 2.32,
            fovY: DEFAULT_FOV_Y,
        },
        shadowHalfExtent: 1.15,
        shadowCenterY: 0.25,
        pickRadius: 0.032,
        grabRadius: 0.022,
        ariaLabel:
            "Three square cloth layers falling onto a sphere that then turns once",
        pullTitle: "Pull the mesh by dragging (or hold Shift while dragging)",
        resetLabel: "Drop Again",
        motionStatLabel: "Sphere turn",
        initialMotionStat: "0° / 360°",
        initialMeshStat: `${CLOTH_VERTS} verts · ${CLOTH_TRIS} tris`,
    },
    ball: {
        scene: "ball",
        isShell: false,
        defaultMode: "orbit",
        endTime: Infinity,
        camera: {
            target: [0.0, 0.38, 0.0],
            azimuth: Math.atan2(1.06, 1.72),
            elevation: Math.asin(0.34 / Math.hypot(1.06, 0.34, 1.72)),
            distance: Math.hypot(1.06, 0.34, 1.72),
            fovY: DEFAULT_FOV_Y,
        },
        shadowHalfExtent: 0.72,
        shadowCenterY: 0.25,
        pickRadius: 0.025,
        grabRadius: 0.04,
        ariaLabel:
            "Interactive 3D WebGPU simulation of a volumetric squishy ball dropping onto the floor using NeDO",
        pullTitle: "Pull the mesh by dragging (or hold Shift while dragging)",
        resetLabel: "Drop Again",
        motionStatLabel: "Inverted tets",
        initialMotionStat: "0",
        initialMeshStat: "2,068 verts · 5,863 tets",
    },
};
