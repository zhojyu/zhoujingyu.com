import {
    CLOTH_CLEARANCE,
    CLOTH_GAP,
    CLOTH_GRID,
    CLOTH_LAYERS,
    CLOTH_SIDE,
    SPHERE_RADIUS,
} from "./scenes";
import { buildIcosphere } from "./icosphere";
import { buildGraphCSR, buildSurfaceTopology } from "./mesh";

// Three disconnected triangle meshes. Only contact couples the different layers.
export function buildLayeredCloth() {
    const n = CLOTH_GRID;
    const perLayer = n * n;
    const vertexCount = CLOTH_LAYERS * perLayer;
    const restPositions = new Float32Array(3 * vertexCount);
    const faces = new Uint32Array(CLOTH_LAYERS * (n - 1) * (n - 1) * 6);
    let fi = 0;
    // Match meshgrid(indexing="ij") and the common diagonal in examples/scenes.py.
    for (let layer = 0; layer < CLOTH_LAYERS; layer++) {
        const height = 2 * SPHERE_RADIUS + CLOTH_CLEARANCE + layer * CLOTH_GAP;
        for (let x = 0; x < n; x++) {
            const px = (x / (n - 1) - 0.5) * CLOTH_SIDE;
            for (let z = 0; z < n; z++) {
                const i = layer * perLayer + x * n + z;
                restPositions[3 * i] = px;
                restPositions[3 * i + 1] = height;
                restPositions[3 * i + 2] = (z / (n - 1) - 0.5) * CLOTH_SIDE;
                if (x + 1 < n && z + 1 < n) {
                    faces[fi++] = i;
                    faces[fi++] = i + n + 1;
                    faces[fi++] = i + n;
                    faces[fi++] = i;
                    faces[fi++] = i + 1;
                    faces[fi++] = i + n + 1;
                }
            }
        }
    }
    return {
        scene: "cloth" as const,
        ...buildShell(restPositions, faces, 0.003),
        sphere: buildIcosphere(SPHERE_RADIUS, 3),
    };
}

// Express each rest triangle in its own tangent plane, including non-planar garments.
export function buildShell(
    restPositions: Float32Array,
    faces: Uint32Array,
    bending: number,
    density = 0.4,
) {
    const vertexCount = restPositions.length / 3;
    const surface = buildSurfaceTopology(vertexCount, faces);
    const { surfaceEdgesGlobal: edges, edgeOppsLocal: opposite } = surface;
    const faceCount = faces.length / 3;
    const edgeCount = surface.surfaceEdgeCount;

    // Count interior hinges upfront for flat typed-array allocation
    let hingeCount = 0;
    for (let e = 0; e < edgeCount; e++) {
        if (opposite[4 * e + 1] !== 0xffffffff) hingeCount++;
    }
    const elementCount = faceCount + hingeCount;
    const indices = new Uint32Array(elementCount * 4);
    const weights = new Float32Array(elementCount);
    const inverseRest = new Float32Array(faceCount * 4);
    const vertexMass = new Float32Array(vertexCount);
    const incidenceCount = new Uint32Array(vertexCount);
    const keys = new Float64Array(edgeCount);

    let elem = 0;
    for (let f = 0; f < faceCount; f++) {
        const i = faces[3 * f];
        const j = faces[3 * f + 1];
        const k = faces[3 * f + 2];
        const ax = restPositions[3 * j] - restPositions[3 * i];
        const ay = restPositions[3 * j + 1] - restPositions[3 * i + 1];
        const az = restPositions[3 * j + 2] - restPositions[3 * i + 2];
        const bx = restPositions[3 * k] - restPositions[3 * i];
        const by = restPositions[3 * k + 1] - restPositions[3 * i + 1];
        const bz = restPositions[3 * k + 2] - restPositions[3 * i + 2];
        const len = Math.hypot(ax, ay, az);
        const along = (ax * bx + ay * by + az * bz) / len;
        const across =
            Math.hypot(
                ay * bz - az * by,
                az * bx - ax * bz,
                ax * by - ay * bx,
            ) / len;
        const area = 0.5 * len * across;

        const rOff = 4 * f;
        inverseRest[rOff] = 1 / len;
        inverseRest[rOff + 1] = 0;
        inverseRest[rOff + 2] = -along / (len * across);
        inverseRest[rOff + 3] = 1 / across;

        const iOff = 4 * elem;
        indices[iOff] = i;
        indices[iOff + 1] = j;
        indices[iOff + 2] = k;
        indices[iOff + 3] = i; // four gradient slots per element
        weights[elem] = area;
        elem++;

        incidenceCount[i]++;
        incidenceCount[j]++;
        incidenceCount[k]++;
        const dm = (density * area) / 3;
        vertexMass[i] += dm;
        vertexMass[j] += dm;
        vertexMass[k] += dm;
    }

    for (let e = 0; e < edgeCount; e++) {
        const a = edges[2 * e];
        const b = edges[2 * e + 1];
        keys[e] = a * vertexCount + b;
        if (opposite[4 * e + 1] === 0xffffffff) continue;
        const length = Math.hypot(
            restPositions[3 * a] - restPositions[3 * b],
            restPositions[3 * a + 1] - restPositions[3 * b + 1],
            restPositions[3 * a + 2] - restPositions[3 * b + 2],
        );
        const o0 = surface.surfaceIds[opposite[4 * e]];
        const o1 = surface.surfaceIds[opposite[4 * e + 1]];
        const iOff = 4 * elem;
        indices[iOff] = o0;
        indices[iOff + 1] = o1;
        indices[iOff + 2] = a;
        indices[iOff + 3] = b;
        weights[elem] = bending * length;
        elem++;

        incidenceCount[o0]++;
        incidenceCount[o1]++;
        incidenceCount[a]++;
        incidenceCount[b]++;
    }

    const rowPtr = new Uint32Array(vertexCount + 1);
    for (let i = 0; i < vertexCount; i++) {
        rowPtr[i + 1] = rowPtr[i] + incidenceCount[i];
    }
    const cursor = new Uint32Array(rowPtr.subarray(0, vertexCount));
    const corners = new Uint32Array(rowPtr[vertexCount]);
    for (let e = 0; e < elementCount; e++) {
        const base = 4 * e;
        const count = e < faceCount ? 3 : 4;
        for (let c = 0; c < count; c++) {
            const v = indices[base + c];
            corners[cursor[v]++] = base + c;
        }
    }

    return {
        vertexCount,
        restPositions,
        vertexMass,
        tetCount: 0,
        shell: {
            indices,
            inverseRest,
            weights,
            rowPtr,
            corners,
        },
        ...surface,
        ...buildGraphCSR(vertexCount, keys),
    };
}
