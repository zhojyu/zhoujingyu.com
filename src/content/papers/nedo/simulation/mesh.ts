// Builds tetrahedral mechanics, GNN graph CSR, and surface contact topology
// using flat typed arrays (zero per-element heap allocations).

import type { RawMeshAsset } from "./assets";

export interface BuiltTetMesh {
    scene: "ball";
    vertexCount: number;
    tetCount: number;
    surfaceVertexCount: number;
    surfaceFaceCount: number;
    surfaceEdgeCount: number;
    graphDirectedEdgeCount: number;
    totalVolume: number;
    totalMass: number;

    restPositions: Float32Array; // [N * 3]
    tets: Uint32Array; // [T * 4]
    tetDmInv: Float32Array; // [T * 9], 3x3 column-major per tet (matches WGSL mat3x3)
    tetVolume: Float32Array; // [T]
    vertexMass: Float32Array; // [N] (at density 1000 kg/m^3)
    vertexVolume: Float32Array; // [N]

    // Deterministic gather: vertex -> incident (tetId << 2) | corner
    vTetRowPtr: Uint32Array; // [N + 1]
    vTetCorner: Uint32Array; // [T * 4]

    // GNN 1-ring graph over all tet edges (both directions + self-loops)
    graphRowPtr: Uint32Array; // [N + 1]
    graphSrc: Uint32Array; // [2 * E_graph + N]

    // Boundary surface mesh
    surfaceIds: Uint32Array; // [N_surf] -> global vertex id
    surfaceFacesGlobal: Uint32Array; // [F * 3] outward winding, global vertex ids
    surfaceFacesLocal: Uint32Array; // [F * 3] outward winding, local surface vertex ids
    surfaceEdgesGlobal: Uint32Array; // [E_surf * 2] global vertex ids
    surfaceEdgesLocal: Uint32Array; // [E_surf * 2] local surface vertex ids

    // Exact 2-ring topological contact filter tables (in local surface vertex ids)
    surfAdjRowPtr: Uint32Array; // [N_surf + 1]
    surfAdjNeighbors: Uint32Array; // [2 * E_surf], sorted per surface vertex
    edgeOppsLocal: Uint32Array; // [E_surf * 4], up to 4 opposite local surface vertices (0xFFFFFFFF sentinel)

    // Deterministic smooth normal gather: local surface vertex -> incident face indices
    surfVFaceRowPtr: Uint32Array; // [N_surf + 1]
    surfVFaceIds: Uint32Array; // [F * 3]
}

// Nearby rest-space centroids tend to stay close during deformation. Their
// Morton order groups nearby queries and primitives; the GPU refits all bounds.
export function orderSurfacePrimitives(
    positions: Float32Array,
    primitives: Uint32Array,
    corners: 1 | 2 | 3,
): Uint32Array {
    const count = primitives.length / corners;
    const order = new Uint32Array(count);
    const keys = new Uint32Array(count);
    for (let axis = 0; axis < 3; axis++) {
        let min = Infinity,
            max = -Infinity;
        for (let i = axis; i < positions.length; i += 3) {
            min = Math.min(min, positions[i]);
            max = Math.max(max, positions[i]);
        }
        const scale = max > min ? 1023 / (max - min) : 0;
        for (let i = 0; i < count; i++) {
            let sum = 0;
            for (let j = 0; j < corners; j++) {
                sum += positions[primitives[i * corners + j] * 3 + axis];
            }
            const coord = Math.round((sum / corners - min) * scale);
            for (let bit = 0; bit < 10; bit++) {
                keys[i] |= ((coord >>> bit) & 1) << (bit * 3 + axis);
            }
        }
    }
    for (let i = 0; i < count; i++) order[i] = i;
    return order.sort((a, b) => keys[a] - keys[b]);
}

function nextPow2(n: number): number {
    let p = 1;
    while (p < n) p <<= 1;
    return p;
}

export function buildTetMesh(
    raw: RawMeshAsset,
    density = 1000.0,
): BuiltTetMesh {
    const N = raw.vertexCount;
    const T = raw.tetCount;
    const pos = raw.restPositions;
    const tets = raw.tets;

    // 1. Tetrahedral Dm_inv (column-major), volume, vertex_volume, vertex_mass, and vertex->tet CSR
    const tetDmInv = new Float32Array(T * 9);
    const tetVolume = new Float32Array(T);
    const vertexVolume = new Float32Array(N);
    const vTetCount = new Uint32Array(N);
    let totalVolume = 0;

    for (let t = 0; t < T; t++) {
        const ti = t * 4;
        const i = tets[ti];
        const j = tets[ti + 1];
        const k = tets[ti + 2];
        const l = tets[ti + 3];

        vTetCount[i]++;
        vTetCount[j]++;
        vTetCount[k]++;
        vTetCount[l]++;

        const ix = pos[i * 3],
            iy = pos[i * 3 + 1],
            iz = pos[i * 3 + 2];
        // Columns of Dm: c0 = xj - xi, c1 = xk - xi, c2 = xl - xi (float64 for exact inversion)
        const c0x = pos[j * 3] - ix,
            c0y = pos[j * 3 + 1] - iy,
            c0z = pos[j * 3 + 2] - iz;
        const c1x = pos[k * 3] - ix,
            c1y = pos[k * 3 + 1] - iy,
            c1z = pos[k * 3 + 2] - iz;
        const c2x = pos[l * 3] - ix,
            c2y = pos[l * 3 + 1] - iy,
            c2z = pos[l * 3 + 2] - iz;

        // Cofactors (rows of adjugate): r0 = c1 x c2, r1 = c2 x c0, r2 = c0 x c1
        const r0x = c1y * c2z - c1z * c2y;
        const r0y = c1z * c2x - c1x * c2z;
        const r0z = c1x * c2y - c1y * c2x;

        const r1x = c2y * c0z - c2z * c0y;
        const r1y = c2z * c0x - c2x * c0z;
        const r1z = c2x * c0y - c2y * c0x;

        const r2x = c0y * c1z - c0z * c1y;
        const r2y = c0z * c1x - c0x * c1z;
        const r2z = c0x * c1y - c0y * c1x;

        const det = c0x * r0x + c0y * r0y + c0z * r0z;
        const vol = det / 6.0;
        if (vol <= 0) {
            throw new Error(`Non-positive rest tet volume at tet ${t}: ${vol}`);
        }
        tetVolume[t] = vol;
        totalVolume += vol;
        const qv = vol * 0.25;
        vertexVolume[i] += qv;
        vertexVolume[j] += qv;
        vertexVolume[k] += qv;
        vertexVolume[l] += qv;

        // Dm_inv rows are r0/det, r1/det, r2/det.
        // Store in column-major order: col0 = (r0x, r1x, r2x)/det, col1 = (r0y, r1y, r2y)/det, col2 = (r0z, r1z, r2z)/det
        const invDet = 1.0 / det;
        const o = t * 9;
        tetDmInv[o] = r0x * invDet;
        tetDmInv[o + 1] = r1x * invDet;
        tetDmInv[o + 2] = r2x * invDet;
        tetDmInv[o + 3] = r0y * invDet;
        tetDmInv[o + 4] = r1y * invDet;
        tetDmInv[o + 5] = r2y * invDet;
        tetDmInv[o + 6] = r0z * invDet;
        tetDmInv[o + 7] = r1z * invDet;
        tetDmInv[o + 8] = r2z * invDet;
    }

    const vertexMass = new Float32Array(N);
    for (let i = 0; i < N; i++) {
        vertexMass[i] = vertexVolume[i] * density;
    }

    const vTetRowPtr = new Uint32Array(N + 1);
    for (let i = 0; i < N; i++) {
        vTetRowPtr[i + 1] = vTetRowPtr[i] + vTetCount[i];
    }
    const vTetCursor = new Uint32Array(vTetRowPtr.subarray(0, N));
    const vTetCorner = new Uint32Array(T * 4);
    for (let t = 0; t < T; t++) {
        const ti = t * 4;
        for (let c = 0; c < 4; c++) {
            const v = tets[ti + c];
            vTetCorner[vTetCursor[v]++] = (t << 2) | c;
        }
    }

    // 2. Build unique tet graph edges (both directions + self-loops) as CSR
    // Encode undirected edge (u < v) as float64 key = u * N + v (exact for N <= 9e7)
    const rawGraphKeys = new Float64Array(T * 6);
    let gIdx = 0;
    for (let t = 0; t < T; t++) {
        const ti = t * 4;
        const a = tets[ti],
            b = tets[ti + 1],
            c = tets[ti + 2],
            d = tets[ti + 3];
        rawGraphKeys[gIdx++] = a < b ? a * N + b : b * N + a;
        rawGraphKeys[gIdx++] = a < c ? a * N + c : c * N + a;
        rawGraphKeys[gIdx++] = a < d ? a * N + d : d * N + a;
        rawGraphKeys[gIdx++] = b < c ? b * N + c : c * N + b;
        rawGraphKeys[gIdx++] = b < d ? b * N + d : d * N + b;
        rawGraphKeys[gIdx++] = c < d ? c * N + d : d * N + c;
    }
    const graph = buildGraphCSR(N, rawGraphKeys);

    // 3. Extract outward-oriented boundary faces (faces appearing in exactly 1 tet)
    // Outward winding per TetModelBuilder: [0,2,1], [0,3,2], [0,1,3], [1,2,3]
    const totalTetFaces = T * 4;
    const hashSize = nextPow2(totalTetFaces * 2);
    const hashMask = hashSize - 1;
    const hS0 = new Uint32Array(hashSize);
    const hS1 = new Uint32Array(hashSize);
    const hS2 = new Uint32Array(hashSize);
    const hOrig0 = new Uint32Array(hashSize);
    const hOrig1 = new Uint32Array(hashSize);
    const hOrig2 = new Uint32Array(hashSize);
    const hCount = new Uint8Array(hashSize);

    const insertFace = (a: number, b: number, c: number) => {
        let s0 = a,
            s1 = b,
            s2 = c;
        if (s0 > s1) {
            const tmp = s0;
            s0 = s1;
            s1 = tmp;
        }
        if (s1 > s2) {
            const tmp = s1;
            s1 = s2;
            s2 = tmp;
        }
        if (s0 > s1) {
            const tmp = s0;
            s0 = s1;
            s1 = tmp;
        }
        let slot =
            ((Math.imul(s0, 73856093) ^
                Math.imul(s1, 19349663) ^
                Math.imul(s2, 83492791)) >>>
                0) &
            hashMask;
        while (true) {
            const cnt = hCount[slot];
            if (cnt === 0) {
                hCount[slot] = 1;
                hS0[slot] = s0;
                hS1[slot] = s1;
                hS2[slot] = s2;
                hOrig0[slot] = a;
                hOrig1[slot] = b;
                hOrig2[slot] = c;
                return;
            }
            if (hS0[slot] === s0 && hS1[slot] === s1 && hS2[slot] === s2) {
                hCount[slot] = 2;
                return;
            }
            slot = (slot + 1) & hashMask;
        }
    };

    for (let t = 0; t < T; t++) {
        const ti = t * 4;
        const a = tets[ti],
            b = tets[ti + 1],
            c = tets[ti + 2],
            d = tets[ti + 3];
        insertFace(a, c, b);
        insertFace(a, d, c);
        insertFace(a, b, d);
        insertFace(b, c, d);
    }

    const F = hCount.reduce((n, count) => n + Number(count === 1), 0);
    const surfaceFacesGlobal = new Uint32Array(F * 3);
    let offset = 0;
    for (let slot = 0; slot < hashSize; slot++) {
        if (hCount[slot] !== 1) continue;
        surfaceFacesGlobal[offset++] = hOrig0[slot];
        surfaceFacesGlobal[offset++] = hOrig1[slot];
        surfaceFacesGlobal[offset++] = hOrig2[slot];
    }
    return {
        scene: "ball",
        vertexCount: N,
        tetCount: T,
        restPositions: pos,
        tets,
        tetDmInv,
        tetVolume,
        vertexMass,
        vertexVolume,
        vTetRowPtr,
        vTetCorner,
        totalVolume,
        totalMass: totalVolume * density,
        ...graph,
        ...buildSurfaceTopology(N, surfaceFacesGlobal),
    };
}

export function buildGraphCSR(N: number, rawGraphKeys: Float64Array) {
    rawGraphKeys.sort();

    // Count unique undirected edges and vertex degrees (starting at 1 for self-loop)
    const graphDeg = new Uint32Array(N);
    graphDeg.fill(1);
    let uniqueEdgeCount = 0;
    let prevKey = -1;
    for (let i = 0; i < rawGraphKeys.length; i++) {
        const key = rawGraphKeys[i];
        if (key !== prevKey) {
            prevKey = key;
            uniqueEdgeCount++;
            const u = Math.floor(key / N);
            const v = key - u * N;
            graphDeg[u]++;
            graphDeg[v]++;
        }
    }

    const graphRowPtr = new Uint32Array(N + 1);
    for (let i = 0; i < N; i++) {
        graphRowPtr[i + 1] = graphRowPtr[i] + graphDeg[i];
    }
    const graphDirectedEdgeCount = graphRowPtr[N];
    const graphSrc = new Uint32Array(graphDirectedEdgeCount);
    const graphCursor = new Uint32Array(graphRowPtr.subarray(0, N));

    // Self-loops
    for (let i = 0; i < N; i++) {
        graphSrc[graphCursor[i]++] = i;
    }
    // Directed edges in both directions
    prevKey = -1;
    for (let i = 0; i < rawGraphKeys.length; i++) {
        const key = rawGraphKeys[i];
        if (key !== prevKey) {
            prevKey = key;
            const u = Math.floor(key / N);
            const v = key - u * N;
            graphSrc[graphCursor[u]++] = v;
            graphSrc[graphCursor[v]++] = u;
        }
    }
    // Sort each vertex's neighbor list for cache-friendly coalesced reads
    for (let i = 0; i < N; i++) {
        graphSrc.subarray(graphRowPtr[i], graphRowPtr[i + 1]).sort();
    }

    return { graphRowPtr, graphSrc, graphDirectedEdgeCount };
}

export function buildSurfaceTopology(
    N: number,
    surfaceFacesGlobal: Uint32Array,
) {
    const F = surfaceFacesGlobal.length / 3;
    const isSurfaceVert = new Uint8Array(N);
    for (const v of surfaceFacesGlobal) isSurfaceVert[v] = 1;
    // Build global <-> local surface vertex mapping (preserving ascending global order)
    let N_surf = 0;
    for (let i = 0; i < N; i++) {
        if (isSurfaceVert[i]) N_surf++;
    }
    const surfaceIds = new Uint32Array(N_surf);
    const globalToSurf = new Int32Array(N);
    globalToSurf.fill(-1);
    let si = 0;
    for (let i = 0; i < N; i++) {
        if (isSurfaceVert[i]) {
            surfaceIds[si] = i;
            globalToSurf[i] = si;
            si++;
        }
    }

    const surfaceFacesLocal = new Uint32Array(F * 3);
    const surfVFaceCount = new Uint32Array(N_surf);
    for (let i = 0; i < surfaceFacesGlobal.length; i++) {
        const local = globalToSurf[surfaceFacesGlobal[i]];
        surfaceFacesLocal[i] = local;
        surfVFaceCount[local]++;
    }

    // Surface vertex -> face CSR (for smooth normal computation)
    const surfVFaceRowPtr = new Uint32Array(N_surf + 1);
    for (let i = 0; i < N_surf; i++) {
        surfVFaceRowPtr[i + 1] = surfVFaceRowPtr[i] + surfVFaceCount[i];
    }
    const surfVFaceCursor = new Uint32Array(
        surfVFaceRowPtr.subarray(0, N_surf),
    );
    const surfVFaceIds = new Uint32Array(F * 3);
    for (let f = 0; f < F; f++) {
        const la = surfaceFacesLocal[f * 3];
        const lb = surfaceFacesLocal[f * 3 + 1];
        const lc = surfaceFacesLocal[f * 3 + 2];
        surfVFaceIds[surfVFaceCursor[la]++] = f;
        surfVFaceIds[surfVFaceCursor[lb]++] = f;
        surfVFaceIds[surfVFaceCursor[lc]++] = f;
    }

    // 4. Extract unique boundary edges + opposite vertices (for O(1) 2-ring EE exempt filter)
    const eHashSize = nextPow2(F * 4);
    const eHashMask = eHashSize - 1;
    const eU = new Uint32Array(eHashSize);
    const eV = new Uint32Array(eHashSize);
    const eOppCnt = new Uint8Array(eHashSize);
    const eOpp0 = new Uint32Array(eHashSize);
    const eOpp1 = new Uint32Array(eHashSize);
    const eOpp2 = new Uint32Array(eHashSize);
    const eOpp3 = new Uint32Array(eHashSize);

    const insertSurfEdge = (a: number, b: number, opp: number) => {
        const u = a < b ? a : b;
        const v = a < b ? b : a;
        let slot =
            ((Math.imul(u, 73856093) ^ Math.imul(v, 19349663)) >>> 0) &
            eHashMask;
        while (true) {
            const cnt = eOppCnt[slot];
            if (cnt === 0) {
                eU[slot] = u;
                eV[slot] = v;
                eOpp0[slot] = opp;
                eOpp1[slot] = 0xffffffff;
                eOpp2[slot] = 0xffffffff;
                eOpp3[slot] = 0xffffffff;
                eOppCnt[slot] = 1;
                return;
            }
            if (eU[slot] === u && eV[slot] === v) {
                if (cnt === 1) eOpp1[slot] = opp;
                else if (cnt === 2) eOpp2[slot] = opp;
                else if (cnt === 3) eOpp3[slot] = opp;
                if (cnt < 4) eOppCnt[slot] = cnt + 1;
                return;
            }
            slot = (slot + 1) & eHashMask;
        }
    };

    for (let f = 0; f < F; f++) {
        const la = surfaceFacesLocal[f * 3];
        const lb = surfaceFacesLocal[f * 3 + 1];
        const lc = surfaceFacesLocal[f * 3 + 2];
        insertSurfEdge(la, lb, lc);
        insertSurfEdge(lb, lc, la);
        insertSurfEdge(lc, la, lb);
    }

    let E_surf = 0;
    const surfAdjDeg = new Uint32Array(N_surf);
    for (let slot = 0; slot < eHashSize; slot++) {
        if (eOppCnt[slot] > 0) {
            E_surf++;
            surfAdjDeg[eU[slot]]++;
            surfAdjDeg[eV[slot]]++;
        }
    }

    const surfaceEdgesLocal = new Uint32Array(E_surf * 2);
    const surfaceEdgesGlobal = new Uint32Array(E_surf * 2);
    const edgeOppsLocal = new Uint32Array(E_surf * 4);

    const surfAdjRowPtr = new Uint32Array(N_surf + 1);
    for (let i = 0; i < N_surf; i++) {
        surfAdjRowPtr[i + 1] = surfAdjRowPtr[i] + surfAdjDeg[i];
    }
    const surfAdjCursor = new Uint32Array(surfAdjRowPtr.subarray(0, N_surf));
    const surfAdjNeighbors = new Uint32Array(E_surf * 2);

    let eOut = 0;
    for (let slot = 0; slot < eHashSize; slot++) {
        if (eOppCnt[slot] > 0) {
            const u = eU[slot];
            const v = eV[slot];
            surfaceEdgesLocal[eOut * 2] = u;
            surfaceEdgesLocal[eOut * 2 + 1] = v;
            surfaceEdgesGlobal[eOut * 2] = surfaceIds[u];
            surfaceEdgesGlobal[eOut * 2 + 1] = surfaceIds[v];
            edgeOppsLocal[eOut * 4] = eOpp0[slot];
            edgeOppsLocal[eOut * 4 + 1] = eOpp1[slot];
            edgeOppsLocal[eOut * 4 + 2] = eOpp2[slot];
            edgeOppsLocal[eOut * 4 + 3] = eOpp3[slot];

            surfAdjNeighbors[surfAdjCursor[u]++] = v;
            surfAdjNeighbors[surfAdjCursor[v]++] = u;
            eOut++;
        }
    }

    for (let i = 0; i < N_surf; i++) {
        surfAdjNeighbors
            .subarray(surfAdjRowPtr[i], surfAdjRowPtr[i + 1])
            .sort();
    }

    return {
        surfaceVertexCount: N_surf,
        surfaceFaceCount: F,
        surfaceEdgeCount: E_surf,
        surfaceIds,
        surfaceFacesGlobal,
        surfaceFacesLocal,
        surfaceEdgesGlobal,
        surfaceEdgesLocal,
        surfAdjRowPtr,
        surfAdjNeighbors,
        edgeOppsLocal,
        surfVFaceRowPtr,
        surfVFaceIds,
    };
}
