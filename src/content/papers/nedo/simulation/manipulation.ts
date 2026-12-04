// Interactive T-shirt folding scene ("Manipulation") on a centered tabletop.
// Tabletop contact is resolved analytically in WGSL; the resampled garment
// mesh is loaded from assets/manipulation_{2k,3k,4k}.nedo.

import { fetchGzippedBinary } from "./assets";
import { TABLE_HALF_X, TABLE_HALF_Z, TABLE_TOP_Y } from "./scenes";
import { buildShell } from "./shell-mesh";

function buildTableMesh() {
    const hx = TABLE_HALF_X;
    const top = TABLE_TOP_Y;
    const hz = TABLE_HALF_Z;

    // 6 flat-shaded faces (4 vertices each) with exact CCW outward winding
    const faces: Array<{
        normal: [number, number, number];
        corners: [
            [number, number, number],
            [number, number, number],
            [number, number, number],
            [number, number, number],
        ];
    }> = [
        {
            // +Y top
            normal: [0, 1, 0],
            corners: [
                [-hx, top, -hz],
                [-hx, top, hz],
                [hx, top, hz],
                [hx, top, -hz],
            ],
        },
        {
            // -Y bottom
            normal: [0, -1, 0],
            corners: [
                [-hx, 0, -hz],
                [hx, 0, -hz],
                [hx, 0, hz],
                [-hx, 0, hz],
            ],
        },
        {
            // +Z front
            normal: [0, 0, 1],
            corners: [
                [-hx, 0, hz],
                [hx, 0, hz],
                [hx, top, hz],
                [-hx, top, hz],
            ],
        },
        {
            // -Z back
            normal: [0, 0, -1],
            corners: [
                [hx, 0, -hz],
                [-hx, 0, -hz],
                [-hx, top, -hz],
                [hx, top, -hz],
            ],
        },
        {
            // +X right
            normal: [1, 0, 0],
            corners: [
                [hx, 0, hz],
                [hx, 0, -hz],
                [hx, top, -hz],
                [hx, top, hz],
            ],
        },
        {
            // -X left
            normal: [-1, 0, 0],
            corners: [
                [-hx, 0, -hz],
                [-hx, 0, hz],
                [-hx, top, hz],
                [-hx, top, -hz],
            ],
        },
    ];

    const renderVertices = new Float32Array(faces.length * 4 * 6);
    const indices = new Uint16Array(faces.length * 6);
    let vo = 0;
    let io = 0;
    for (let f = 0; f < faces.length; f++) {
        const { normal, corners } = faces[f];
        const base = f * 4;
        for (let c = 0; c < 4; c++) {
            const p = corners[c];
            renderVertices[vo++] = p[0];
            renderVertices[vo++] = p[1];
            renderVertices[vo++] = p[2];
            renderVertices[vo++] = normal[0];
            renderVertices[vo++] = normal[1];
            renderVertices[vo++] = normal[2];
        }
        indices[io++] = base;
        indices[io++] = base + 1;
        indices[io++] = base + 2;
        indices[io++] = base;
        indices[io++] = base + 2;
        indices[io++] = base + 3;
    }
    return { renderVertices, indices };
}

export async function loadManipulation(url: string, signal?: AbortSignal) {
    const buffer = await fetchGzippedBinary(url, signal);
    if (buffer.byteLength < 16) {
        throw new Error("Truncated manipulation scene asset");
    }
    const header = new Uint32Array(buffer, 0, 4);
    const [magic, version, verts, faces] = header;
    const expectedBytes = 16 + verts * 12 + faces * 6;
    if (
        magic !== 0x4e4d444e ||
        version !== 1 ||
        !verts ||
        !faces ||
        buffer.byteLength !== expectedBytes
    ) {
        throw new Error("Invalid manipulation scene asset");
    }
    const rest = new Float32Array(buffer, 16, verts * 3).slice();
    const tri16 = new Uint16Array(buffer, 16 + verts * 12, faces * 3);
    const triangles = new Uint32Array(tri16.length);
    for (let i = 0; i < tri16.length; i++) triangles[i] = tri16[i];

    // Scale hinge stiffness with sqrt(N) so physical flexural rigidity (proportional
    // to bending * edge_length) stays invariant across 2K / 3K / 4K meshes and
    // matches the original 6,436-vertex garment's bending = 0.001.
    const bending = 0.001 * Math.sqrt(verts / 6436);

    return {
        scene: "manipulation" as const,
        ...buildShell(rest, triangles, bending),
        table: buildTableMesh(),
    };
}
