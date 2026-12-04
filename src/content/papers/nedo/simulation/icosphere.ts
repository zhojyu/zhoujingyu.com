// Subdivided icosphere mesh for rendering the rotating sphere in Cloth Sphere.
// Contact queries use an exact analytic sphere in WGSL, so no triangle BVH is needed.
export function buildIcosphere(radius: number, subdivisions: number) {
    const phi = (1 + Math.sqrt(5)) / 2;
    const unit = (
        x: number,
        y: number,
        z: number,
    ): [number, number, number] => {
        const length = Math.hypot(x, y, z);
        return [x / length, y / length, z / length];
    };
    const vertices: [number, number, number][] = [
        [-1, phi, 0],
        [1, phi, 0],
        [-1, -phi, 0],
        [1, -phi, 0],
        [0, -1, phi],
        [0, 1, phi],
        [0, -1, -phi],
        [0, 1, -phi],
        [phi, 0, -1],
        [phi, 0, 1],
        [-phi, 0, -1],
        [-phi, 0, 1],
    ].map(([x, y, z]) => unit(x, y, z));

    let faces: [number, number, number][] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    const midpoints = new Map<number, number>();
    const midpoint = (a: number, b: number) => {
        const key = a < b ? a * 65536 + b : b * 65536 + a;
        const cached = midpoints.get(key);
        if (cached !== undefined) return cached;
        const p = vertices[a];
        const q = vertices[b];
        const id =
            vertices.push(unit(p[0] + q[0], p[1] + q[1], p[2] + q[2])) - 1;
        midpoints.set(key, id);
        return id;
    };

    for (let s = 0; s < subdivisions; s++) {
        const next: [number, number, number][] = new Array(faces.length * 4);
        let out = 0;
        for (let i = 0; i < faces.length; i++) {
            const [a, b, c] = faces[i];
            const ab = midpoint(a, b);
            const bc = midpoint(b, c);
            const ca = midpoint(c, a);
            next[out++] = [a, ab, ca];
            next[out++] = [ab, b, bc];
            next[out++] = [ca, bc, c];
            next[out++] = [ab, bc, ca];
        }
        faces = next;
    }

    const indices = new Uint16Array(faces.length * 3);
    for (let i = 0; i < faces.length; i++) {
        const f = faces[i];
        indices[3 * i] = f[0];
        indices[3 * i + 1] = f[1];
        indices[3 * i + 2] = f[2];
    }

    const renderVertices = new Float32Array(vertices.length * 6);
    for (let i = 0; i < vertices.length; i++) {
        const [x, y, z] = vertices[i];
        const o = i * 6;
        renderVertices[o] = radius * x;
        renderVertices[o + 1] = radius * (1 + y);
        renderVertices[o + 2] = radius * z;
        renderVertices[o + 3] = x;
        renderVertices[o + 4] = y;
        renderVertices[o + 5] = z;
    }

    return { renderVertices, indices };
}
