# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "tetgen==0.8.4", "pyyaml==6.0.3"]
# ///
"""Build the 2K WebGPU asset from the Gaia volume. Run with uv run scripts/resample_squishy_ball.py."""

import argparse
import gzip
from pathlib import Path
import struct

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
import tetgen
import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "NeDO-Squishy-Ball"
OUTPUT = ROOT / "src/content/papers/nedo/simulation/assets/ball_2k.nedo"
TET_FACES = [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]


def signed_volumes(points, cells):
    edges = points[cells[:, 1:]] - points[cells[:, :1]]
    return np.linalg.det(edges) / 6


def read_gaia():
    vertices, cells = [], []
    source = REFERENCE / "runs/assets/sphere2-tentacles1-center85.t"
    with source.open() as rows:
        for line in rows:
            row = line.split()
            if row and row[0] == "Vertex":
                vertices.append(row[2:5])
            elif row and row[0] == "Tet":
                cells.append(row[2:6])
    vertices = np.asarray(vertices, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int32)
    faces = cells[:, TET_FACES].reshape(-1, 3)
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return (
        vertices,
        faces[first[counts == 1]],
        abs(signed_volumes(vertices, cells)).sum(),
    )


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def farthest_directions(directions, count):
    indices = [np.argmax(directions[:, 1])]
    distance = 1 - directions @ directions[indices[0]]
    for _ in range(1, count):
        index = np.argmax(distance)
        indices.append(index)
        distance = np.minimum(distance, 1 - directions @ directions[index])
    return indices


def outward_hull(points):
    faces = ConvexHull(points).simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    reverse = np.einsum("ij,ij->i", np.cross(b - a, c - a), a) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return faces


def sample_stalk(points, axis, core_radius, source_count, sample_count):
    # The Gaia stalks have six vertices per cross section. Sample two of their
    # actual rings and the tip. Align the hexagons before joining their sides.
    height = points @ axis
    middle = points[np.argsort(abs(height - 13.55))[:6]]
    shoulder = points[np.argsort(abs(height - 16.75))[:6]]
    tangent = unit(middle[0] - axis * (middle[0] @ axis))
    bitangent = np.cross(axis, tangent)

    def ordered(ring):
        return ring[np.argsort(np.arctan2(ring @ bitangent, ring @ tangent))]

    middle, shoulder = ordered(middle), ordered(shoulder)
    shoulder = min(
        (np.roll(shoulder, k, axis=0) for k in range(6)),
        key=lambda ring: np.sum((ring - middle) ** 2),
    )

    # A representative stalk carries the cross section of its share of the
    # original 980. Account for the coarser conical cap (one third cylinder volume).
    tip_height = height.max()
    source_length = 17.55 - core_radius + (tip_height - 17.55) / 3
    coarse_length = 16.75 - core_radius + (tip_height - 16.75) / 3
    width = np.sqrt((source_count / sample_count) * source_length / coarse_length)

    def widen(ring):
        axial = (ring @ axis[:, None]) * axis
        return axial + (ring - axial) * width

    base = core_radius * unit(axis * core_radius + (middle - middle.mean(0)) * width)
    return base, widen(middle), widen(shoulder), points[np.argmax(height)]


def resample(points, faces):
    radii = np.linalg.norm(points, axis=1)
    surface = np.unique(faces)
    # In Gaia source units the cavity radius is 8.5, the shell ends near
    # radius 10, and every stalk separates from its neighbors above 10.2.
    core_radius = np.median(
        radii[surface][(radii[surface] > 9) & (radii[surface] < 10.2)]
    )
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    used, inverse = np.unique(
        edges[np.all(radii[edges] > 10.2, axis=1)], return_inverse=True
    )
    a, b = inverse.reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(used), len(used)))
    count, component = connected_components(graph, directed=False)
    stalks = [points[used[component == i]] for i in range(count)]
    axes = unit(np.array([stalk.mean(0) for stalk in stalks]))
    chosen = farthest_directions(axes, 80)
    directions = axes[chosen]
    samples = [
        sample_stalk(stalks[i], axes[i], core_radius, count, len(chosen))
        for i in chosen
    ]

    # Close the smooth outer wall with a six-triangle cap at each attachment.
    # Each cap will be shared by the shell and the first stalk segment.
    bases = np.vstack([sample[0] for sample in samples])
    fill = core_radius * unit(directions[outward_hull(directions)].mean(1))
    wall = np.vstack((bases, fill))
    wall_faces = outward_hull(wall)
    caps = np.all(wall_faces < len(bases), axis=1) & np.all(
        wall_faces // 6 == wall_faces[:, :1] // 6, axis=1
    )
    if caps.sum() != 4 * len(chosen):
        raise ValueError("A stalk attachment intersects its neighbor")
    centers = len(wall) + np.arange(len(chosen))
    fans = [
        [center, 6 * i + k, 6 * i + (k + 1) % 6]
        for i, center in enumerate(centers)
        for k in range(6)
    ]
    inner = points[surface][radii[surface] < 9]
    inner = inner[farthest_directions(unit(inner), 150)]
    shell = np.vstack((wall, core_radius * directions, inner))
    boundary = np.vstack(
        (
            wall_faces[~caps],
            fans,
            outward_hull(inner)[:, ::-1] + len(shell) - len(inner),
        )
    )
    mesher = tetgen.TetGen(shell, boundary.astype(np.int32))
    mesher.add_hole([0, 0, 0])
    shell_points, shell_cells, *_ = mesher.tetrahedralize(switches="pYQq1.35")
    if not np.array_equal(shell_points[: len(shell)], shell):
        raise ValueError("Shell boundary vertices were renumbered")

    vertices, cells = shell_points.tolist(), shell_cells.tolist()
    for i, (_, middle, shoulder, tip) in enumerate(samples):
        lower = np.r_[np.arange(6 * i, 6 * i + 6), centers[i]]
        for ring in (middle, shoulder):
            upper = np.arange(len(vertices), len(vertices) + 7)
            vertices.extend(ring)
            vertices.append(ring.mean(0))
            for k in range(6):
                # Sorting the shared lower edge fixes the same diagonal on both prisms.
                triangle = np.array([k, (k + 1) % 6, 6])
                tri = triangle[np.argsort(lower[triangle])]
                a, b, c = lower[tri]
                x, y, z = upper[tri]
                cells.extend(((a, b, c, z), (a, b, y, z), (a, x, y, z)))
            lower = upper
        end = len(vertices)
        vertices.append(tip)
        cells.extend((lower[k], lower[(k + 1) % 6], lower[6], end) for k in range(6))
    points, cells = np.asarray(vertices), np.asarray(cells, dtype="<u4")
    reverse = signed_volumes(points, cells) < 0
    cells[reverse] = cells[reverse][:, [0, 2, 1, 3]]
    return points, cells


def check_boundary(cells):
    # Internal faces must have opposite windings. The outside and cavity must
    # each form one closed surface, including every stalk attachment.
    faces = cells[:, TET_FACES].reshape(-1, 3)
    keys, inv, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    a, b, c = faces.T
    odd = (a > b) ^ (b > c) ^ (a > c)
    signs = np.bincount(inv.ravel(), weights=np.where(odd, -1, 1))
    boundary = keys[counts == 1]
    edges = boundary[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, uses = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    used, ids = np.unique(edges, return_inverse=True)
    a, b = ids.reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(used), len(used)))
    shells = connected_components(graph, directed=False, return_labels=False)
    if (
        counts.max() > 2
        or np.any(signs[counts == 2])
        or np.any(uses != 2)
        or shells != 2
    ):
        raise ValueError(
            "The hollow mesh has an open, overlapping or disconnected boundary"
        )


def scene_positions(points):
    scene = yaml.safe_load((REFERENCE / "gravity_4s.yaml").read_text())["scene"]
    vertices = (points - (points.min(0) + points.max(0)) / 2) * (
        scene["diameter"] / np.ptp(points, axis=0).max()
    )
    for axis, angle in enumerate(scene["tilt_degrees"]):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        axes = [(axis + 1) % 3, (axis + 2) % 3]
        vertices[:, axes] = vertices[:, axes] @ np.array([[c, s], [-s, c]])
    vertices[:, 1] += scene["drop_height"] - vertices[:, 1].min()
    return vertices.astype("<f4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    points, faces, source_volume = read_gaia()
    points, cells = resample(points, faces)
    check_boundary(cells)
    volume = signed_volumes(points, cells).sum()
    vertices = scene_positions(points)
    if not 0.98 < volume / source_volume < 1.02 or not np.all(
        signed_volumes(vertices, cells) > 0
    ):
        raise ValueError("Volume or orientation check failed")
    header = struct.pack("<4sIII", b"NEDO", 1, len(points), len(cells))
    args.output.write_bytes(
        gzip.compress(header + vertices.tobytes() + cells.tobytes(), mtime=0)
    )
    print(
        f"{len(points):,} vertices, {len(cells):,} tetrahedra, {volume / source_volume:.2%} of source volume"
    )


if __name__ == "__main__":
    main()
