"""Weld coincident vertices and remove exactly zero-area faces for surface scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def double_areas(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source, destination = args.source.resolve(strict=True), args.destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    original = o3d.io.read_triangle_mesh(str(source))
    vertices = np.asarray(original.vertices)
    faces = np.asarray(original.triangles)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid triangular mesh: {source}")
    area = double_areas(vertices, faces)
    keep = area > 0

    _, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    new_indices = np.empty(len(order), dtype=np.int64)
    new_indices[order] = np.arange(len(order))
    welded = vertices[first[order]]
    cleaned = new_indices[inverse[faces[keep]]]
    if not len(cleaned) or not np.array_equal(welded[cleaned], vertices[faces[keep]]):
        raise ValueError("Nondegenerate triangle coordinates changed")
    if len(keep) == keep.sum() and len(welded) == len(vertices):
        raise ValueError("No degenerate geometry was found")

    repaired = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(welded),
                                         o3d.utility.Vector3iVector(cleaned))
    if not repaired.is_edge_manifold(allow_boundary_edges=False) or not repaired.is_vertex_manifold():
        raise ValueError("Repair failed to preserve closed manifold connectivity")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        stream.write(f"OFF\n{len(welded)} {len(cleaned)} 0\n")
        np.savetxt(stream, welded, fmt="%.17g")
        np.savetxt(stream, np.column_stack((np.full(len(cleaned), 3), cleaned)), fmt="%d")
    reread = o3d.io.read_triangle_mesh(str(destination))
    if (not np.array_equal(welded, np.asarray(reread.vertices))
            or not np.array_equal(cleaned, np.asarray(reread.triangles))):
        raise ValueError("Mesh coordinates or topology changed while saving")
    report = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "repair_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "coincident_vertices_welded": len(vertices) - len(welded),
        "zero_area_faces_removed": int((~keep).sum()),
        "nondegenerate_coordinates_preserved": True,
        "surface_area_before": float(area.sum() * .5),
        "surface_area_after": float(double_areas(welded, cleaned).sum() * .5),
    }
    with destination.with_suffix(".json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
