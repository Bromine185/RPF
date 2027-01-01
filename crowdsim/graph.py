"""Turn saved frames into graphs. Hidden quantities (body size, forces) never enter."""
import numpy as np
from scipy.spatial import cKDTree
from .labels import levels_of, share_level

NODE = ("x", "y", "vx", "vy", "group_size", "direction")
EDGE = ("distance", "rel_vx", "rel_vy")


def to_graph(frame, radius=1.0):
    """Return nodes (n, 6), edge_index (2, m) with both directions, edge_attr (m, 3)."""
    return links(frame[:, [1, 2, 3, 4, 7, 5]].astype(np.float32), radius, levels_of(frame))


def links(nodes, radius, levels=None):
    """Link people within radius metres. Uses only what is saved, so it can be redone later."""
    if len(nodes) < 2 or radius <= 0:
        return nodes, np.zeros((2, 0), np.int32), np.zeros((0, 3), np.float32)
    p = share_level(cKDTree(nodes[:, :2]).query_pairs(radius, output_type="ndarray"), levels)
    e = np.concatenate([p, p[:, ::-1]]).T
    a, b = nodes[e[0]], nodes[e[1]]
    attr = np.column_stack([np.linalg.norm(b[:, :2] - a[:, :2], axis=1), b[:, 2:4] - a[:, 2:4]])
    return nodes, e.astype(np.int32), attr.astype(np.float32)


def save(path, times, frames, levels, waiting, radius=1.0, meta="", measures=None, edges=True):
    """All graphs of one run in one compressed file, with per-frame offsets.

    edges=False leaves the links out, about ten times smaller; load() rebuilds them.
    """
    g = [to_graph(f, radius if edges else 0.0) for f in frames]
    np.savez_compressed(
        path, times=times, level=levels, waiting=waiting,
        nodes=np.concatenate([x[0] for x in g]), edge_index=np.concatenate([x[1] for x in g], 1),
        edge_attr=np.concatenate([x[2] for x in g]),
        node_ptr=np.cumsum([0] + [len(x[0]) for x in g]),
        edge_ptr=np.cumsum([0] + [x[1].shape[1] for x in g]),
        node_names=NODE, edge_names=EDGE, meta=meta, edge_radius=radius, has_edges=edges,
        # For replay and labels only; not model inputs.
        track_id=np.concatenate([f[:, 0] for f in frames]).astype(np.int32),
        # Station only: which levels each person is on (see station.py).
        **({"levels": np.concatenate([f[:, 8] for f in frames]).astype(np.int8)} if frames[0].shape[1] > 8 else {}),
        **{f"label_{k}": v for k, v in (measures or {}).items()})


def load(path, k):
    """Graph k of a saved run (edge indices are local to the graph)."""
    d = np.load(path)
    n, e = d["node_ptr"][k:k + 2], d["edge_ptr"][k:k + 2]
    if "has_edges" in d and not d["has_edges"]:
        return links(d["nodes"][n[0]:n[1]], float(d["edge_radius"]), d["levels"][n[0]:n[1]] if "levels" in d else None)
    return d["nodes"][n[0]:n[1]], d["edge_index"][:, e[0]:e[1]], d["edge_attr"][e[0]:e[1]]
