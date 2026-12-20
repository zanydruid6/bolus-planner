"""Small triangle-mesh toolbox (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph


def face_normals(verts, faces, normalize=True):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    n = np.cross(b - a, c - a)
    if normalize:
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.where(ln == 0, 1, ln)
    return n


def vertex_normals(verts, faces):
    fn = face_normals(verts, faces, normalize=False)  # area weighted
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.where(ln == 0, 1, ln)


def adjacency(n_verts, faces):
    """Symmetric binary vertex adjacency (csr)."""
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n_verts, n_verts)).tocsr()
    A.data[:] = 1.0
    return A


def row_normalized(A):
    d = np.asarray(A.sum(1)).ravel()
    d[d == 0] = 1
    return sp.diags(1.0 / d) @ A


def taubin_smooth(verts, faces, iters=8, lam=0.5, mu=-0.53):
    W = row_normalized(adjacency(len(verts), faces))
    v = verts.copy()
    for _ in range(iters):
        v += lam * (W @ v - v)
        v += mu * (W @ v - v)
    return v


def smooth_field(values, faces, iters=3):
    W = row_normalized(adjacency(len(values), faces))
    v = values.copy()
    for _ in range(iters):
        v = W @ v
    return v


def largest_component(n_verts, faces):
    """Boolean per-face mask of the largest connected component (by vertex count)."""
    A = adjacency(n_verts, faces)
    _, lab = csgraph.connected_components(A, directed=False)
    used = np.unique(faces)
    counts = np.bincount(lab[used], minlength=lab.max() + 1)
    return lab[faces[:, 0]] == np.argmax(counts)


def submesh(verts, faces, face_mask):
    """Extract faces[face_mask]; returns (verts, faces, old_vertex_ids)."""
    f = faces[face_mask]
    used = np.unique(f)
    remap = -np.ones(len(verts), int)
    remap[used] = np.arange(len(used))
    return verts[used], remap[f], used


def boundary_edges(faces):
    """Directed boundary edges (a -> b) as used by their single face. (E,2)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.minimum(e[:, 0], e[:, 1]).astype(np.int64) * (e.max() + 1) + np.maximum(e[:, 0], e[:, 1])
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return e[cnt[inv] == 1]


def area_weights(verts, faces):
    """Per-vertex area (1/3 of each adjacent triangle)."""
    a = 0.5 * np.linalg.norm(face_normals(verts, faces, normalize=False), axis=1)
    w = np.zeros(len(verts))
    for k in range(3):
        np.add.at(w, faces[:, k], a / 3.0)
    return w


def edge_laplacian(verts, faces):
    """Sparse operator D (n_edges x n_verts) so that |D t|^2 weighted by 1/len approximates
    the Dirichlet energy of a scalar field t on the surface. Returns (D, weights)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    L = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1)
    m = len(e)
    D = sp.coo_matrix((np.concatenate([np.ones(m), -np.ones(m)]),
                       (np.concatenate([np.arange(m)] * 2), np.concatenate([e[:, 0], e[:, 1]]))),
                      shape=(m, len(verts))).tocsr()
    return D, 1.0 / np.maximum(L, 1e-6), L
