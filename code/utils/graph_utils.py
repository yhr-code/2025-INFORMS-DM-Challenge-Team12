import numpy as np
import torch

def load_distance_matrix(path: str) -> np.ndarray:
    # Expect space or comma separated; handle robustly
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            rows.append([float(x) for x in parts])
    mat = np.array(rows, dtype=float)
    assert mat.shape[0] == mat.shape[1], "Adjacency distance matrix must be square"
    return mat

def distance_to_weight(dist_mat: np.ndarray,
                       decay: str = "exp",
                       alpha: float = 50.0,
                       eps: float = 1e-8) -> np.ndarray:
    N = dist_mat.shape[0]
    weight = np.zeros_like(dist_mat)
    # Off-diagonal positive distances -> edges
    mask = (dist_mat > 0)
    d = dist_mat[mask]
    if decay == "exp":
        w = np.exp(-d / alpha)
    elif decay == "inv":
        w = 1.0 / (d + eps)
    else:
        raise ValueError("Unknown decay: {}".format(decay))
    weight[mask] = w
    return weight

def normalize_adjacency(A: np.ndarray, add_self_loop: bool = True) -> np.ndarray:
    A_sym = A.copy()
    if add_self_loop:
        A_sym = A_sym + np.eye(A_sym.shape[0])
    d = np.sum(A_sym, axis=1)
    d_inv_sqrt = np.power(d + 1e-8, -0.5)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    A_norm = D_inv_sqrt @ A_sym @ D_inv_sqrt
    return A_norm

def prepare_adj(path: str,
                decay: str = "exp",
                alpha: float = 50.0,
                add_self_loop: bool = True,
                normalize: bool = True) -> torch.Tensor:
    dist = load_distance_matrix(path)
    W = distance_to_weight(dist, decay=decay, alpha=alpha)
    if normalize:
        Wn = normalize_adjacency(W, add_self_loop=add_self_loop)
    else:
        if add_self_loop:
            Wn = W + np.eye(W.shape[0])
        else:
            Wn = W
    return torch.tensor(Wn, dtype=torch.float32)
