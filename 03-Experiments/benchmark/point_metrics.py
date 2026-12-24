"""Point-to-point scores shared by the available test sets."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def multiscale_order(points, lower, extent):
    coordinates = np.minimum(((points - lower) / extent * 1024).astype(np.uint32), 1023)
    code = np.zeros(len(points), dtype=np.uint32)
    for bit in range(10):
        for axis in range(3):
            code |= ((coordinates[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(code, kind="stable")


def earth_mover_l2(pred, truth, *, block_size=256):
    """Minimum L2 cost within matched Morton blocks, an upper bound on EMD."""
    if pred.shape != truth.shape:
        raise ValueError("This balanced EMD solver needs equal point counts")
    if len(pred) <= block_size:
        blocks = [(pred, truth)]
    else:
        lower = np.minimum(pred.min(axis=0), truth.min(axis=0))
        upper = np.maximum(pred.max(axis=0), truth.max(axis=0))
        extent = np.maximum(upper - lower, 1e-12)
        pred = pred[multiscale_order(pred, lower, extent)]
        truth = truth[multiscale_order(truth, lower, extent)]
        blocks = ((pred[i:i + block_size], truth[i:i + block_size])
                  for i in range(0, len(pred), block_size))
    total = 0.0
    for left, right in blocks:
        distance = cdist(left, right, metric="euclidean")
        row, col = linear_sum_assignment(distance)
        total += distance[row, col].sum()
    return float(total / len(pred))


def supervised_scores(pred, truth):
    # Use the ground-truth frame for both clouds and make the threshold explicit.
    center = truth.mean(axis=0)
    radius = np.linalg.norm(truth - center, axis=1).max()
    if radius <= 0:
        raise ValueError("Ground truth has zero radius")
    pred, truth = (pred - center) / radius, (truth - center) / radius
    f, i = cKDTree(truth).query(pred, workers=2)
    b, j = cKDTree(pred).query(truth, workers=2)
    count_f = np.bincount(i, minlength=len(truth))
    count_b = np.bincount(j, minlength=len(pred))
    f_loss = 1 - (len(pred) / len(truth)) * np.exp(-1000 * f ** 2) / (count_f[i] + 1e-6)
    b_loss = 1 - (len(truth) / len(pred)) * np.exp(-1000 * b ** 2) / (count_b[j] + 1e-6)
    p, r = (f <= 0.01).mean(), (b <= 0.01).mean()
    return {
        "DCD_unit_radius_alpha1000": float(0.5 * (f_loss.mean() + b_loss.mean())),
        "F1_unit_radius_at_0.01": float(2 * p * r / (p + r)) if p + r else 0.0,
        "EMD_L2_unit_radius_upper_bound_blocks256": earth_mover_l2(pred, truth),
    }
