"""Within-field spatial diagnostics (Appendices B.7 and G).
Supply planar field-image pixel coordinates, an optional field mask and aligned
out-of-fold predictions. The geographic columns in S1 are not pixel coordinates.
未公开的边界和图像像素坐标由调用者提供。留点插值不重新训练预测网络。
"""

import numpy as np
from Data_PublicSampleDatabase import SEED
from Metrics_core import metrics
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree, distance


def neighbors(points, k):
    """Binary union of k-nearest-neighbor links with all ties. / 保留第 k 近邻的所有并列点。"""
    x = np.asarray(points, float)
    if not 0 < k < len(x):
        raise ValueError("k must be smaller than field size")
    dist = distance.cdist(x, x)
    np.fill_diagonal(dist, np.inf)
    threshold = np.partition(dist, k - 1, axis=1)[:, k - 1]
    edges = dist <= threshold[:, None]
    return csr_matrix((edges | edges.T).astype(float))


def moran(points, y, pred, fields, k=8, permutations=9999, seed=SEED):
    """Two-sided permutation test centered at the randomization expectation.
    各地块单独构图，每个 k 下实测值和残差的全部检验共同进行 Holm 校正。
    """
    x, y, pred, f = map(np.asarray, (points, y, pred, fields))
    result = []
    for name, stream in zip(np.unique(f), np.random.SeedSequence(seed).spawn(len(np.unique(f)))):
        mask = f == name
        graph = neighbors(x[mask], k)
        n = graph.shape[0]
        rng = np.random.default_rng(stream)
        for key, data in [("soc", y[mask]), ("residual", (pred - y)[mask])]:
            z = data.astype(float) - np.mean(data)
            if not z @ z > 0:
                raise ValueError("Moran statistic requires nonconstant observations")
            scale = n / (graph.sum() * (z @ z))
            statistic = float(scale * (z @ (graph @ z)))
            expected = -1 / (n - 1)
            count = 0
            for start in range(0, permutations, 64):
                m = min(64, permutations - start)
                trial = rng.permuted(np.broadcast_to(z, (m, n)), axis=1)
                null = scale * np.sum(trial * (graph @ trial.T).T, axis=1)
                count += int(np.count_nonzero(abs(null - expected) >= abs(statistic - expected)))
            result.append(
                dict(field=str(name), variable=key, I=statistic, p=(1 + count) / (1 + permutations))
            )
    running = 0.0
    for j, row in enumerate(sorted(result, key=lambda r: r["p"])):
        running = max(running, (len(result) - j) * row["p"])
        row["holm"] = min(1.0, running)
    return result


def _aggregate(points, values):
    x, inv = np.unique(np.asarray(points, float), axis=0, return_inverse=True)
    inv = inv.ravel()
    if not x.size:
        raise ValueError("No retained points")
    return x, np.bincount(inv, weights=values) / np.bincount(inv)


def krige(points, values, locations, scale=1.0):
    """Local ordinary kriging with a spherical semivariogram. Input distances in pixels.
    变程、偏基台和块金仅由保留点确定。按 16 近邻分批求解并保留无偏约束。
    """
    pts, z = _aggregate(points, values)
    radius = max(1.0, 0.35 * np.linalg.norm(np.ptp(pts, axis=0))) * scale
    sill = max(1e-8, float(z.var()))
    nugget = max(1e-8, 0.03 * sill)

    def gamma(d):
        r = np.clip(d / radius, 0, 1)
        return np.where(d <= 1e-9, 0.0, nugget + sill * (1.5 * r - 0.5 * r**3))

    k = min(16, len(z))
    tree = cKDTree(pts * scale)
    out = np.empty(len(locations))
    for i in range(0, len(out), 1800):
        target = np.asarray(locations[i : i + 1800], float)
        d, ix = tree.query(target, k=list(range(1, k + 1)))
        xy = pts[ix] * scale
        dd = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
        mat = np.ones((len(d), k + 1, k + 1))
        mat[:, -1, -1] = 0.0
        mat[:, :k, :k] = gamma(dd) + np.eye(k) * (1e-6 * nugget)
        rhs = np.ones((len(d), k + 1, 1))
        rhs[:, :k, 0] = gamma(d)
        try:
            weights = np.linalg.solve(mat, rhs)[:, :k, 0]
        except np.linalg.LinAlgError:
            weights = (np.linalg.pinv(mat) @ rhs)[:, :k, 0]
        out[i : i + len(d)] = np.where(d[:, 0] <= 1e-9, z[ix[:, 0]], np.sum(weights * z[ix], axis=1))
    return out


def surface(points, values, alpha):
    """Return the interpolated raster with NaN outside the supplied field boundary.
    最近邻缩放掩膜，双线性恢复结果；同一地块的预测值和残差应分别调用。
    """
    from PIL import Image

    alpha = np.asarray(alpha)
    mask = alpha if alpha.dtype == bool else alpha > 16
    h, w = mask.shape
    scale = min(1.0, 260 / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = np.asarray(Image.fromarray(mask.astype("uint8")).resize(size, Image.Resampling.NEAREST)) > 0
    yy, xx = np.nonzero(small)
    raster = np.full(small.shape, np.mean(values), dtype=np.float32)
    raster[yy, xx] = krige(points, values, np.column_stack((xx, yy)), scale)
    full = np.asarray(Image.fromarray(raster).resize((w, h), Image.Resampling.BILINEAR))
    return np.where(mask, full, np.nan)


def withheld(points, y, pred, fields, runs=30, seed=SEED):
    """Nested random holdouts and five strips perpendicular to each field's major axis.
    固定八折预测；每轮按地块留点，用保留点插值。在共同留点上另行比较采样密度。
    """
    x, y, pred, f = map(np.asarray, (points, y, pred, fields))
    rng = np.random.default_rng(seed)
    records = {}

    def test(name, ids, keep, drop, paired=0):
        ref = ids[drop]
        keep = ids[keep]
        values = krige(x[keep], pred[keep], x[ref])
        residual = krige(x[keep], pred[keep] - y[keep], x[ref])
        arr = np.column_stack((y[ref], values, pred[ref] - y[ref], residual))
        records.setdefault(name, []).append(arr)
        if paired:
            records.setdefault(name + "_common", []).append(arr[:paired])

    for label in np.unique(f):
        ids = np.flatnonzero(f == label)
        if len(ids) < 5:
            raise ValueError("Need at least five locations per field")
        center = x[ids] - x[ids].mean(0)
        axis = np.linalg.svd(center, full_matrices=False)[2][0]
        ordered = np.argsort(center @ axis)
        for drop in np.array_split(ordered, 5):
            test("strip", ids, np.setdiff1d(ordered, drop), drop)
        for _ in range(runs):
            order = rng.permutation(len(ids))
            common = max(1, round(0.15 * len(ids)))
            for pct in [15, 30, 45, 60]:
                n = max(1, round(len(ids) * pct / 100))
                test(str(pct), ids, order[n:], order[:n], common)
    out = {}
    for name, blocks in records.items():
        a, b, c, d = np.vstack(blocks).T
        out[name] = {"n": len(a), "SOC": metrics(a, b), "residual": metrics(c, d)}
    return out
