"""Module 6: Làm nét Laplacian và các toán tử dò biên."""
from collections import deque

import numpy as np

from .m01_quality import save_img
from .m04_spatial_filter import correlate, gaussian_1d

LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], float)


def sharpen(img, c=1.0):
    """g = f - c * Laplacian(f)."""
    return np.clip(np.round(img - c * correlate(img, LAPLACE)), 0, 255).astype(np.uint8)


def robert(img):
    f = np.pad(img.astype(float), ((0, 1), (0, 1)), mode="edge")
    return np.hypot(f[1:, 1:] - f[:-1, :-1], f[1:, :-1] - f[:-1, 1:])


def gradient(img, kx):
    return np.hypot(correlate(img, kx), correlate(img, kx.T))


def sobel(img):
    return gradient(img, SOBEL_X)


def prewitt(img):
    return gradient(img, PREWITT_X)


def kirsch(img):
    ring = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    base = [5, 5, 5, -3, -3, -3, -3, -3]
    best = np.zeros(img.shape)
    for s in range(8):
        k = np.zeros((3, 3))
        for i, pos in enumerate(ring):
            k[pos] = base[(i - s) % 8]
        best = np.maximum(best, correlate(img, k))
    return best


def laplace_edge(img):
    return np.abs(correlate(img, LAPLACE))


def canny(img, low=50, high=120, sigma=1.0):
    v = gaussian_1d(5, sigma)
    f = correlate(img, np.outer(v, v))
    gx, gy = correlate(f, SOBEL_X), correlate(f, SOBEL_X.T)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180
    d = (((ang + 22.5) // 45).astype(int)) % 4
    p = np.pad(mag, 1)
    nms = np.zeros_like(mag)
    for k, (dy, dx) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        a = p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
        b = p[1 - dy:p.shape[0] - 1 - dy, 1 - dx:p.shape[1] - 1 - dx]
        keep = (d == k) & (mag >= a) & (mag > b)
        nms[keep] = mag[keep]
    weak = nms >= low
    edges = nms >= high
    q = deque(zip(*np.nonzero(edges)))
    H, W = img.shape
    while q:
        y, x = q.popleft()
        for yy in range(max(y - 1, 0), min(y + 2, H)):
            for xx in range(max(x - 1, 0), min(x + 2, W)):
                if weak[yy, xx] and not edges[yy, xx]:
                    edges[yy, xx] = True
                    q.append((yy, xx))
    return edges.astype(np.uint8) * 255


def binarize(mag):
    """Ngưỡng Otsu cho bản đồ biên độ."""
    u = np.round(255 * mag / max(mag.max(), 1e-9)).astype(np.uint8)
    p = np.bincount(u.ravel(), minlength=256) / u.size
    w = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    between = (m[-1] * w - m) ** 2 / np.where(w * (1 - w) > 0, w * (1 - w), np.inf)
    return np.where(u > np.argmax(between), 255, 0).astype(np.uint8)


def run(freq, mask, out, cfg):
    sharp = sharpen(freq, cfg["sharpen_c"])
    maps = {"robert": binarize(robert(sharp)), "sobel": binarize(sobel(sharp)),
            "prewitt": binarize(prewitt(sharp)), "kirsch": binarize(kirsch(sharp)),
            "laplace": binarize(laplace_edge(sharp)),
            "canny": canny(sharp, *cfg["canny"])}
    for name, im in maps.items():
        im[mask == 0] = 0
        save_img(out / f"06_edge_{name}.png", im)
    edges = maps[cfg["edge_method"]]
    np.save(out / "06_sharpened.npy", sharp)
    save_img(out / "06_sharpened.png", sharp)
    save_img(out / "06_edges.png", edges)
    return sharp, edges, maps


def self_test():
    a = np.zeros((5, 5), np.uint8)
    a[:, 3:] = 100
    assert sobel(a)[2, 2] == 400 and prewitt(a)[2, 2] == 300
    assert kirsch(a)[2, 2] == 1500
    assert (sharpen(np.full((4, 4), 7, np.uint8)) == 7).all()
