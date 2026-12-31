"""Module 4: Tương quan Cosin, lọc Trung bình / Nhị thức / Gaussian / Trung vị."""
import time
from math import comb

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .m01_quality import save_img


def windows(img, m, n):
    pad = ((m // 2, m - 1 - m // 2), (n // 2, n - 1 - n // 2))
    return sliding_window_view(np.pad(img.astype(np.float64), pad, mode="reflect"), (m, n))


def correlate(img, w):
    return np.einsum("ijkl,kl->ij", windows(img, *w.shape), w)


def mean_kernel(k):
    return np.ones((k, k)) / k ** 2


def binomial_1d(k):
    v = np.array([comb(k - 1, i) for i in range(k)], float)
    return v / v.sum()


def gaussian_1d(k, sigma):
    x = np.arange(k) - k // 2
    v = np.exp(-x ** 2 / (2 * sigma ** 2))
    return v / v.sum()


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def mean_filter(img, k=3):
    return u8(correlate(img, mean_kernel(k)))


def binomial_filter(img, k=3):
    v = binomial_1d(k)
    return u8(correlate(img, np.outer(v, v)))


def gaussian_filter(img, k=3, sigma=1.0):
    v = gaussian_1d(k, sigma)
    return u8(correlate(img, np.outer(v, v)))


def median_filter(img, k=3):
    return u8(np.median(windows(img, k, k), axis=(2, 3)))


def separable_demo(img, k=15, repeat=10):
    """So sánh lọc 2D với 2 lần lọc 1D. Lý thuyết nhanh hơn m*n/(m+n) lần."""
    v = gaussian_1d(k, k / 6)
    w2 = np.outer(v, v)
    t = time.perf_counter()
    for _ in range(repeat):
        a = correlate(img, w2)
    t2 = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(repeat):
        b = correlate(correlate(img, v[:, None]), v[None, :])
    t1 = time.perf_counter() - t
    return {"C_ly_thuyet": k * k / (2 * k), "C_thuc_te": t2 / t1,
            "sai_so_max": float(np.abs(a - b).max())}


def salt_pepper(img, amount=0.05, seed=11):
    u = np.random.default_rng(seed).random(img.shape)
    out = img.copy()
    out[u < amount / 2] = 0
    out[u > 1 - amount / 2] = 255
    return out


def gaussian_noise(img, sigma=20, seed=11):
    return u8(img + np.random.default_rng(seed).normal(0, sigma, img.shape))


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def psnr_table(clean, k=3):
    filters = {"Trung bình": mean_filter, "Nhị thức": binomial_filter,
               "Gaussian": gaussian_filter, "Trung vị": median_filter}
    noisy = {"Muối tiêu": salt_pepper(clean), "Gauss": gaussian_noise(clean)}
    table = {}
    for noise, im in noisy.items():
        table[noise] = {"Chưa lọc": psnr(clean, im)}
        for name, f in filters.items():
            table[noise][name] = psnr(clean, f(im, k))
    return table


def cosine_map(img, tpl):
    """cos = <f, w> / (|f| |w|), sau khi trừ trung bình của f và w."""
    m, n = tpl.shape
    win = sliding_window_view(img.astype(np.float64), (m, n))
    w = tpl - tpl.mean()
    num = np.empty(win.shape[:2])
    den = np.empty(win.shape[:2])
    for i in range(win.shape[0]):  # xử lý từng hàng để tiết kiệm bộ nhớ
        f = win[i] - win[i].mean(axis=(1, 2), keepdims=True)
        num[i] = np.einsum("jkl,kl->j", f, w)
        den[i] = np.sqrt((f ** 2).sum(axis=(1, 2))) * np.linalg.norm(w)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)


def locate(img, tpl):
    s = cosine_map(img, tpl)
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return int(x), int(y), float(s[y, x])


def run(norm, tpl, out, cfg):
    clean = median_filter(norm, cfg["median_k"])
    x, y, score = locate(norm, tpl)
    np.save(out / "04_spatial_clean.npy", clean)
    save_img(out / "04_spatial_clean.png", clean)
    return clean, (x, y, score)


def self_test():
    a = np.array([[1, 2, 3], [4, 100, 6], [7, 8, 9]], np.uint8)
    assert median_filter(a, 3)[1, 1] == 6
    assert mean_filter(a, 3)[1, 1] == 16
    assert np.allclose(binomial_1d(3), [.25, .5, .25])
    assert locate(a, a[1:, 1:])[:2] == (1, 1)
