"""Module 5: Lọc miền tần số (6 bước) và các bộ lọc Ideal / Gaussian / Butterworth."""
import numpy as np

from .m01_quality import save_img


def dft2(f):
    """DFT 2D viết theo công thức (dùng kiểm chứng trên ma trận nhỏ)."""
    M, N = f.shape
    wm = np.exp(-2j * np.pi * np.outer(np.arange(M), np.arange(M)) / M)
    wn = np.exp(-2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N)
    return wm @ f @ wn


def distance(P, Q):
    u = np.arange(P) - P // 2
    v = np.arange(Q) - Q // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def make_filter(shape, kind="gaussian", D0=60, n=2, highpass=False):
    D = distance(*shape)
    if kind == "ideal":
        H = (D <= D0).astype(float)
    elif kind == "gaussian":
        H = np.exp(-D ** 2 / (2 * D0 ** 2))
    elif kind == "butterworth":
        H = 1 / (1 + (D / D0) ** (2 * n))
    else:
        raise ValueError(kind)
    return 1 - H if highpass else H


def freq_filter(img, kind="gaussian", D0=60, n=2, highpass=False):
    M, N = img.shape
    # 1) đệm lên 2M x 2N (đệm phản chiếu để tránh viền tối)
    fp = np.pad(img.astype(float), ((0, M), (0, N)), mode="symmetric")
    # 2) biến đổi Fourier
    F = np.fft.fft2(fp)
    # 3) đưa tần số 0 về tâm
    F = np.fft.fftshift(F)
    # 4) nhân với H(u,v)
    G = F * make_filter(fp.shape, kind, D0, n, highpass)
    # 5) biến đổi ngược, lấy phần thực
    g = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    # 6) cắt về kích thước M x N
    return np.clip(np.round(g[:M, :N]), 0, 255).astype(np.uint8)


def spectrum(img):
    s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img))))
    return np.round(255 * s / max(s.max(), 1e-9)).astype(np.uint8)


def run(clean, out, cfg):
    res = freq_filter(clean, cfg["freq_kind"], cfg["D0"], cfg["butter_n"])
    np.save(out / "05_freq_clean.npy", res)
    save_img(out / "05_freq_clean.png", res)
    save_img(out / "spectrum.png", spectrum(clean))
    for kind in ("ideal", "gaussian", "butterworth"):
        save_img(out / f"05_low_{kind}.png", freq_filter(clean, kind, 30, cfg["butter_n"]))
        save_img(out / f"05_high_{kind}.png",
                 freq_filter(clean, kind, 30, cfg["butter_n"], highpass=True))
    return res


def self_test():
    a = np.arange(12, dtype=float).reshape(3, 4)
    assert np.allclose(dft2(a), np.fft.fft2(a))
    assert (freq_filter(a.astype(np.uint8), "ideal", 1000) == a).all()
