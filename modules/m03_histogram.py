"""Module 3: Cân bằng histogram, Histogram Matching, histogram cục bộ."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .m01_quality import save_img


def cdf(img):
    return np.cumsum(np.bincount(img.ravel(), minlength=256)) / img.size


def equalize(img):
    """s = round(255 * CDF(r))."""
    return np.round(255 * cdf(img)).astype(np.uint8)[img]


def match(img, ref):
    """Với mỗi mức r, chọn z nhỏ nhất sao cho G(z) >= T(r)."""
    z = np.searchsorted(cdf(ref), cdf(img) - 1e-12, side="left")
    return np.clip(z, 0, 255).astype(np.uint8)[img]


def local_equalize(img, k=15):
    """Cân bằng cục bộ: thứ hạng của điểm tâm trong cửa sổ k x k."""
    p = k // 2
    win = sliding_window_view(np.pad(img, p, mode="reflect"), (k, k))
    rank = (win <= img[..., None, None]).sum(axis=(2, 3))
    return np.round(255 * rank / (k * k)).astype(np.uint8)


def clahe(img, clip=2.0, tiles=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(img)


def run(photo, ref, mask, out, cfg):
    matched = match(photo, ref)
    w = cfg["match_weight"]  # ảnh đã đạt chỉ kéo nhẹ về ảnh chuẩn
    matched = np.round((1 - w) * photo + w * matched).astype(np.uint8)
    detail = local_equalize(matched, cfg["local_window"])
    save_img(out / "03_local_only.png", detail)
    a = cfg["local_weight"]  # trộn để đường vân không bị xám
    local = np.round((1 - a) * matched + a * detail).astype(np.uint8)
    local[mask == 0] = 255  # nền để trắng, tránh khuếch đại nhiễu
    np.save(out / "03_norm_local.npy", local)
    save_img(out / "03_norm_local.png", local)
    for name, im in {"equalized": equalize(photo), "matched": matched,
                     "clahe": clahe(matched)}.items():
        save_img(out / f"03_{name}.png", im)
    return matched, local


def self_test():
    a = np.array([[0, 0], [1, 2]], np.uint8)
    assert (equalize(a) == [[128, 128], [191, 255]]).all()
    assert (match(a, a) == a).all()
