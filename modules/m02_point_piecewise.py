"""Module 2: Biến đổi điểm bằng LUT và trích vùng vân tay (ROI)."""
import cv2
import numpy as np
from scipy import ndimage

from .m01_quality import resize_to, save_img

R = np.arange(256, dtype=np.float64)


def to_u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def negative(img):
    return to_u8(255 - R)[img]


def log_transform(img):
    return to_u8(255 / np.log(256) * np.log1p(R))[img]


def gamma(img, g=1.0):
    return to_u8(255 * (R / 255) ** g)[img]


def contrast_stretch(img, low=2, high=98):
    a, b = np.percentile(img, [low, high])
    if b <= a:
        return img.copy()
    return to_u8((R - a) * 255 / (b - a))[img]


def slice_type1(img, A, B):
    """Loại 1: trong [A,B] -> 255, ngoài -> 0."""
    return to_u8(np.where((R >= A) & (R <= B), 255, 0))[img]


def slice_type2(img, A, B):
    """Loại 2: trong [A,B] -> 255, ngoài giữ nguyên."""
    return to_u8(np.where((R >= A) & (R <= B), 255, R))[img]


def clear_border(img, width=4):
    """Xoá khung viền của máy quét để không bị nhận nhầm là vân."""
    out = img.copy()
    if width:
        # tô bằng mức nền của phần bên trong (ảnh tối thì nền không phải màu trắng)
        bg = np.percentile(img[width:-width, width:-width], 98)
        out[:width] = out[-width:] = bg
        out[:, :width] = out[:, -width:] = bg
    return out


def upscale(img, s=3):
    """Phóng to (bicubic) để rãnh vân đủ rộng cho các mặt nạ 3x3."""
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def local_mean(img, k):
    """Trung bình cửa sổ k x k bằng ảnh tích phân."""
    p = k // 2
    f = np.pad(img.astype(np.float64), p, mode="edge")
    s = np.pad(f, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


def roi_mask(img, k=33, thresh=500):
    """Vùng có vân = phương sai cục bộ lớn. Trả về mặt nạ 0/255."""
    f = img.astype(np.float64)
    var = local_mean(f ** 2, k) - local_mean(f, k) ** 2
    m = (var > thresh).astype(np.uint8)
    m = cv2.morphologyEx(np.pad(m, k), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))[k:-k, k:-k]
    lab, n = ndimage.label(m)
    if n == 0:
        return np.full(img.shape, 255, np.uint8)
    biggest = 1 + np.argmax(np.bincount(lab.ravel())[1:])
    return ndimage.binary_fill_holes(lab == biggest).astype(np.uint8) * 255


def run(gray, out, cfg):
    base = clear_border(resize_to(gray, cfg["target"])[0], cfg["border"])
    photo = gamma(contrast_stretch(base, *cfg["stretch"]), cfg["gamma"])
    mask = roi_mask(photo, cfg["roi_window"], cfg["roi_thresh"])
    np.save(out / "02_photo.npy", photo)
    save_img(out / "02_photo.png", photo)
    save_img(out / "02_roi_mask.png", mask)
    A, B = cfg["slice"]
    demos = {"negative": negative(gray), "log": log_transform(gray),
             "slice1": slice_type1(gray, A, B), "slice2": slice_type2(gray, A, B)}
    for name, im in demos.items():
        save_img(out / f"02_{name}.png", im)
    return photo, mask, float((mask > 0).mean() * 100)


def self_test():
    a = np.array([[0, 64], [128, 255]], np.uint8)
    assert (negative(a) == [[255, 191], [127, 0]]).all()
    assert (gamma(a, 1.0) == a).all()
    assert (slice_type1(a, 60, 130) == [[0, 255], [255, 0]]).all()
    assert (slice_type2(a, 60, 130) == [[0, 255], [255, 255]]).all()
    assert np.isclose(local_mean(np.arange(9).reshape(3, 3), 3)[1, 1], 4)
