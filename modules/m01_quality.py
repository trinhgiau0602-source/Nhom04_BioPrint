"""Module 1: Chẩn đoán chất lượng ảnh (mu, sigma^2, entropy E, độ sắc nét G)."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # ảnh .heic/.heif của iPhone
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

EXTENSIONS = {".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".tif", ".tiff",
              ".webp", ".gif", ".pgm", ".heic", ".heif"}
REF_SIZE = 103  # cạnh dài của ảnh dùng để đặt ngưỡng chẩn đoán

# Ngưỡng gán nhãn (chỉnh trực tiếp khi vấn đáp)
THRESHOLDS = {"dark": 120, "bright": 185, "low_contrast_var": 2500, "blur_g": 20}


def read_gray(path):
    """Đọc mọi định dạng trong EXTENSIONS thành ảnh xám 8-bit."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)  # xoay đúng chiều ảnh điện thoại
            if im.mode.startswith(("I", "F")):  # ảnh 16-bit / số thực
                a = np.asarray(im, dtype=np.float64)
                peak = 65535 if a.max() > 255 else 255
                return np.clip(np.round(a * 255 / peak), 0, 255).astype(np.uint8)
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                im = im.convert("RGBA")  # nền trong suốt -> nền trắng
                white = Image.new("RGBA", im.size, "white")
                im = Image.alpha_composite(white, im)
            return np.array(im.convert("L"))
    except (OSError, ValueError) as e:
        raise ValueError(f"Không đọc được ảnh: {path} ({e})")


def resize_to(img, long_side):
    """Đổi cỡ để cạnh dài bằng long_side. Trả về (ảnh, hệ số)."""
    s = long_side / max(img.shape)
    size = (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s)))
    method = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, size, interpolation=method), s


def save_img(path, img):
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


def mean(img):
    return float(img.sum(dtype=np.float64) / img.size)


def variance(img):
    d = img.astype(np.float64) - mean(img)
    return float((d ** 2).sum() / img.size)


def entropy(img):
    hist = np.bincount(img.ravel(), minlength=256)
    p = hist[hist > 0] / img.size
    return float(-(p * np.log2(p)).sum())


def sharpness(img):
    """Gradient trung bình G."""
    f = img.astype(np.float64)
    dx = f[:-1, 1:] - f[:-1, :-1]
    dy = f[1:, :-1] - f[:-1, :-1]
    return float(np.sqrt((dx ** 2 + dy ** 2) / 2).mean())


def metrics(img):
    return {"mu": mean(img), "var": variance(img), "E": entropy(img), "G": sharpness(img)}


def diagnose(m):
    labels = []
    if m["mu"] < THRESHOLDS["dark"]:
        labels.append("qua_toi")
    if m["mu"] > THRESHOLDS["bright"]:
        labels.append("qua_sang")
    if m["var"] < THRESHOLDS["low_contrast_var"]:
        labels.append("tuong_phan_kem")
    if m["G"] < THRESHOLDS["blur_g"]:
        labels.append("bi_mo")
    return labels or ["dat"]


def run(input_path, out):
    gray = read_gray(input_path)
    # ảnh lớn được thu về cỡ tham chiếu để ngưỡng chẩn đoán còn đúng
    m = metrics(resize_to(gray, REF_SIZE)[0] if max(gray.shape) > REF_SIZE else gray)
    report = {"file": Path(input_path).name, **m, "labels": diagnose(m)}
    np.save(out / "01_gray.npy", gray)
    save_img(out / "01_gray.png", gray)
    (out / "qa_baseline.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return gray, report


def self_test():
    a = np.array([[0, 0], [255, 255]], np.uint8)
    assert np.isclose(mean(a), 127.5) and np.isclose(variance(a), 16256.25)
    assert np.isclose(entropy(a), 1.0) and np.isclose(sharpness(a), 255 / np.sqrt(2))
