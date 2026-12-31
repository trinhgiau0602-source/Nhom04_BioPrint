"""Chạy tuần tự 7 module.
   python main_pipeline.py                 -> mọi ảnh trong data/raw
   python main_pipeline.py duong_dan_anh   -> một ảnh bất kỳ
   python main_pipeline.py --gamma 0.6 --D0 30   -> đổi tham số
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modules import (m01_quality as m1, m02_point_piecewise as m2, m03_histogram as m3,
                     m04_spatial_filter as m4, m05_frequency as m5,
                     m06_edge_sharpen as m6, m07_compression as m7)

ROOT = Path(__file__).resolve().parent

# ===== THAM SỐ (sửa ở đây khi vấn đáp) =====
CFG = {
    "target": 309, "border": 12, "tpl_scale": 3, "stretch": (2, 98), "gamma": 1.0, "slice": (0, 100),
    "roi_window": 33, "roi_thresh": 500,
    "local_window": 31, "local_weight": 0.2, "match_weight": 1.0, "median_k": 3,
    "freq_kind": "gaussian", "D0": 250, "butter_n": 2,
    "sharpen_c": 1.0, "canny": (50, 120), "edge_method": "canny",
}
# Ảnh Module 1 đánh giá "dat" thì xử lý nhẹ để giữ nguyên đường vân
CFG_DAT = {"match_weight": 0.3, "local_weight": 0.0, "D0": 300, "sharpen_c": 0.3}


def process(path, out_root, cfg, ref, tpl, overrides):
    out = out_root / Path(path).stem
    out.mkdir(parents=True, exist_ok=True)
    gray, qa = m1.run(path, out)
    if qa["labels"] == ["dat"]:
        cfg = {**cfg, **CFG_DAT, **overrides}  # tham số dòng lệnh được ưu tiên
    photo, mask, roi = m2.run(gray, out, cfg)
    matched, local = m3.run(photo, ref, mask, out, cfg)
    big, s = m1.resize_to(gray, cfg["target"])
    big_tpl = m2.upscale(tpl, cfg["tpl_scale"])
    if any(t > i for t, i in zip(big_tpl.shape, local.shape)):
        big_tpl = big_tpl[:local.shape[0], :local.shape[1]]  # ảnh quá hẹp
    clean, (x, y, score) = m4.run(local, big_tpl, out, cfg)
    x, y = round(x / s), round(y / s)  # quy về toạ độ ảnh gốc
    freq = m5.run(clean, out, cfg)
    sharp, edges, _ = m6.run(freq, mask, out, cfg)
    comp = m7.run(sharp, edges, mask, out)

    stages = {"1 Gốc": gray, "2 Quang học": photo, "ROI": mask, "3 Histogram": local,
              "4 Không gian": clean, "5 Tần số": freq, "6 Làm nét": sharp, "6 Biên": edges}
    fig, axes = plt.subplots(2, 4, figsize=(10, 6))
    for ax, (title, im) in zip(axes.ravel(), stages.items()):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    h, w = (v / s for v in big_tpl.shape)
    axes[0, 0].add_patch(plt.Rectangle((x, y), w, h, fill=False, color="red"))
    fig.tight_layout()
    fig.savefig(out / "tong_hop.png", dpi=150)
    plt.close(fig)

    result = {
        "file": qa["file"], "nhan": qa["labels"], "roi_percent": roi,
        "vi_tri": {"x": x, "y": y, "cosin": score},
        "chi_so": {k: m1.metrics(v) for k, v in
                   {"goc": gray, "quang_hoc": photo, "histogram": local,
                    "khong_gian": clean, "tan_so": freq, "lam_net": sharp}.items()},
        "psnr": m4.psnr_table(big), "nen": comp,
    }
    (out / "ket_qua.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--D0", type=float)
    ap.add_argument("--freq_kind", choices=["ideal", "gaussian", "butterworth"])
    ap.add_argument("--median_k", type=int)
    args = ap.parse_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "image"}
    cfg = {**CFG, **overrides}

    for mod in (m1, m2, m3, m4, m5, m6, m7):
        mod.self_test()
    print("Kiểm chứng hộp trắng: ĐẠT")

    ref = m1.read_gray(ROOT / "data" / "golden_ref.png")
    tpl = m1.read_gray(ROOT / "data" / "template.png")
    files = ([Path(args.image)] if args.image else sorted(
        p for p in (ROOT / "data" / "raw").iterdir()
        if p.suffix.lower() in m1.EXTENSIONS))
    if not files:
        sys.exit("Không có ảnh nào trong data/raw")

    out_root = ROOT / "outputs"
    rows = []
    for f in files:
        try:
            r = process(f, out_root, cfg, ref, tpl, overrides)
        except ValueError as e:  # một ảnh hỏng không làm dừng cả loạt
            print(e)
            continue
        row = {"file": r["file"], "nhan": "+".join(r["nhan"]),
               "ROI_%": round(r["roi_percent"], 1)}
        for stage in ("goc", "lam_net"):
            for k, v in r["chi_so"][stage].items():
                row[f"{k}_{stage}"] = round(v, 2)
        row.update({"x": r["vi_tri"]["x"], "y": r["vi_tri"]["y"],
                    "cosin": round(r["vi_tri"]["cosin"], 3),
                    "Cr_archive": round(r["nen"]["archive"]["Cr"], 2),
                    "giai_nen_khop": r["nen"]["khop"]})
        rows.append(row)
        print(f"{row['file']}: nhãn={row['nhan']} ROI={row['ROI_%']}% "
              f"vị trí=({row['x']},{row['y']}) cos={row['cosin']} Cr={row['Cr_archive']}")

    if not rows:
        sys.exit("Không xử lý được ảnh nào")
    name = "tong_hop_mot_anh.csv" if args.image else "tong_hop.csv"
    with open(out_root / name, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Xong. Kết quả nằm trong thư mục outputs/")


if __name__ == "__main__":
    main()
