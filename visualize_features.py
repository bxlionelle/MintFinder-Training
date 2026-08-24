"""
=============================================================
  Classical Feature Visualizer
  Shows: GrabCut | Hu Moments | Canny Edges | Gabor Filters
  Usage: python visualize_features.py path\to\image.jpg

  Pipeline Order (matches training & prediction exactly):
    Original → GrabCut → Hu Moments + Canny + Gabor
=============================================================
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import pillow_heif

pillow_heif.register_heif_opener()

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
IMG_SIZE = (224, 224)

# ─────────────────────────────────────────────────────────────
#  LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────
def load_image(path):
    p = Path(path)
    if p.suffix.lower() in (".heic", ".heif"):
        img_rgb = np.array(Image.open(p).convert("RGB"))
        img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imread(str(p))
    if img is None:
        print(f"[ERROR] Could not read image: {path}")
        sys.exit(1)
    img = cv2.resize(img, IMG_SIZE)
    return img


# ─────────────────────────────────────────────────────────────
#  STAGE 0 — GRABCUT
# ─────────────────────────────────────────────────────────────
def apply_grabcut(img):
    """
    Isolate foreground subject using GrabCut.
    Returns: (grabcut_result, fg_mask, rect)
    Matches training/prediction pipeline exactly.
    """
    try:
        mask      = np.zeros(img.shape[:2], np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        h, w   = img.shape[:2]
        margin = int(min(h, w) * 0.1)
        rect   = (margin, margin, w - 2 * margin, h - 2 * margin)

        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

        fg_mask = np.where(
            (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0
        ).astype(np.uint8)

        # Fallback if mask is too empty
        if fg_mask.sum() < (h * w * 0.05):
            print("  [WARN] GrabCut mask too sparse — using original image")
            return img, np.ones((h, w), dtype=np.uint8), rect, False

        result = img * fg_mask[:, :, np.newaxis]
        return result, fg_mask, rect, True

    except Exception as e:
        print(f"  [WARN] GrabCut failed ({e}) — using original image")
        h, w = img.shape[:2]
        return img, np.ones((h, w), dtype=np.uint8), (0, 0, w, h), False


# ─────────────────────────────────────────────────────────────
#  STAGE 1 — HU MOMENTS
# ─────────────────────────────────────────────────────────────
def compute_hu_moments(gray):
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    moments   = cv2.moments(binary)
    hu        = cv2.HuMoments(moments).flatten()
    hu_log    = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return binary, hu_log


# ─────────────────────────────────────────────────────────────
#  STAGE 2 — CANNY EDGES
# ─────────────────────────────────────────────────────────────
def compute_canny(gray):
    edges = cv2.Canny(gray, 50, 150)
    grid  = 4
    h, w  = edges.shape
    cell_h, cell_w = h // grid, w // grid
    density_grid   = np.zeros((grid, grid))
    for i in range(grid):
        for j in range(grid):
            cell = edges[
                i * cell_h:(i + 1) * cell_h,
                j * cell_w:(j + 1) * cell_w
            ]
            density_grid[i, j] = np.sum(cell) / (cell.size + 1e-10)
    return edges, density_grid


# ─────────────────────────────────────────────────────────────
#  STAGE 3 — GABOR FILTERS
# ─────────────────────────────────────────────────────────────
def compute_gabor(gray):
    results = {}
    for sigma in [4.0, 8.0]:
        for angle in [0, 45, 90, 135]:
            kernel   = cv2.getGaborKernel(
                (31, 31), sigma, np.deg2rad(angle),
                10.0, 0.5, 0, ktype=cv2.CV_32F
            )
            filtered = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
            results[f"σ={sigma:.0f}  θ={angle}°"] = filtered
    return results


# ─────────────────────────────────────────────────────────────
#  VISUALIZE ALL
# ─────────────────────────────────────────────────────────────
def visualize(image_path):
    print(f"\n  Visualizing features for: {image_path}")

    # ── Load ──────────────────────────────────────────────────
    img_bgr = load_image(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ── GrabCut ───────────────────────────────────────────────
    gc_bgr, fg_mask, rect, gc_success = apply_grabcut(img_bgr)
    gc_rgb  = cv2.cvtColor(gc_bgr, cv2.COLOR_BGR2RGB)

    # Draw rect on original for reference
    orig_with_rect = img_rgb.copy()
    rx, ry, rw, rh = rect
    cv2.rectangle(orig_with_rect, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 2)

    # ── Classical features on GrabCut output ─────────────────
    gray           = cv2.cvtColor(gc_bgr, cv2.COLOR_BGR2GRAY)
    binary, hu_log = compute_hu_moments(gray)
    edges, density_grid = compute_canny(gray)
    gabor_results  = compute_gabor(gray)

    # ── Colors ────────────────────────────────────────────────
    C_GC    = "#fb923c"   # orange  — GrabCut
    C_HU    = "#4ade80"   # green   — Hu Moments
    C_CANNY = "#60a5fa"   # blue    — Canny
    C_GABOR = "#f472b6"   # pink    — Gabor

    def styled_title(ax, title, color):
        ax.set_title(title, fontsize=8.5, color=color, fontweight="bold", pad=4)

    # ══════════════════════════════════════════════════════════
    #  FIGURE 1 — GrabCut + Hu Moments + Canny
    # ══════════════════════════════════════════════════════════
    fig = plt.figure(figsize=(20, 26), facecolor="#0f0f0f")
    fig.suptitle(
        f"Feature Visualization Pipeline\n{image_path}",
        fontsize=15, fontweight="bold", color="white", y=0.99
    )

    gs = gridspec.GridSpec(
        7, 8,
        figure=fig,
        hspace=0.55, wspace=0.35,
        top=0.96, bottom=0.02,
        left=0.04, right=0.97
    )

    # ── Row 0: Original side by side GrabCut result ──────────
    ax_orig = fig.add_subplot(gs[0, 0:4])
    ax_orig.imshow(orig_with_rect)
    ax_orig.set_title("① Original Image\n(yellow = GrabCut hint rect)",
                       fontsize=10, color="white", fontweight="bold", pad=5)
    ax_orig.axis("off")

    ax_gc_out = fig.add_subplot(gs[0, 4:8])
    ax_gc_out.imshow(gc_rgb)
    gc_label = "② GrabCut Result  ✅" if gc_success else "② GrabCut Result  ⚠️ fallback"
    ax_gc_out.set_title(gc_label, fontsize=10, color=C_GC, fontweight="bold", pad=5)
    ax_gc_out.axis("off")

    # ── Row 1: GrabCut mask details ──────────────────────────
    ax_gc_lbl = fig.add_subplot(gs[1, :])
    ax_gc_lbl.text(0.0, 0.5, "⓪ GRABCUT  —  Foreground Isolation",
                   transform=ax_gc_lbl.transAxes,
                   fontsize=12, fontweight="bold", color=C_GC, va="center")
    ax_gc_lbl.axis("off")

    # Foreground mask
    ax_mask = fig.add_subplot(gs[2, 0:3])
    ax_mask.imshow(fg_mask, cmap="Oranges")
    styled_title(ax_mask, "Foreground Mask\n(white = kept pixels)", C_GC)
    ax_mask.axis("off")

    # Difference map (what was removed)
    diff = cv2.absdiff(img_rgb, gc_rgb)
    ax_diff = fig.add_subplot(gs[2, 3:6])
    ax_diff.imshow(diff)
    styled_title(ax_diff, "Removed Background\n(pixels set to 0)", C_GC)
    ax_diff.axis("off")

    # Coverage stat
    ax_stat = fig.add_subplot(gs[2, 6:8])
    h, w    = fg_mask.shape
    coverage = fg_mask.sum() / (h * w) * 100
    ax_stat.set_facecolor("#1a1a1a")
    ax_stat.axis("off")
    ax_stat.text(0.5, 0.65, f"{coverage:.1f}%",
                 ha="center", va="center", fontsize=28,
                 fontweight="bold", color=C_GC,
                 transform=ax_stat.transAxes)
    ax_stat.text(0.5, 0.35, "foreground\ncoverage",
                 ha="center", va="center", fontsize=9,
                 color="#aaaaaa", transform=ax_stat.transAxes)
    styled_title(ax_stat, "Coverage Stat", C_GC)

    # ══════════════════════════════════════════════════════════
    #  SECTION — HU MOMENTS
    # ══════════════════════════════════════════════════════════
    ax_hu_lbl = fig.add_subplot(gs[3, :])
    ax_hu_lbl.text(0.0, 0.5, "① HU MOMENTS  —  Shape Descriptor  (on GrabCut output)",
                   transform=ax_hu_lbl.transAxes,
                   fontsize=12, fontweight="bold", color=C_HU, va="center")
    ax_hu_lbl.axis("off")

    ax_bin = fig.add_subplot(gs[4, 0:3])
    ax_bin.imshow(binary, cmap="Greens")
    styled_title(ax_bin, "Binary Threshold\n(input to Hu)", C_HU)
    ax_bin.axis("off")

    ax_hu = fig.add_subplot(gs[4, 3:8])
    bars  = ax_hu.bar(
        [f"h{i+1}" for i in range(7)], hu_log,
        color=[C_HU] * 7, edgecolor="white", linewidth=0.5, alpha=0.85
    )
    for bar, val in zip(bars, hu_log):
        ax_hu.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.05 if val >= 0 else -0.3),
            f"{val:.2f}", ha="center", va="bottom",
            fontsize=7.5, color="white"
        )
    ax_hu.set_facecolor("#1a1a1a")
    ax_hu.tick_params(colors="white", labelsize=8)
    ax_hu.spines[:].set_color("#333333")
    ax_hu.set_ylabel("Log-scaled value", color="white", fontsize=8)
    styled_title(ax_hu, "7 Hu Moment Values  (log-scaled)", C_HU)

    # ══════════════════════════════════════════════════════════
    #  SECTION — CANNY EDGES
    # ══════════════════════════════════════════════════════════
    ax_ca_lbl = fig.add_subplot(gs[5, :])
    ax_ca_lbl.text(0.0, 0.5, "② CANNY EDGE DETECTION  —  Edge Descriptor  (on GrabCut output)",
                   transform=ax_ca_lbl.transAxes,
                   fontsize=12, fontweight="bold", color=C_CANNY, va="center")
    ax_ca_lbl.axis("off")

    ax_edge = fig.add_subplot(gs[6, 0:3])
    ax_edge.imshow(edges, cmap="Blues")
    styled_title(ax_edge, "Canny Edge Map", C_CANNY)
    ax_edge.axis("off")

    ax_den = fig.add_subplot(gs[6, 3:6])
    ax_den.imshow(density_grid, cmap="Blues", aspect="auto")
    for i in range(4):
        for j in range(4):
            ax_den.text(j, i, f"{density_grid[i, j]:.3f}",
                        ha="center", va="center",
                        color="white", fontsize=7, fontweight="bold")
    ax_den.set_xticks(range(4))
    ax_den.set_yticks(range(4))
    ax_den.tick_params(colors="white", labelsize=7)
    styled_title(ax_den, "Edge Density Grid (4×4)\n16 features", C_CANNY)

    ax_den_bar = fig.add_subplot(gs[6, 6:8])
    flat = density_grid.flatten()
    ax_den_bar.bar(range(16), flat, color=C_CANNY, alpha=0.8, edgecolor="white", linewidth=0.3)
    ax_den_bar.set_facecolor("#1a1a1a")
    ax_den_bar.tick_params(colors="white", labelsize=6)
    ax_den_bar.spines[:].set_color("#333333")
    ax_den_bar.set_xlabel("Cell index", color="white", fontsize=7)
    styled_title(ax_den_bar, "Density per Cell", C_CANNY)

    plt.savefig("feature_visualization_part1.png", dpi=150,
                bbox_inches="tight", facecolor="#0f0f0f")
    plt.close()
    print("  feature_visualization_part1.png saved  (GrabCut + Hu Moments + Canny)")

    # ══════════════════════════════════════════════════════════
    #  FIGURE 2 — GABOR FILTERS
    # ══════════════════════════════════════════════════════════
    keys   = list(gabor_results.keys())
    n_cols = 4
    n_rows = 2

    fig2, axes2 = plt.subplots(
        n_rows + 1, n_cols,
        figsize=(18, 10),
        facecolor="#0f0f0f"
    )
    fig2.suptitle(
        "③ GABOR FILTERS  —  Texture / Frequency Descriptor  (on GrabCut output)",
        fontsize=13, fontweight="bold", color=C_GABOR, y=1.01
    )

    for j in range(n_cols):
        ax_ref = axes2[0, j]
        if j == 0:
            ax_ref.imshow(gc_rgb)
            ax_ref.set_title("GrabCut Output\n(Gabor input)",
                             fontsize=9, color=C_GC, fontweight="bold")
            ax_ref.axis("off")
        elif j == 1:
            ax_ref.imshow(gray, cmap="gray")
            ax_ref.set_title("Grayscale\n(from GrabCut)",
                             fontsize=9, color="white", fontweight="bold")
            ax_ref.axis("off")
        elif j == 2:
            means = [gabor_results[k].mean() for k in keys]
            stds  = [gabor_results[k].std()  for k in keys]
            ax_ref.axis("off")
            ax_ref.set_facecolor("#1a1a1a")
            table_data = [[k, f"{m:.1f}", f"{s:.1f}"]
                          for k, m, s in zip(keys, means, stds)]
            tbl = ax_ref.table(
                cellText=table_data,
                colLabels=["Filter", "Mean", "Std"],
                loc="center", cellLoc="center"
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7)
            for (r, c), cell in tbl.get_celld().items():
                cell.set_facecolor("#1a1a1a" if r > 0 else "#2a2a2a")
                cell.set_text_props(color="white")
                cell.set_edgecolor("#444444")
            ax_ref.set_title("Feature Summary\n(Mean & Std per filter)",
                             fontsize=9, color=C_GABOR, fontweight="bold")
        else:
            ax_ref.axis("off")

    for idx, key in enumerate(keys):
        row = (idx // n_cols) + 1
        col = idx % n_cols
        ax  = axes2[row, col]
        ax.imshow(gabor_results[key], cmap="magma")
        ax.set_title(key, fontsize=8.5, color=C_GABOR, fontweight="bold", pad=3)
        ax.set_xlabel(
            f"mean={gabor_results[key].mean():.1f}  std={gabor_results[key].std():.1f}",
            fontsize=7, color="#aaaaaa"
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("feature_visualization_part2.png", dpi=150,
                bbox_inches="tight", facecolor="#0f0f0f")
    plt.close()
    print("  feature_visualization_part2.png saved  (Gabor Filters)")

    # ── Summary ───────────────────────────────────────────────
    print(f"""
  Pipeline applied:
    Original Image
        ↓
    GrabCut  (foreground coverage: {coverage:.1f}%)
        ↓
    Hu Moments  → 7 features
    Canny Edges → 16 features
    Gabor       → 16 features
                  ─────────
                  39 total

  Output files:
    feature_visualization_part1.png  ← GrabCut + Hu Moments + Canny
    feature_visualization_part2.png  ← Gabor Filters
    """)


# ─────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_features.py <path_to_image.jpg>")
        sys.exit(1)
    visualize(sys.argv[1])
