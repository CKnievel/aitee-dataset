"""
main.py – Automatic netlist generation from hand-drawn circuits.

Workflow:
    1. Load image and scale to target size
    2. Object detection using YOLO (components, crossings, labels)
    3. Edge extraction and line computation
    4. Connection analysis and netlist generation
    5. (Optional) Visualization and export of detected lines
"""

import csv
import json
import os
import random
import select
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import cv2
from ultralytics import YOLO

import PreprocessingNetlist
from PreprocessingNetlist import (
    resize_image,
    create_edges,
    generate_all_lines,
    remove_unnecessary_lines,
    compute_connections2,
    find_intersections_with_boxes,
    split_lines_on_boundingboxes,
    create_netlist,
    visualize_connection_nodes,
)

# ──────────────────────────── Configuration ────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent

IMAGES_PATH = PROJECT_ROOT / ".." / "Code-Netlistenumwandlung"/"Datensatz"/"images"
VIS_OUTPUT_DIR = PROJECT_ROOT / "output_vis"  # Folder for saved visualizations
LINES_EXPORT_DIR = PROJECT_ROOT / "Datensatz" / "lines"
MODEL_PATH = PROJECT_ROOT /"models"/"small.pt"  # Path to trained YOLO model
TARGET_WIDTH = 640
TARGET_HEIGHT = 640
PARALLEL_TOLERANCE_DEG = 10 # Max. angle (°) above which two lines are considered parallel (duplicate filter)
LOSS_THRESHOLD = 430000     # Threshold for line loss (connection filter)
YOLO_CONFIDENCE = 0.5       # YOLO confidence threshold (0.0–1.0)
MIN_POINT_DISTANCE = 35     # Min. distance (px) for merging nearby nodes
CANNY_LOW = 5              # Canny edge detection: lower threshold (lower = more sensitive)
CANNY_HIGH = 70            # Canny edge detection: upper threshold
SINGLE_IMAGE = None

# ──────────────────────────── Export Functions ─────────────────────────────────

def export_connections(img_path: str, necessary_lines: list, loss_dict: dict) -> None:
    """Exports all computed connections (with loss values) as JSON."""
    LINES_EXPORT_DIR.mkdir(exist_ok=True)
    stem = Path(img_path).stem
    out_path = LINES_EXPORT_DIR / f"{stem}_all_connections.json"

    conn_serial = []
    for line in necessary_lines:
        p1, p2 = line[0], line[1]
        key = (tuple(p1), tuple(p2))
        entry = {
            "start": [int(p1[0]), int(p1[1])],
            "end":   [int(p2[0]), int(p2[1])],
        }
        loss_value = loss_dict.get(key)
        if loss_value is not None:
            entry["loss"] = float(loss_value)
        conn_serial.append(entry)

    with open(out_path, "w") as f:
        json.dump(conn_serial, f, indent=2)
    print(f"  -> Connections exported: {out_path.name}")


def export_lines(img_path: str, cluster_lines_list: list, lines_not_used: list) -> None:
    """Exports detected line segments (cluster + unused) as JSON."""
    LINES_EXPORT_DIR.mkdir(exist_ok=True)
    stem = Path(img_path).stem
    out_path = LINES_EXPORT_DIR / f"{stem}_lines.json"

    serial = {"around_bboxes": [], "not_used": []}

    for group in cluster_lines_list:
        grp_serial = []
        for line in group:
            try:
                p1 = line[0][0][:2] if len(line[0]) > 2 else line[0]
                p2 = line[1][0][:2] if len(line[1]) > 2 else line[1]
            except Exception:
                p1, p2 = tuple(line[0]), tuple(line[1])
            grp_serial.append({
                "start": [int(p1[0]), int(p1[1])],
                "end":   [int(p2[0]), int(p2[1])],
            })
        serial["around_bboxes"].append(grp_serial)

    for line in lines_not_used:
        serial["not_used"].append({
            "start": [int(line[0][0]), int(line[0][1])],
            "end":   [int(line[1][0]), int(line[1][1])],
        })

    with open(out_path, "w") as f:
        json.dump(serial, f, indent=2)
    print(f"  -> Lines exported: {out_path.name}")


# ──────────────────────────── Core Logic ───────────────────────────────────────

def build_loss_dict(lines_with_loss: list) -> dict:
    """Creates a dictionary for fast loss lookup per line."""
    loss_dict = {}
    for item in lines_with_loss:
        key = (tuple(item["line"][0]), tuple(item["line"][1]))
        loss_dict[key] = item["loss"]
    return loss_dict


def convert_to_netlist(img_path: str, export: bool = False, show: dict = None) -> str | None:
    """
    Generates a netlist from a circuit image.

    Args:
        img_path:  Path to the input image.
        export:    If True, detected lines are exported as JSON.
        show:      Dict with individual visualization switches:
                     "yolo"        – YOLO detection image
                     "cluster"     – Detected cluster centers
                     "all_lines"   – All computed connections
                     "correct"     – Filtered correct connections
                     "two_poles"   – Two-pole connection points
                     "lines_bb"    – Lines around bounding boxes
                     "finished"    – Finished line extraction
                     "nodes"       – Final result with node labels (N001..)

    Returns:
        None on success, error type name on failure.
    """
    if show is None:
        show = {}
    
    # Configure visualization output
    PreprocessingNetlist.VIS_OUTPUT_DIR = VIS_OUTPUT_DIR
    PreprocessingNetlist.VIS_CURRENT_STEM = Path(img_path).stem
    VIS_OUTPUT_DIR.mkdir(exist_ok=True)
    
    try:
        # ── Load and prepare image ──
        img = cv2.imread(img_path)
        img = resize_image(img, TARGET_WIDTH, TARGET_HEIGHT)
        output_image = img.copy()
        output_image2 = img.copy()

        # ── YOLO object detection ──
        start_detection = time.perf_counter()
        model = YOLO(MODEL_PATH)
        results = model.predict(source=output_image, conf=YOLO_CONFIDENCE, show=show.get("yolo", False), verbose=False)

        bounding_boxes_two_poles, bounding_boxes_ident, corners_crossings, \
            pos_labels, pos_components, image_boundingbox = \
            PreprocessingNetlist.use_yolo(results, output_image, output_image2, min_point_distance=MIN_POINT_DISTANCE)
        detection_time = time.perf_counter() - start_detection

        # ── Edge and contour detection ──
        start_reconstruction = time.perf_counter()
        edges, contours = create_edges(output_image, divider_contours=4, canny_low=CANNY_LOW, canny_high=CANNY_HIGH)

        # ── Compute connection lines ──
        all_connections = generate_all_lines(corners_crossings, min_point_distance=MIN_POINT_DISTANCE)
        necessary_lines = remove_unnecessary_lines(all_connections, tolerance_deg=PARALLEL_TOLERANCE_DEG)
        correct_connections, lines_with_loss = compute_connections2(
            necessary_lines, contours, bounding_boxes_two_poles, threshold_loss=LOSS_THRESHOLD
        )

        loss_dict = build_loss_dict(lines_with_loss)

        # ── Optional export of connections ──
        if export:
            try:
                export_connections(img_path, necessary_lines, loss_dict)
            except Exception as e:
                print(f"  ! Connection export failed: {e}")

        # ── Check: At least 2 connections required ──
        if len(correct_connections) < 2:
            print("  ERROR: Too few connections detected.")
            return "TooFewConnections"

        # ── Intersections & netlist generation ──
        lines_with_connections_between, lines_not_used, two_pole_points = \
            find_intersections_with_boxes(correct_connections, bounding_boxes_two_poles)

        lines_around_bounding_boxes = split_lines_on_boundingboxes(lines_with_connections_between)
        cluster_lines_list, netlist = create_netlist(lines_around_bounding_boxes, lines_not_used)
        reconstruction_time = time.perf_counter() - start_reconstruction

        # ── Output netlist ──
        print("\n  NETLIST:")
        for element in netlist:
            print(f"    {element}")

        # ── Visualizations (individually toggleable) ──
        if show.get("cluster"):
            PreprocessingNetlist.visualize_cluster(output_image, corners_crossings)
        if show.get("all_lines"):
            PreprocessingNetlist.visualize_connections(output_image, all_connections, "All Connections")
        if show.get("correct"):
            PreprocessingNetlist.visualize_connections(output_image, correct_connections, "Correct Connections")
        if show.get("two_poles"):
            PreprocessingNetlist.visualize_two_pole_points(output_image, two_pole_points)
        if show.get("lines_bb"):
            image_two_poles = PreprocessingNetlist.visualize_two_pole_points(output_image, two_pole_points)
            PreprocessingNetlist.visualize_lines_around_boundingboxes(
                image_two_poles, lines_around_bounding_boxes
            )
        if show.get("finished"):
            image_two_poles = PreprocessingNetlist.visualize_two_pole_points(output_image, two_pole_points)
            image_lines_bb = PreprocessingNetlist.visualize_lines_around_boundingboxes(
                image_two_poles, lines_around_bounding_boxes
            )
            PreprocessingNetlist.visualize_finished_line_extraction(
                image_lines_bb, lines_not_used
            )
        if show.get("nodes"):
            visualize_connection_nodes(
                cluster_lines_list, image_boundingbox, two_pole_points, bounding_boxes_two_poles
            )

        # ── Optional export of line segments ──
        if export:
            try:
                export_lines(img_path, cluster_lines_list, lines_not_used)
            except Exception as e:
                print(f"  ! Line export failed: {e}")

        return detection_time, reconstruction_time, len(netlist), None  # Success

    except Exception as e:
        print(f"  ERROR in {Path(img_path).name}: {e}")
        return type(e).__name__


# ──────────────────────────── Batch Processing ─────────────────────────────────

def loop_for_all_images(shuffle: bool = False, export: bool = False, show: dict = None) -> None:
    """
    Processes all images in the dataset sequentially.

    Args:
        shuffle:  If True, images are processed in random order
                  (each image appears exactly once).
        export:   If True, detected lines are exported as JSON.
        show:     Dict with individual visualization switches (see convert_to_netlist).
    """
    if show is None:
        show = {}
    image_data = [f for f in os.listdir(IMAGES_PATH) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    if shuffle:
        random.shuffle(image_data)
        print(">>> Images will be processed in random order <<<\n")

    total_images = len(image_data)
    success_count = 0
    error_counts: dict[str, int] = {}
    results_list = []

    for idx, image in enumerate(image_data):
        img_path = os.path.join(IMAGES_PATH, image)

        print(f"\n{'=' * 70}")
        print(f"  Image {idx + 1}/{total_images}: {image}")
        print(f"{'=' * 70}")

        result = convert_to_netlist(img_path, export=export, show=show)

        if isinstance(result, tuple):
            det_t, rec_t, num_comp, error_type = result
        else:
            error_type = result
            det_t = rec_t = num_comp = None

        if error_type:
            error_counts[error_type] = error_counts.get(error_type, 0) + 1
        else:
            success_count += 1
            results_list.append([image, num_comp, det_t, rec_t])

        # Continue automatically when saving to files, otherwise wait for input
        remaining = total_images - idx - 1
        if remaining > 0 and PreprocessingNetlist.VIS_OUTPUT_DIR is None:
            print(f"\n>>> Press ENTER for next circuit ({remaining} remaining) ...")
            while True:
                cv2.waitKey(100)  # Process OpenCV events (100ms)
                if select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.readline()
                    break
            cv2.destroyAllWindows()

    # ── Statistics ──
    print(f"\n{'=' * 70}")
    print("  PROCESSING STATISTICS")
    print(f"{'=' * 70}")
    print(f"  Total:       {total_images}")
    print(f"  Successful:  {success_count}  ({100 * success_count / total_images:.1f}%)")
    print(f"  Errors:      {total_images - success_count}  ({100 * (total_images - success_count) / total_images:.1f}%)")
    if error_counts:
        print("\n  Error types:")
        for err, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"    {err}: {count}x")
    print(f"{'=' * 70}")

    # ── Save performance metrics to CSV ──
    csv_file = PROJECT_ROOT / "performance_metrics.csv"
    with open(csv_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Num_Components", "Detection_Time_sec", "Reconstruction_Time_sec"])
        writer.writerows(results_list)
    print(f"  -> Performance metrics saved: {csv_file.name}")


# ──────────────────────────── Performance Plot ────────────────────────────────

def plot_performance_metrics() -> None:
    """Generates a performance histogram from the saved CSV data."""
    csv_file = PROJECT_ROOT / "performance_metrics.csv"
    if not csv_file.exists():
        print("  ! CSV file not found for plotting.")
        return

    data = []
    with open(csv_file, mode="r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                "Num_Components": int(row["Num_Components"]),
                "Detection_Time_sec": float(row["Detection_Time_sec"]),
                "Reconstruction_Time_sec": float(row["Reconstruction_Time_sec"]),
            })

    # Exclude the first entry (warm-up run)
    if len(data) > 1:
        data = data[1:]
    if not data:
        print("  ! Not enough data to plot.")
        return

    grouped_data: dict[int, dict[str, list]] = {}
    for entry in data:
        n = entry["Num_Components"]
        if n not in grouped_data:
            grouped_data[n] = {"det": [], "rec": []}
        grouped_data[n]["det"].append(entry["Detection_Time_sec"])
        grouped_data[n]["rec"].append(entry["Reconstruction_Time_sec"])

    unique_n = sorted(grouped_data.keys())

    print("\n  Netlist distribution per component count:")
    for n in unique_n:
        print(f"    {n} components: {len(grouped_data[n]['det'])} netlist(s)")

    det_means = [np.mean(grouped_data[n]["det"]) for n in unique_n]
    det_stds  = [np.std(grouped_data[n]["det"])  for n in unique_n]
    rec_means = [np.mean(grouped_data[n]["rec"]) for n in unique_n]
    rec_stds  = [np.std(grouped_data[n]["rec"])  for n in unique_n]

    det_coef   = np.polyfit(unique_n, det_means, 1)
    det_fit_fn = np.poly1d(det_coef)

    def fit_quadratic_origin(x, y):
        x, y = np.array(x), np.array(y)
        A = np.column_stack([x**2, x])
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        return coef

    rec_coef = fit_quadratic_origin(unique_n, rec_means)
    def rec_fit_fn(x): return rec_coef[0] * x**2 + rec_coef[1] * x

    def r_squared(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / (ss_tot + 1e-9)

    det_r2 = r_squared(np.array(det_means), det_fit_fn(np.array(unique_n)))
    rec_r2 = r_squared(np.array(rec_means), np.array([rec_fit_fn(n) for n in unique_n]))

    print("\n  Curve Fitting Estimates (Big-O based):")
    print(f"    Detection (linear):         y = {det_coef[0]:.6f}x + {det_coef[1]:.4f}  (R² = {det_r2:.4f})")
    print(f"    Reconstruction (quadratic): y = {rec_coef[0]:.6f}x² + {rec_coef[1]:.4f}x  (R² = {rec_r2:.4f})")

    det_yerr = [[min(m, s) for m, s in zip(det_means, det_stds)], det_stds]
    rec_yerr = [[min(m, s) for m, s in zip(rec_means, rec_stds)], rec_stds]

    x_idx = np.arange(len(unique_n))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x_idx - width/2, det_means, width, yerr=det_yerr, label="Object Detection",
                   capsize=5, color="#3498db", edgecolor="black", alpha=0.8)
    bars2 = ax.bar(x_idx + width/2, rec_means, width, yerr=rec_yerr, label="Netlist Reconstruction",
                   capsize=5, color="#e74c3c", edgecolor="black", alpha=0.8)

    x_range = np.linspace(0, len(unique_n) - 1, 100)
    comp_interp = np.interp(x_range, np.arange(len(unique_n)), unique_n)
    ax.plot(x_range - width/2, [det_fit_fn(c) for c in comp_interp],
            color="#2980b9", linestyle="--", linewidth=2,
            label=f"Fit: Detection (Linear, R²={det_r2:.3f})")
    ax.plot(x_range + width/2, [rec_fit_fn(c) for c in comp_interp],
            color="#c0392b", linestyle="--", linewidth=2,
            label=f"Fit: Reconstruction (O(N²), R²={rec_r2:.3f})")

    ax.set_xlabel("Number of Components in Circuit", fontsize=12, fontweight="bold")
    ax.set_ylabel("Execution Time (seconds)", fontsize=12, fontweight="bold")
    ax.set_title("Performance Analysis: Detection vs Reconstruction Time",
                 fontsize=14, fontweight="bold", pad=20)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(unique_n)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.2f}s",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    autolabel(bars1)
    autolabel(bars2)
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "performance_histogram.png", dpi=300)
    plt.savefig(PROJECT_ROOT / "performance_histogram.pdf", dpi=300)
    print(f"  -> Plots saved: performance_histogram.png / .pdf")


def print_latency_summary() -> None:
    """Prints per-class latency statistics (mean ± std, P95) from the CSV."""
    csv_file = PROJECT_ROOT / "performance_metrics.csv"
    if not csv_file.exists():
        print("  ! CSV file not found.")
        return

    data = []
    with open(csv_file, mode="r") as f:
        for row in csv.DictReader(f):
            data.append({
                "n": int(row["Num_Components"]),
                "det": float(row["Detection_Time_sec"]),
                "rec": float(row["Reconstruction_Time_sec"]),
            })

    # Skip warm-up (first entry)
    if len(data) > 1:
        data = data[1:]
    if not data:
        print("  ! Not enough data.")
        return

    classes = [("Low", 1, 3), ("Medium", 4, 5), ("High", 6, 7)]

    print(f"\n{'=' * 70}")
    print("  LATENCY SUMMARY (per complexity class)")
    print(f"{'=' * 70}")
    for label, lo, hi in classes:
        rows = [d for d in data if lo <= d["n"] <= hi]
        if not rows:
            continue
        dets = [r["det"] for r in rows]
        recs = [r["rec"] for r in rows]
        tots = [r["det"] + r["rec"] for r in rows]
        p95 = np.percentile(tots, 95)
        print(f"  {label:>8} ({lo}–{hi} comps, N={len(rows):>3}): "
              f"det = {np.mean(dets):.3f} ± {np.std(dets):.3f} s | "
              f"rec = {np.mean(recs):.3f} ± {np.std(recs):.3f} s | "
              f"total p95 = {p95:.2f} s")
    print(f"{'=' * 70}")


# ──────────────────────────── Entry Point ──────────────────────────────────────

if __name__ == "__main__":
    show_config = {
        "yolo":        False,  # YOLO detection image
        "cluster":     False,  # Cluster centers (corners/crossings)
        "all_lines":   False,  # All computed connections
        "correct":     False,  # Filtered correct connections
        "two_poles":   False,  # Two-pole connection points
        "lines_bb":    False,  # Lines around bounding boxes
        "finished":    False,  # Finished line extraction
        "nodes":       True,   # Final result with components + nodes (N001..)
    }

    if SINGLE_IMAGE:
        # ── Single image mode ──
        img_path = Path(SINGLE_IMAGE)
        if not img_path.is_absolute():
            img_path = IMAGES_PATH / img_path
        print(f"Single image: {img_path}")
        error = convert_to_netlist(str(img_path), export=False, show=show_config)
        if error:
            print(f"ERROR: {error}")
        if PreprocessingNetlist.VIS_OUTPUT_DIR is None:
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print(f"\nVisualizations saved to: {VIS_OUTPUT_DIR}")
    else:
        # ── All images ──
        loop_for_all_images(
            shuffle=True,
            export=False,
            show=show_config,
        )
        plot_performance_metrics()
        print_latency_summary()
