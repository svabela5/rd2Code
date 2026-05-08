import os
import cv2
import numpy as np
import scipy.io as sio
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as ticker

# ==========================================
# COLOUR PALETTE (matches paper aesthetics)
# ==========================================
PURPLE = "#534AB7"
TEAL   = "#0F6E56"
CORAL  = "#993C1D"
BLUE   = "#185FA5"
GRAY   = "#5F5E5A"

plt.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

# ==========================================
# 3D GENERIC FACE MODEL
# ==========================================
model_points_3D = np.array([
    (0.0,    0.0,    0.0),
    (0.0,  -330.0,  -65.0),
    (-225.0, 170.0, -135.0),
    ( 225.0, 170.0, -135.0),
    (-150.0,-150.0, -125.0),
    ( 150.0,-150.0, -125.0),
], dtype=np.float64)

# ==========================================
# PnP SOLVER
# ==========================================
def calculate_head_pose(image_points_2D, image_size):
    start_time = time.perf_counter()
    focal_length = image_size[1]
    center = (image_size[1] / 2, image_size[0] / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype="double")

    success, rvec, tvec = cv2.solvePnP(
        model_points_3D, image_points_2D,
        camera_matrix, None, flags=cv2.SOLVEPNP_EPNP
    )
    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    pitch = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
    yaw   = np.degrees(np.arctan2(-rmat[2, 0], np.sqrt(rmat[0, 0]**2 + rmat[1, 0]**2)))
    roll  = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))

    if pitch >  90: pitch -= 180
    if pitch < -90: pitch += 180

    latency_ms = (time.perf_counter() - start_time) * 1000
    return {"pitch": pitch, "yaw": yaw, "roll": roll, "latency_ms": latency_ms}

# ==========================================
# BENCHMARK RUNNER — returns raw arrays
# ==========================================
def run_benchmark(dataset_path):
    print("Starting PnP Benchmark on AFLW2000-3D...")
    gt_yaws, gt_pitches = [], []
    pred_yaws, pred_pitches = [], []
    yaw_errors, pitch_errors, latencies = [], [], []

    mat_files = [f for f in os.listdir(dataset_path) if f.endswith(".mat")]

    for mat_filename in mat_files:
        mat_path = os.path.join(dataset_path, mat_filename)
        try:
            mat_data  = sio.loadmat(mat_path)
            pose_para = mat_data["Pose_Para"][0]
            gt_pitch  = np.degrees(pose_para[0])
            gt_yaw    = np.degrees(pose_para[1])

            pt3d = mat_data["pt3d_68"]
            idx  = [30, 8, 36, 45, 48, 54]
            points_2D = np.array(
                [(pt3d[0][i], pt3d[1][i]) for i in idx], dtype=np.float64
            )

            results = calculate_head_pose(points_2D, (450, 450))
            if results is None:
                continue

            gt_yaws.append(gt_yaw);       gt_pitches.append(gt_pitch)
            pred_yaws.append(results["yaw"]); pred_pitches.append(results["pitch"])
            yaw_errors.append(abs(gt_yaw   - results["yaw"]))
            pitch_errors.append(abs(gt_pitch - results["pitch"]))
            latencies.append(results["latency_ms"])

        except Exception:
            continue

    return (
        np.array(gt_yaws),    np.array(pred_yaws),
        np.array(gt_pitches), np.array(pred_pitches),
        np.array(yaw_errors), np.array(pitch_errors),
        np.array(latencies),
    )

# ==========================================
# INDIVIDUAL CHART EXPORTERS
# ==========================================

def save_scatter_plot(gt, pred, label, color, out_dir):
    """Saves a single scatter plot for Yaw or Pitch."""
    fig, ax = plt.subplots(figsize=(6, 6))
    lim = max(abs(gt).max(), abs(pred).max()) * 1.05
    
    ax.scatter(gt, pred, alpha=0.25, s=8, color=color, rasterized=True)
    ax.plot([-lim, lim], [-lim, lim], color=GRAY, linewidth=1.5, linestyle="--", label="Perfect prediction")
    
    ax.set_xlabel(f"Ground Truth {label} (°)")
    ax.set_ylabel(f"Predicted {label} (°)")
    ax.set_title(f"PnP Prediction Accuracy: {label}", fontweight="bold")
    
    mae = np.mean(np.abs(gt - pred))
    ax.text(0.05, 0.9, f"MAE = {mae:.2f}°", transform=ax.transAxes, 
            fontweight="bold", bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"scatter_{label.lower()}.png"))
    plt.close(fig)

def save_mae_comparison(yaw_err, pitch_err, out_dir):
    """Saves the MAE bar chart relative to the 5° target threshold."""
    fig, ax = plt.subplots(figsize=(6, 5))
    mae_val = [np.mean(yaw_err), np.mean(pitch_err)]
    
    bars = ax.bar(["Yaw", "Pitch"], mae_val, color=[PURPLE, TEAL], width=0.5)
    ax.axhline(5, color=CORAL, linewidth=1.5, linestyle="--", label="Hypothesis Threshold (5°)")
    
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f"{bar.get_height():.2f}°", ha='center', fontweight='bold')
    
    ax.set_ylabel("Mean Absolute Error (°)")
    ax.set_title("Prediction Error by Axis", fontweight="bold")
    ax.legend()
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "mae_comparison.png"))
    plt.close(fig)

def save_latency_comparison(avg_lat, out_dir):
    """Saves the latency comparison vs YOLOv8 baseline."""
    fig, ax = plt.subplots(figsize=(6, 5))
    yolov8_lat = 12.94 
    
    ax.bar(["PnP (Ours)", "YOLOv8 (Baseline)"], [avg_lat, yolov8_lat], color=[BLUE, CORAL], width=0.5)
    ax.set_yscale("log")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("Computational Efficiency Comparison", fontweight="bold")
    
    speedup = yolov8_lat / avg_lat
    ax.text(0.5, 0.5, f"{speedup:.0f}x Faster", transform=ax.transAxes, 
            ha='center', color=BLUE, fontweight='bold', fontsize=12)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "latency_comparison.png"))
    plt.close(fig)

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    DATA_DIR = "./AFLW2000"
    OUT_DIR = "./Figures_Individual"
    os.makedirs(OUT_DIR, exist_ok=True)

    (gt_y, pred_y, gt_p, pred_p, y_err, p_err, lats) = run_benchmark(DATA_DIR)

    if len(y_err) > 0:
        # Saving charts individually for paper placement
        save_scatter_plot(gt_y, pred_y, "Yaw", PURPLE, OUT_DIR)
        save_scatter_plot(gt_p, pred_p, "Pitch", TEAL, OUT_DIR)
        save_mae_comparison(y_err, p_err, OUT_DIR)
        save_latency_comparison(np.mean(lats), OUT_DIR)
        print(f"Charts saved to {OUT_DIR}")