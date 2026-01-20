import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# -------------------------
# KITTI-like parameters
# -------------------------
LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]  # distances in meters
STEP_SIZE = 10  # step size for evaluation


# -------------------------
# IO
# -------------------------
def load_poses(file_path: Path):
    poses = []
    with open(file_path, "r") as f:
        for line in f:
            values = list(map(float, line.strip().split()))
            if len(values) != 12:
                raise ValueError(f"Invalid pose line (expected 12 values): {line}")
            T = np.eye(4)
            T[:3, :] = np.array(values).reshape(3, 4)
            poses.append(T)
    return poses


# -------------------------
# Trajectory utilities
# -------------------------
def trajectory_distances(poses):
    dist = [0.0]
    for i in range(1, len(poses)):
        p1 = poses[i - 1][:3, 3]
        p2 = poses[i][:3, 3]
        dist.append(dist[-1] + np.linalg.norm(p1 - p2))
    return dist


def last_frame_from_length(distances, first_frame, length):
    for i in range(first_frame, len(distances)):
        if distances[i] > distances[first_frame] + length:
            return i
    return -1


# -------------------------
# Error metrics
# -------------------------
def rotation_error(T_err):
    R = T_err[:3, :3]
    trace = np.trace(R)
    d = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(d)


def translation_error(T_err):
    t = T_err[:3, 3]
    return np.linalg.norm(t)


# -------------------------
# Frame-by-frame errors
# -------------------------
def compute_frame_errors(gt_poses, est_poses):
    n = min(len(gt_poses), len(est_poses))
    frame_trans_errors = []
    frame_rot_errors = []

    for i in range(1, n):
        # Relative transformation between consecutive frames
        T_gt = np.linalg.inv(gt_poses[i - 1]) @ gt_poses[i]
        T_est = np.linalg.inv(est_poses[i - 1]) @ est_poses[i]
        T_err = np.linalg.inv(T_est) @ T_gt

        # Translation error (in meters)
        t_err = translation_error(T_err)
        frame_trans_errors.append(t_err)

        # Rotation error (in degrees)
        r_err = np.degrees(rotation_error(T_err))
        frame_rot_errors.append(r_err)

    return frame_trans_errors, frame_rot_errors


# -------------------------
# Core evaluation
# -------------------------
def evaluate_sequence(gt_poses, est_poses):
    n = min(len(gt_poses), len(est_poses))
    distances = trajectory_distances(gt_poses[:n])
    errors = []

    for first in range(0, n, STEP_SIZE):
        for length in LENGTHS:
            last = last_frame_from_length(distances, first, length)
            if last < 0 or last >= n or last == first:
                continue

            T_gt = np.linalg.inv(gt_poses[first]) @ gt_poses[last]
            T_est = np.linalg.inv(est_poses[first]) @ est_poses[last]
            T_err = np.linalg.inv(T_est) @ T_gt

            t_len = distances[last] - distances[first]
            if t_len <= 0:
                continue

            r_err = rotation_error(T_err) / t_len
            t_err = translation_error(T_err) / t_len
            errors.append((r_err, t_err))

    return errors


# -------------------------
# Visualization
# -------------------------
def plot_trajectory_and_errors(
    gt_poses, est_poses, errors, frame_trans_errors, frame_rot_errors, output_path
):
    """Create comprehensive visualization of odometry results."""

    # Extract positions
    gt_positions = np.array([pose[:3, 3] for pose in gt_poses])
    est_positions = np.array([pose[:3, 3] for pose in est_poses])

    # Calculate path lengths
    gt_path_length = trajectory_distances(gt_poses)[-1]
    est_path_length = trajectory_distances(est_poses)[-1]

    # Calculate error statistics
    r_err = np.array([e[0] for e in errors])
    t_err = np.array([e[1] for e in errors])

    trans_mean = np.mean(frame_trans_errors)
    trans_median = np.median(frame_trans_errors)
    trans_std = np.std(frame_trans_errors)
    trans_max = np.max(frame_trans_errors)
    trans_min = np.min(frame_trans_errors)

    rot_mean = np.mean(frame_rot_errors)
    rot_median = np.median(frame_rot_errors)
    rot_std = np.std(frame_rot_errors)
    rot_max = np.max(frame_rot_errors)
    rot_min = np.min(frame_rot_errors)

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # 1. Trajectory (Bird's Eye View)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(
        gt_positions[:, 0], gt_positions[:, 2], "b-", linewidth=2, label="Ground Truth"
    )
    ax1.plot(
        est_positions[:, 0], est_positions[:, 2], "r--", linewidth=2, label="Estimated"
    )
    ax1.plot(
        gt_positions[0, 0],
        gt_positions[0, 2],
        "go",
        markersize=10,
        label="Start",
        zorder=5,
    )
    ax1.plot(
        gt_positions[-1, 0],
        gt_positions[-1, 2],
        "rX",
        markersize=12,
        label="End",
        zorder=5,
    )
    ax1.set_xlabel("X (meters)", fontsize=11)
    ax1.set_ylabel("Z (meters)", fontsize=11)
    ax1.set_title("Trajectory (Bird's Eye View)", fontsize=13, fontweight="bold")
    ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.axis("equal")

    # 2. Translation Error per Frame
    ax2 = fig.add_subplot(gs[0, 1])
    frames = np.arange(len(frame_trans_errors))
    ax2.fill_between(frames, frame_trans_errors, alpha=0.6, color="green")
    ax2.axhline(
        y=trans_mean,
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {trans_mean:.3f}m",
    )
    ax2.set_xlabel("Frame", fontsize=11)
    ax2.set_ylabel("Translation Error (meters)", fontsize=11)
    ax2.set_title("Translation Error per Frame", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, len(frame_trans_errors))

    # 3. Rotation Error per Frame
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.fill_between(frames, frame_rot_errors, alpha=0.6, color="magenta")
    ax3.axhline(
        y=rot_mean,
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {rot_mean:.3f}°",
    )
    ax3.set_xlabel("Frame", fontsize=11)
    ax3.set_ylabel("Rotation Error (degrees)", fontsize=11)
    ax3.set_title("Rotation Error per Frame", fontsize=13, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, len(frame_rot_errors))

    # 4. Statistics Panel
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")

    # Create text box with statistics
    stats_text = f"""
VISUAL ODOMETRY PERFORMANCE

Translation Error (meters)
  Mean:       {trans_mean:.4f} m
  Median:     {trans_median:.4f} m
  Std Dev:    {trans_std:.4f} m
  Max:        {trans_max:.4f} m
  Min:        {trans_min:.4f} m

Rotation Error (degrees)
  Mean:       {rot_mean:.4f}°
  Median:     {rot_median:.4f}°
  Std Dev:    {rot_std:.4f}°
  Max:        {rot_max:.4f}°
  Min:        {rot_min:.4f}°

Path Statistics
  Total Frames:      {len(gt_poses)}
  Est Path Length:   {est_path_length:.2f} m
  GT Path Length:    {gt_path_length:.2f} m

KITTI Evaluation Metrics
  Translation error: {100 * np.mean(t_err):.3f} %
  Rotation error:    {np.degrees(np.mean(r_err)):.4f} deg/m
"""

    # Add bordered boxes

    ax4.text(
        0.5,
        0.5,
        stats_text,
        transform=ax4.transAxes,
        fontsize=10,
        verticalalignment="center",
        horizontalalignment="center",
        family="monospace",
    )

    plt.suptitle(
        "Stereo Visual Odometry Evaluation", fontsize=16, fontweight="bold", y=0.98
    )

    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Visualization saved to: {output_path}")
    plt.close()


# -------------------------
# Console output
# -------------------------
def print_summary(gt_poses, est_poses, errors, frame_trans_errors, frame_rot_errors):
    """Print summary statistics to console."""

    r_err = np.array([e[0] for e in errors])
    t_err = np.array([e[1] for e in errors])

    gt_path_length = trajectory_distances(gt_poses)[-1]
    est_path_length = trajectory_distances(est_poses)[-1]

    print("\n" + "=" * 60)
    print("           VISUAL ODOMETRY EVALUATION RESULTS")
    print("=" * 60)

    print("\n--- KITTI Evaluation Metrics ---")
    print(f"Translation error: {100 * np.mean(t_err):.3f} %")
    print(f"Rotation error:    {np.degrees(np.mean(r_err)):.4f} deg/m")

    print("\n--- Frame-by-Frame Statistics ---")
    print(f"Translation Error (meters):")
    print(f"  Mean:   {np.mean(frame_trans_errors):.4f} m")
    print(f"  Median: {np.median(frame_trans_errors):.4f} m")
    print(f"  Std:    {np.std(frame_trans_errors):.4f} m")
    print(f"  Max:    {np.max(frame_trans_errors):.4f} m")
    print(f"  Min:    {np.min(frame_trans_errors):.4f} m")

    print(f"\nRotation Error (degrees):")
    print(f"  Mean:   {np.mean(frame_rot_errors):.4f}°")
    print(f"  Median: {np.median(frame_rot_errors):.4f}°")
    print(f"  Std:    {np.std(frame_rot_errors):.4f}°")
    print(f"  Max:    {np.max(frame_rot_errors):.4f}°")
    print(f"  Min:    {np.min(frame_rot_errors):.4f}°")

    print(f"\n--- Path Statistics ---")
    print(f"Total Frames:      {len(gt_poses)}")
    print(f"Est Path Length:   {est_path_length:.2f} m")
    print(f"GT Path Length:    {gt_path_length:.2f} m")
    print(
        f"Path Length Error: {abs(est_path_length - gt_path_length):.2f} m "
        f"({100*abs(est_path_length - gt_path_length)/gt_path_length:.2f}%)"
    )

    print("=" * 60 + "\n")


# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(
            "Usage: python eval_odometry_visual.py estimated.txt groundtruth.txt [output.png]"
        )
        sys.exit(1)

    est_file = Path(sys.argv[1])
    gt_file = Path(sys.argv[2])
    output_file = (
        Path(sys.argv[3]) if len(sys.argv) > 3 else Path("odometry_evaluation.png")
    )

    # Load poses
    print("Loading poses...")
    est_poses = load_poses(est_file)
    gt_poses = load_poses(gt_file)

    print(f"Loaded {len(est_poses)} estimated poses")
    print(f"Loaded {len(gt_poses)} ground truth poses")

    # Compute errors
    print("\nComputing errors...")
    errors = evaluate_sequence(gt_poses, est_poses)
    frame_trans_errors, frame_rot_errors = compute_frame_errors(gt_poses, est_poses)

    # Print summary
    print_summary(gt_poses, est_poses, errors, frame_trans_errors, frame_rot_errors)

    # Create visualization
    print("\nGenerating visualization...")
    plot_trajectory_and_errors(
        gt_poses, est_poses, errors, frame_trans_errors, frame_rot_errors, output_file
    )

    print("Done!")
