import sys
from pathlib import Path

import numpy as np

# -------------------------
# KITTI-like parameters
# -------------------------
LENGTHS = [1, 2, 3, 4, 5]  # número de frames ou distância aproximada
STEP_SIZE = 1  # pular 1 frame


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
# Stats
# -------------------------
def summarize_errors(errors):
    r_err = np.array([e[0] for e in errors])
    t_err = np.array([e[1] for e in errors])

    print("==== Odometry Evaluation ====")
    print(f"Translation error: {100 * np.mean(t_err):.3f} %")
    print(f"Rotation error:    {np.degrees(np.mean(r_err)):.4f} deg/m")
    print("=============================")


# -------------------------
# Main
# -------------------------
if __name__ == "__main__":

    if len(sys.argv) != 3:
        print("Usage: python eval_odometry.py estimated.txt groundtruth.txt")
        sys.exit(1)

    est_file = Path(sys.argv[1])
    gt_file = Path(sys.argv[2])

    est_poses = load_poses(est_file)
    gt_poses = load_poses(gt_file)

    errors = evaluate_sequence(gt_poses, est_poses)
    summarize_errors(errors)
