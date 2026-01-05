import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import rq


def load_image(image_path):
    """Load an image from a file path."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    return image


def detect_and_compute_features(image, max_features=2000):
    """Detect SIFT features in the image."""
    sift = cv2.SIFT_create(nfeatures=max_features)
    keypoints, descriptors = sift.detectAndCompute(image, None)
    return keypoints, descriptors


def get_depth_from_stereo(left_img, right_img, focal_length, baseline):
    """Compute depth map from stereo pair with improved parameters."""
    # Parâmetros melhorados
    stereo = cv2.StereoBM_create(numDisparities=128, blockSize=11)

    # Pré-processamento
    left_blur = cv2.GaussianBlur(left_img, (5, 5), 0)
    right_blur = cv2.GaussianBlur(right_img, (5, 5), 0)

    # Equalização de histograma
    left_eq = cv2.equalizeHist(left_blur)
    right_eq = cv2.equalizeHist(right_blur)

    # Calcula disparidade
    disparity = stereo.compute(left_eq, right_eq).astype(np.float32) / 16.0

    # Filtro de mediana para remover ruído
    disparity = cv2.medianBlur(disparity, 5)

    # Calcula profundidade
    mask = (disparity > 0) & (disparity < 128)
    depth_img = np.zeros_like(disparity)
    depth_img[mask] = focal_length * baseline / disparity[mask]

    return depth_img


def generate_point_cloud(depth_img, K, list_2d_points):
    """Convert depth image to 3D point cloud for specific points."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    h, w = depth_img.shape
    n_points = len(list_2d_points)

    points_3d = []
    valid_mask = np.zeros(n_points, dtype=bool)

    for idx, pt in enumerate(list_2d_points):
        x, y = int(pt[0]), int(pt[1])

        if x < 0 or x >= w or y < 0 or y >= h:
            continue

        z = depth_img[y, x]

        # Limites mais restritivos e realistas
        if 1.0 < z < 50.0:
            X = (x - cx) * z / fx
            Y = (y - cy) * z / fy
            Z = z

            # Remove outliers extremos
            if abs(X) < 100 and abs(Y) < 100:
                points_3d.append([X, Y, Z])
                valid_mask[idx] = True

    points_3d = (
        np.array(points_3d, dtype=np.float32)
        if points_3d
        else np.empty((0, 3), dtype=np.float32)
    )

    return points_3d, valid_mask


def read_calibration_file(calibration_file_path, camera_id=0):
    """Extract camera intrinsic matrix from calibration file."""
    with open(calibration_file_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        if line.startswith(f"P{camera_id}:"):
            values = line.split()[1:]
            P = np.array(values, dtype=np.float32).reshape(3, 4)
            K = P[:, :3]
            t = P[:, 3]
            return K, t
    raise ValueError(f"Camera ID {camera_id} not found in calibration file.")


def get_ground_truth_poses(ground_truth_file_path):
    """Extract ground truth poses from file."""
    poses = []
    with open(ground_truth_file_path, "r") as f:
        for line in f:
            values = line.split()
            pose = np.array(values, dtype=np.float32).reshape(3, 4)
            poses.append(pose)
    return poses


def normalize_scale(estimated_poses, gt_poses):
    """Normalize scale of estimated trajectory to match ground truth."""
    est_dists = []
    gt_dists = []

    n = min(
        len(estimated_poses) - 1, len(gt_poses) - 1, 100
    )  # Usa primeiros 100 frames

    for i in range(n):
        # Distância estimada
        est_dists.append(
            np.linalg.norm(estimated_poses[i + 1][:3, 3] - estimated_poses[i][:3, 3])
        )

        # Distância ground truth
        gt_pose_curr = np.eye(4)
        gt_pose_next = np.eye(4)
        gt_pose_curr[:3, :4] = gt_poses[i]
        gt_pose_next[:3, :4] = gt_poses[i + 1]
        gt_dists.append(np.linalg.norm(gt_pose_next[:3, 3] - gt_pose_curr[:3, 3]))

    # Calcula fator de escala
    est_total = sum(est_dists)
    gt_total = sum(gt_dists)

    if est_total > 0:
        scale = gt_total / est_total
    else:
        scale = 1.0

    # Aplica escala em todas as poses
    scaled_poses = []
    for pose in estimated_poses:
        scaled_pose = pose.copy()
        scaled_pose[:3, 3] *= scale
        scaled_poses.append(scaled_pose)

    return scaled_poses, scale


def evaluate_poses(estimated_poses, ground_truth_poses, output_path, periodic=False):
    """Evaluate estimated poses against ground truth."""
    import matplotlib.pyplot as plt

    n_poses = min(len(estimated_poses), len(ground_truth_poses))

    # Converte ground truth para 4x4
    gt_poses_4x4 = []
    for i in range(n_poses):
        pose = np.eye(4)
        pose[:3, :4] = ground_truth_poses[i]
        gt_poses_4x4.append(pose)

    # Extrai posições
    est_positions = np.array([estimated_poses[i][:3, 3] for i in range(n_poses)])
    gt_positions = np.array([gt_poses_4x4[i][:3, 3] for i in range(n_poses)])

    # Calcula erros
    trans_errors = []
    rot_errors = []

    for i in range(n_poses):
        est_pose = estimated_poses[i]
        gt_pose = gt_poses_4x4[i]

        # Erro de translação
        trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        trans_errors.append(trans_error)

        # Erro de rotação
        R_est = est_pose[:3, :3]
        R_gt = gt_pose[:3, :3]
        R_diff = R_est @ R_gt.T
        trace = np.clip((np.trace(R_diff) - 1) / 2, -1.0, 1.0)
        rot_error = np.arccos(trace) * 180 / np.pi
        rot_errors.append(rot_error)

    trans_errors = np.array(trans_errors)
    rot_errors = np.array(rot_errors)

    # Plota
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Trajetória
    ax = axes[0, 0]
    ax.plot(
        gt_positions[:, 0], gt_positions[:, 2], "b-", linewidth=2, label="Ground Truth"
    )
    ax.plot(
        est_positions[:, 0], est_positions[:, 2], "r--", linewidth=2, label="Estimated"
    )
    ax.scatter(
        gt_positions[0, 0],
        gt_positions[0, 2],
        c="green",
        s=150,
        marker="o",
        label="Start",
        zorder=5,
    )
    ax.scatter(
        gt_positions[-1, 0],
        gt_positions[-1, 2],
        c="red",
        s=150,
        marker="X",
        label="End",
        zorder=5,
    )
    ax.set_xlabel("X (meters)", fontsize=14)
    ax.set_ylabel("Z (meters)", fontsize=14)
    ax.set_title("Trajectory (Bird's Eye View)", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.axis("equal")

    # Erro de translação
    ax = axes[0, 1]
    frames = range(n_poses)
    ax.plot(frames, trans_errors, "g-", linewidth=2)
    ax.axhline(
        y=np.mean(trans_errors),
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(trans_errors):.3f}m",
    )
    ax.fill_between(frames, 0, trans_errors, alpha=0.3, color="green")
    ax.set_xlabel("Frame", fontsize=14)
    ax.set_ylabel("Translation Error (meters)", fontsize=14)
    ax.set_title("Translation Error per Frame", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    # Erro de rotação
    ax = axes[1, 0]
    ax.plot(frames, rot_errors, "m-", linewidth=2)
    ax.axhline(
        y=np.mean(rot_errors),
        color="r",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(rot_errors):.3f}°",
    )
    ax.fill_between(frames, 0, rot_errors, alpha=0.3, color="magenta")
    ax.set_xlabel("Frame", fontsize=14)
    ax.set_ylabel("Rotation Error (degrees)", fontsize=14)
    ax.set_title("Rotation Error per Frame", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    # Estatísticas
    ax = axes[1, 1]
    ax.axis("off")

    stats_text = f"""
╔══════════════════════════════════════════╗
║     VISUAL ODOMETRY PERFORMANCE          ║
╚══════════════════════════════════════════╝

┌─ Translation Error (meters) ─────────────┐
│  Mean:      {np.mean(trans_errors):8.4f} m        │
│  Median:    {np.median(trans_errors):8.4f} m        │
│  Std Dev:   {np.std(trans_errors):8.4f} m        │
│  Max:       {np.max(trans_errors):8.4f} m        │
│  Min:       {np.min(trans_errors):8.4f} m        │
└──────────────────────────────────────────┘

┌─ Rotation Error (degrees) ───────────────┐
│  Mean:      {np.mean(rot_errors):8.4f}°         │
│  Median:    {np.median(rot_errors):8.4f}°         │
│  Std Dev:   {np.std(rot_errors):8.4f}°         │
│  Max:       {np.max(rot_errors):8.4f}°         │
│  Min:       {np.min(rot_errors):8.4f}°         │
└──────────────────────────────────────────┘

┌─ Path Statistics ────────────────────────┐
│  Total Frames:     {n_poses:4d}               │
│  Est Path Length:  {np.sum(np.linalg.norm(np.diff(est_positions, axis=0), axis=1)):8.2f} m   │
│  GT Path Length:   {np.sum(np.linalg.norm(np.diff(gt_positions, axis=0), axis=1)):8.2f} m   │
└──────────────────────────────────────────┘
    """

    ax.text(
        0.05,
        0.5,
        stats_text,
        fontsize=11,
        family="monospace",
        verticalalignment="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    if not periodic:
        print("\n" + "=" * 60)
        print("EVALUATION COMPLETE")
        print("=" * 60)
        print(f"Average Translation Error: {np.mean(trans_errors):.4f} m")
        print(f"Average Rotation Error:    {np.mean(rot_errors):.4f}°")
        print(f"Plot saved to: {output_path}")
        print("=" * 60)
        plt.show()
    else:
        plt.close()

    return {
        "mean_trans_error": float(np.mean(trans_errors)),
        "mean_rot_error": float(np.mean(rot_errors)),
        "median_trans_error": float(np.median(trans_errors)),
        "median_rot_error": float(np.median(rot_errors)),
    }


def main():
    if len(sys.argv) != 6:
        print(
            "Usage: python sfm.py <left_dir> <right_dir> <calib_file> <gt_file> <output_dir>"
        )
        sys.exit(1)

    left_dir_path = sys.argv[1]
    right_dir_path = sys.argv[2]
    camera_calibration_path = sys.argv[3]
    ground_truth_pose_path = sys.argv[4]
    output_dir_path = sys.argv[5]

    # Cria diretório de output
    output_dir = Path(output_dir_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Lê calibração
    K_left, t_left = read_calibration_file(camera_calibration_path, camera_id=0)
    K_right, t_right = read_calibration_file(camera_calibration_path, camera_id=1)

    baseline = np.linalg.norm(np.linalg.inv(K_right) @ (t_right - t_left))

    print(f"Baseline: {baseline:.4f}m")
    print(f"Focal length: {K_left[0,0]:.2f}px")

    # Inicialização
    prev_pts = np.array([])
    prev_image = None
    prev_depth_image = None
    poses = [np.eye(4)]

    files = sorted(Path(left_dir_path).glob("*.png"))

    frames_since_redetection = 0
    MIN_FEATURES = 100
    REDETECT_INTERVAL = 10

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    # Loop principal
    for i, file in enumerate(files):
        print(f"\rProcessing {i+1}/{len(files)}: {file.name}", end="", flush=True)

        left_image = load_image(f"{left_dir_path}/{file.name}")
        right_image = load_image(f"{right_dir_path}/{file.name}")

        depth_image = get_depth_from_stereo(
            left_image, right_image, K_left[0, 0], baseline
        )

        # Inicialização
        if prev_pts.size == 0:
            kp, _ = detect_and_compute_features(left_image)
            prev_pts = np.float32([p.pt for p in kp[:2000]]).reshape(-1, 1, 2)
            prev_image = left_image
            prev_depth_image = depth_image
            frames_since_redetection = 0
            print(f" - Init: {len(prev_pts)} features")
            continue

        # Optical flow
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_image, left_image, prev_pts, None, **lk_params
        )

        valid_prev_pts = prev_pts[status == 1]
        valid_curr_pts = curr_pts[status == 1]

        print(f" - Track: {len(valid_prev_pts)}", end="")

        # Gera 3D
        points_3d, mask = generate_point_cloud(prev_depth_image, K_left, valid_prev_pts)
        valid_curr_pts = valid_curr_pts[mask]

        print(f", 3D: {len(points_3d)}", end="")

        # Valida pontos
        if len(points_3d) < 10:
            print(" - Few pts, redetect")
            kp, _ = detect_and_compute_features(left_image)
            prev_pts = np.float32([p.pt for p in kp[:2000]]).reshape(-1, 1, 2)
            prev_image = left_image
            prev_depth_image = depth_image
            frames_since_redetection = 0
            poses.append(poses[-1])
            continue

        # PnP RANSAC
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            points_3d.reshape(-1, 1, 3),
            valid_curr_pts.reshape(-1, 1, 2),
            K_left,
            None,
            reprojectionError=8.0,
            confidence=0.99,
            iterationsCount=1000,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success or inliers is None or len(inliers) < 6:
            print(f" - PnP fail ({len(inliers) if inliers else 0}), redetect")
            kp, _ = detect_and_compute_features(left_image)
            prev_pts = np.float32([p.pt for p in kp[:2000]]).reshape(-1, 1, 2)
            prev_image = left_image
            prev_depth_image = depth_image
            frames_since_redetection = 0
            poses.append(poses[-1])
            continue

        print(f", inliers: {len(inliers)}", end="")

        # Atualiza pose - TESTA ESTAS 3 OPÇÕES
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = tvec.flatten()

        # OPÇÃO 1 (atual)
        new_pose = poses[-1] @ np.linalg.inv(T)

        # OPÇÃO 2 (tente esta se OPÇÃO 1 não funcionar)
        # new_pose = poses[-1] @ T

        # OPÇÃO 3 (tente esta se OPÇÃO 2 não funcionar)
        # T_inv = np.eye(4)
        # T_inv[:3, :3] = R.T
        # T_inv[:3, 3] = -R.T @ tvec.flatten()
        # new_pose = poses[-1] @ T_inv

        poses.append(new_pose)
        frames_since_redetection += 1

        # Re-detecção periódica
        if (
            frames_since_redetection >= REDETECT_INTERVAL
            or len(valid_curr_pts) < MIN_FEATURES
        ):
            print(" - Periodic redetect")
            kp, _ = detect_and_compute_features(left_image)
            prev_pts = np.float32([p.pt for p in kp[:2000]]).reshape(-1, 1, 2)
            frames_since_redetection = 0
        else:
            prev_pts = valid_curr_pts[inliers.flatten()].reshape(-1, 1, 2)
            print()

        prev_image = left_image
        prev_depth_image = depth_image

    print("\n\nProcessing complete!")

    # Normaliza escala
    gt_poses = get_ground_truth_poses(ground_truth_pose_path)
    poses_scaled, scale_factor = normalize_scale(poses, gt_poses)

    print(f"Scale factor applied: {scale_factor:.4f}")

    # Salva poses
    poses_file = output_dir / "estimated_poses.txt"
    with open(poses_file, "w") as f:
        for pose in poses_scaled:
            line = " ".join([f"{x:.6f}" for x in pose[:3, :].flatten()])
            f.write(line + "\n")
    print(f"Poses saved to: {poses_file}")

    # Avalia
    plot_file = output_dir / "trajectory_evaluation.png"
    metrics = evaluate_poses(poses_scaled, gt_poses, plot_file)

    # Salva métricas
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcess interrupted by user. Exiting...")
        sys.exit(0)
