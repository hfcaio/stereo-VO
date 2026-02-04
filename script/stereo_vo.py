import sys
from pathlib import Path
from time import time

import cv2
import numpy as np
from utils import (
    FeatureMatcher,
    compute_pose,
    compute_pose_pnp,
    compute_pose_weighted_fusion,
    compute_pose_with_ransac_icp,
    get_3D_points,
    get_keypoints_and_descriptors,
    get_projection_matrix,
    load_image,
)

SIFT_CONFIG = {
    "type": "SIFT",
    "distance_type": cv2.NORM_L2,
    "algorithm": 1,
    "ratio": 0.65,
}

OBR_CONFIG = {
    "type": "ORB",
    "distance_type": cv2.NORM_HAMMING,
    "algorithm": 6,
    "ratio": 0.75,
}

CONFIGS = {
    "SIFT": SIFT_CONFIG,
    "ORB": OBR_CONFIG,
}


def main_hybrid(left_dir_path, right_dir_path, P_left, P_right, config) -> list:
    trajectory = []

    prev_iteration = {
        "left_kp": None,
        "left_desc": None,
        "right_kp": None,
        "right_desc": None,
    }

    matcher = FeatureMatcher(type="BF", descriptor_type=config["type"])

    for left_image_path, right_image_path in zip(left_dir_path, right_dir_path):

        left_image = load_image(left_image_path)
        right_image = load_image(right_image_path)

        left_kp, left_desc = get_keypoints_and_descriptors(
            left_image, type=config["type"], max_features=1000
        )
        right_kp, right_desc = get_keypoints_and_descriptors(
            right_image, type=config["type"], max_features=1000
        )

        # match keypoints between left and right images
        left_matched_points, right_matched_points, stereo_matches = matcher.match(
            left_kp,
            left_desc,
            right_kp,
            right_desc,
            ratio=config["ratio"],
        )

        left_matched_desc = np.array(
            [left_desc[m.queryIdx] for m in stereo_matches], dtype=left_desc.dtype
        )
        right_matched_desc = np.array(
            [right_desc[m.trainIdx] for m in stereo_matches], dtype=right_desc.dtype
        )

        if len(trajectory) == 0:
            trajectory.append(np.eye(4))
            prev_iteration["left_kp"] = left_matched_points
            prev_iteration["left_desc"] = left_matched_desc
            prev_iteration["right_kp"] = right_matched_points
            prev_iteration["right_desc"] = right_matched_desc
            continue

        # match keypoints between previous left image and current left image
        prev_left_points, curr_left_points, temporal_matches = matcher.match(
            prev_iteration["left_kp"],
            prev_iteration["left_desc"],
            left_matched_points,
            left_matched_desc,
            ratio=config["ratio"],
        )

        # get corresponding right points for the current left points
        curr_right_points = [right_matched_points[m.trainIdx] for m in temporal_matches]

        prev_right_points = [
            prev_iteration["right_kp"][m.queryIdx] for m in temporal_matches
        ]

        # Triangulate 3D points from matched keypoints
        prev_3D_points, prev_valid = get_3D_points(
            prev_left_points, prev_right_points, P_left, P_right
        )

        curr_3D_points, curr_valid = get_3D_points(
            curr_left_points, curr_right_points, P_left, P_right
        )

        valid_mask = prev_valid & curr_valid

        curr_3D_points = curr_3D_points[valid_mask]
        prev_3D_points = prev_3D_points[valid_mask]

        prev_2D_points = np.array([p.pt for p in prev_left_points], dtype=np.float32)[
            valid_mask
        ]

        transformation_matrix = compute_pose_weighted_fusion(
            curr_3D_points, prev_3D_points, prev_2D_points, P_left[:3, :3]
        )

        new_pose = trajectory[-1] @ transformation_matrix
        trajectory.append(new_pose)

        prev_iteration["left_kp"] = left_matched_points
        prev_iteration["left_desc"] = left_matched_desc
        prev_iteration["right_kp"] = right_matched_points
        prev_iteration["right_desc"] = right_matched_desc

    return trajectory


def main_procrustes(left_dir_path, right_dir_path, P_left, P_right, config) -> list:
    trajectory = []

    prev_iteration = {
        "left_kp": None,
        "left_desc": None,
        "right_kp": None,
        "right_desc": None,
    }

    matcher = FeatureMatcher(type="BF", descriptor_type=config["type"])

    for left_image_path, right_image_path in zip(left_dir_path, right_dir_path):
        left_image = load_image(left_image_path)
        right_image = load_image(right_image_path)

        left_kp, left_desc = get_keypoints_and_descriptors(
            left_image, type=config["type"], max_features=1000
        )
        right_kp, right_desc = get_keypoints_and_descriptors(
            right_image, type=config["type"], max_features=1000
        )

        # match keypoints between left and right images
        left_matched_points, right_matched_points, stereo_matches = matcher.match(
            left_kp,
            left_desc,
            right_kp,
            right_desc,
            ratio=config["ratio"],
        )

        left_matched_desc = np.array(
            [left_desc[m.queryIdx] for m in stereo_matches], dtype=left_desc.dtype
        )
        right_matched_desc = np.array(
            [right_desc[m.trainIdx] for m in stereo_matches], dtype=right_desc.dtype
        )

        if len(trajectory) == 0:
            trajectory.append(np.eye(4))
            prev_iteration["left_kp"] = left_matched_points
            prev_iteration["left_desc"] = left_matched_desc
            prev_iteration["right_kp"] = right_matched_points
            prev_iteration["right_desc"] = right_matched_desc
            continue

        # match keypoints between previous left image and current left image
        prev_left_points, curr_left_points, temporal_matches = matcher.match(
            prev_iteration["left_kp"],
            prev_iteration["left_desc"],
            left_matched_points,
            left_matched_desc,
            ratio=config["ratio"],
        )

        # get corresponding right points for the current left points
        curr_right_points = [right_matched_points[m.trainIdx] for m in temporal_matches]

        prev_right_points = [
            prev_iteration["right_kp"][m.queryIdx] for m in temporal_matches
        ]

        # Triangulate 3D points from matched keypoints
        prev_3D_points, prev_valid = get_3D_points(
            prev_left_points, prev_right_points, P_left, P_right
        )

        curr_3D_points, curr_valid = get_3D_points(
            curr_left_points, curr_right_points, P_left, P_right
        )

        valid_mask = prev_valid & curr_valid

        curr_3D_points = curr_3D_points[valid_mask]
        prev_3D_points = prev_3D_points[valid_mask]

        # Estimation using procrustes analysis
        transformation_matrix = compute_pose(curr_3D_points, prev_3D_points)

        new_pose = trajectory[-1] @ transformation_matrix
        trajectory.append(new_pose)

        prev_iteration["left_kp"] = left_matched_points
        prev_iteration["left_desc"] = left_matched_desc
        prev_iteration["right_kp"] = right_matched_points
        prev_iteration["right_desc"] = right_matched_desc

    return trajectory


def main_pnp(left_dir_path, right_dir_path, P_left, P_right, config) -> list:
    trajectory = []

    prev_iteration = {
        "left_kp": None,
        "left_desc": None,
        "right_kp": None,
        "right_desc": None,
    }

    matcher = FeatureMatcher(type="BF", descriptor_type=config["type"])

    for left_image_path, right_image_path in zip(left_dir_path, right_dir_path):
        left_image = load_image(left_image_path)
        right_image = load_image(right_image_path)

        left_kp, left_desc = get_keypoints_and_descriptors(
            left_image, type=config["type"], max_features=1000
        )
        right_kp, right_desc = get_keypoints_and_descriptors(
            right_image, type=config["type"], max_features=1000
        )

        # match keypoints between left and right images
        left_matched_points, right_matched_points, stereo_matches = matcher.match(
            left_kp,
            left_desc,
            right_kp,
            right_desc,
            ratio=config["ratio"],
        )

        left_matched_desc = np.array(
            [left_desc[m.queryIdx] for m in stereo_matches], dtype=left_desc.dtype
        )
        right_matched_desc = np.array(
            [right_desc[m.trainIdx] for m in stereo_matches], dtype=right_desc.dtype
        )

        if len(trajectory) == 0:
            trajectory.append(np.eye(4))
            prev_iteration["left_kp"] = left_matched_points
            prev_iteration["left_desc"] = left_matched_desc
            prev_iteration["right_kp"] = right_matched_points
            prev_iteration["right_desc"] = right_matched_desc
            continue

        # match keypoints between previous left image and current left image
        prev_left_points, curr_left_points, temporal_matches = matcher.match(
            prev_iteration["left_kp"],
            prev_iteration["left_desc"],
            left_matched_points,
            left_matched_desc,
            ratio=config["ratio"],
        )

        # get corresponding right points for the current left points
        curr_right_points = [right_matched_points[m.trainIdx] for m in temporal_matches]

        # Triangulate 3D points from matched keypoints
        curr_3D_points, curr_valid = get_3D_points(
            curr_left_points, curr_right_points, P_left, P_right
        )

        valid_mask = curr_valid

        curr_3D_points = curr_3D_points[valid_mask]

        # Estimation using PnP
        prev_2D_points = np.array([p.pt for p in prev_left_points], dtype=np.float32)[
            valid_mask
        ]
        transformation_matrix = compute_pose_pnp(
            curr_3D_points,
            prev_2D_points,
            P_left[:3, :3],
        )

        new_pose = trajectory[-1] @ transformation_matrix
        trajectory.append(new_pose)

        prev_iteration["left_kp"] = left_matched_points
        prev_iteration["left_desc"] = left_matched_desc
        prev_iteration["right_kp"] = right_matched_points
        prev_iteration["right_desc"] = right_matched_desc

    return trajectory


if __name__ == "__main__":

    if len(sys.argv) != 7:
        print(
            "Usage: python stereo_vo.py <left_dir> <right_dir> <calib_file> <output_dir> <descriptor_type> <pose_method>"
        )
        print("descriptor_type: SIFT or ORB")
        print("pose_method: procrustes, pnp, or hybrid")
        sys.exit(1)

    left_dir_path = Path(sys.argv[1])
    right_dir_path = Path(sys.argv[2])
    calib_file_path = Path(sys.argv[3])
    output_dir_path = Path(sys.argv[4])
    descriptor_type = sys.argv[5]
    pose_method = sys.argv[6]

    left_image_paths = sorted(left_dir_path.glob("*.png"))
    right_image_paths = sorted(right_dir_path.glob("*.png"))

    P_left = get_projection_matrix(calib_file_path, camera_id=0)
    P_right = get_projection_matrix(calib_file_path, camera_id=1)

    if pose_method == "procrustes":
        main = main_procrustes
    elif pose_method == "pnp":
        main = main_pnp
    elif pose_method == "hybrid":
        main = main_hybrid

    print(f"================================")
    print(f"Descriptor: {descriptor_type}")
    print(f"Pose estimation method: {pose_method}")
    print(f"================================")
    initial_time = time()
    trajectory = main(
        left_image_paths, right_image_paths, P_left, P_right, CONFIGS[descriptor_type]
    )
    end_time = time()
    print(f"Processing time: {end_time - initial_time:.2f} seconds")
    print(
        f"average time per frame: {(end_time - initial_time)*1000/len(trajectory):.2f} ms"
    )

    output_dir_path.mkdir(parents=True, exist_ok=True)
    trajectory_file_path = output_dir_path / "trajectory.txt"
    with open(trajectory_file_path, "w") as f:
        for pose in trajectory:
            pose_3x4 = pose[:3, :]
            pose_flat = pose_3x4.reshape(-1)
            pose_str = " ".join(f"{v:.6f}" for v in pose_flat)
            f.write(pose_str + "\n")

    print(f"Trajectory saved to: {trajectory_file_path}")
