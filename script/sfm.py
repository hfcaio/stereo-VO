import sys
from pathlib import Path

import cv2
import numpy as np

DEBUG = True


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


def match_features(desc1, desc2, lowe_ratio=0.7):
    """Match features between two sets of descriptors using FLANN."""
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(desc1, desc2, k=2)

    # Apply Lowe's ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < lowe_ratio * n.distance:
            good_matches.append(m)
    return good_matches


def get_fundamental_matrix(kp1, kp2, matches):
    """Compute the fundamental matrix from matched keypoints."""
    if len(matches) < 8:
        raise ValueError("Not enough matches to compute the fundamental matrix.")

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)
    return F, mask


def get_pose_from_fundamental(F, K):
    """Compute the essential matrix and recover pose from the fundamental matrix."""
    E = K.T @ F @ K
    _, R, t, _ = cv2.recoverPose(E, np.zeros((0, 2)), np.zeros((0, 2)), K)
    return R, t


def main():
    image_dir_path = sys.argv[1]

    files = Path(image_dir_path).glob("*.jpg")

    K = np.array([[3838.27, 0, 2808], [0, 3837.22, 1872], [0, 0, 1]])

    dist = np.array(
        [-0.110339, 0.079547, 0.000116211, 0.00029483]  # k1  # k2  # p1  # p2
    )

    prev_img = None
    prev_kp = None
    prev_desc = None

    camera_poses = [np.eye(3, 4)]

    points_3D = []

    for file in files:
        print(f"Processing image: {file}")
        image = load_image(file)
        keypoints, descriptors = detect_and_compute_features(image)
        if prev_img is None:
            prev_img = image
            prev_kp = keypoints
            prev_desc = descriptors
            continue

        matches = match_features(prev_desc, descriptors)
        if DEBUG:
            print(f"Number of good matches: {len(matches)}")

        F, mask = get_fundamental_matrix(prev_kp, keypoints, matches)

        R, t = get_pose_from_fundamental(F, K)
        last_R = camera_poses[-1][:, :3]
        last_t = camera_poses[-1][:, 3:]
        curr_R = R @ last_R
        curr_t = last_t + (last_R.T @ t)
        curr_pose = np.hstack((curr_R, curr_t))
        camera_poses.append(curr_pose)


if __name__ == "__main__":
    main()
