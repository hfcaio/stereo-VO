import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image(image_path, format=cv2.IMREAD_GRAYSCALE) -> np.ndarray:
    """Load an image from a file path."""
    image = cv2.imread(image_path, format)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    return image


def get_projection_matrix(calib_file_path, camera_id: int) -> np.ndarray:
    """Read camera calibration data from a file."""
    with open(calib_file_path, "r") as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith(f"P{camera_id}:"):
            values = line.split()[1:]
            P = np.array(values, dtype=np.float32).reshape(3, 4)
            return P
    raise ValueError(f"Calibration data for camera {camera_id} not found.")


def compute_disparity_map(
    left_image: np.ndarray, right_image: np.ndarray
) -> np.ndarray:
    """Compute the disparity map from stereo images."""
    # Create StereoSGBM matcher object
    min_disparity = 0
    num_disparities = 16 * 5  # Must be divisible by 16
    block_size = 5
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size**2,
        P2=32 * 3 * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    disparity_map = stereo.compute(left_image, right_image).astype(np.float32) / 16.0
    return disparity_map


def ensure_proper_rotation(R):
    """
    Garante que matriz é rotação válida (det=1, ortogonal).
    """
    # Re-ortogonaliza usando SVD
    U, S, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt

    # Garante det = 1
    if np.linalg.det(R_ortho) < 0:
        Vt[2, :] *= -1
        R_ortho = U @ Vt

    return R_ortho


def get_keypoints_and_descriptors(
    image: np.ndarray, type: str = "ORB", max_features: int = 1500
):
    """Detect keypoints and compute descriptors using ORB."""
    if type == "ORB":
        orb = cv2.ORB_create(nfeatures=max_features)
        keypoints, descriptors = orb.detectAndCompute(image, None)
    elif type == "SIFT":
        sift = cv2.SIFT_create(nfeatures=max_features)
        keypoints, descriptors = sift.detectAndCompute(image, None)
    elif type == "SURF":
        surf = cv2.xfeatures2d.SURF_create(hessianThreshold=400)
        keypoints, descriptors = surf.detectAndCompute(image, None)
    else:
        raise ValueError(f"Unsupported feature type: {type}")
    return keypoints, descriptors


def compute_pose_with_ransac_icp(src_points, dst_points):
    """
    Usa RANSAC + ICP embutido do OpenCV.
    """
    src = src_points.astype(np.float32).reshape(-1, 1, 3)
    dst = dst_points.astype(np.float32).reshape(-1, 1, 3)

    retval, transform, inliers = cv2.estimateAffine3D(
        src, dst, ransacThreshold=0.5, confidence=0.99
    )

    if not retval:
        # Fallback para Procrustes
        print("RANSAC ICP falhou, usando Procrustes como fallback.")
        return compute_pose(src_points, dst_points)

    R = transform[:3, :3]
    t = transform[:3, 3]
    R_valid = ensure_proper_rotation(R)

    T = np.eye(4)
    T[:3, :3] = R_valid
    T[:3, 3] = t

    return T


def compute_pose_weighted_fusion(curr_3D, prev_3D, prev_2D, K):
    """
    Combina Procrustes e PnP com pesos adaptativos.
    """

    # Método 1: Procrustes (3D-3D)
    T_procrustes = compute_pose_with_ransac_icp(curr_3D, prev_3D)

    # Método 2: PnP (3D-2D)
    T_pnp, inliers_pnp = compute_pose_pnp(curr_3D, prev_2D, K)

    if T_pnp is None:
        return T_procrustes

    # Calcula confiança de cada método
    # Procrustes: baseado em distribuição dos pontos
    spread_3d = np.std(curr_3D, axis=0).mean()
    confidence_procrustes = min(1.0, spread_3d / 10.0)  # Normaliza

    # PnP: baseado em inliers
    inlier_ratio = (
        np.sum(inliers_pnp) / len(curr_3D) if inliers_pnp is not None else 0.5
    )
    confidence_pnp = inlier_ratio

    # Pesos normalizados
    total_conf = confidence_procrustes + confidence_pnp
    w_procrustes = confidence_procrustes / total_conf
    w_pnp = confidence_pnp / total_conf

    # Fusão: média ponderada de translação
    t_fused = w_procrustes * T_procrustes[:3, 3] + w_pnp * T_pnp[:3, 3]

    # Fusão: SLERP de rotação
    from scipy.spatial.transform import Rotation, Slerp

    R_procrustes = Rotation.from_matrix(ensure_proper_rotation(T_procrustes[:3, :3]))
    R_pnp = Rotation.from_matrix(ensure_proper_rotation(T_pnp[:3, :3]))

    slerp = Slerp([0, 1], Rotation.concatenate([R_procrustes, R_pnp]))
    R_fused = slerp(w_pnp)  # Interpola

    T_fused = np.eye(4)
    T_fused[:3, :3] = ensure_proper_rotation(R_fused.as_matrix())
    T_fused[:3, 3] = t_fused

    return T_fused


class FeatureMatcher:

    def __init__(self, type: str = "FLANN", descriptor_type: str = "ORB"):
        self._type = type
        self._descriptor_type = descriptor_type

        if self._descriptor_type == "ORB":
            index_params = dict(
                algorithm=6, table_number=6, key_size=12, multi_probe_level=1
            )
            search_params = dict(checks=32)
            distance_type = cv2.NORM_HAMMING

        elif self._descriptor_type == "SIFT":
            index_params = dict(algorithm=1, trees=4)
            search_params = dict(checks=32)
            distance_type = cv2.NORM_L2
        else:
            raise ValueError(f"Unsupported descriptor type: {self._descriptor_type}")

        if self._type == "FLANN":
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        elif self._type == "BF":
            self.matcher = cv2.BFMatcher(distance_type, crossCheck=False)

    def match(self, kp1, des1, kp2, des2, ratio=0.75):
        matches = self.matcher.knnMatch(des1, des2, k=2)

        good_matches = []
        for match in matches:
            if len(match) < 2:
                continue
            m, n = match
            if m.distance < ratio * n.distance:
                good_matches.append(m)

        points1 = [kp1[m.queryIdx] for m in good_matches]
        points2 = [kp2[m.trainIdx] for m in good_matches]

        return points1, points2, good_matches


def BF_matcher(kp1, des1, kp2, des2, ratio=0.75, distance_type=cv2.NORM_HAMMING):
    """Match keypoints between two images using Brute-Force matcher."""

    if des1 is None or des2 is None:
        raise ValueError("Descriptors must not be None for matching.")

    bf = cv2.BFMatcher(distance_type, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    points1 = [kp1[m.queryIdx] for m in good_matches]
    points2 = [kp2[m.trainIdx] for m in good_matches]

    return points1, points2, good_matches


def flann_macther(kp1, des1, kp2, des2, ratio=0.75, algorithm=6):
    """Match keypoints between two images using FLANN-based matcher."""

    if algorithm == 1:  # KDTree for SIFT
        index_params = dict(algorithm=algorithm, trees=5)
    else:  # LSH for ORB
        index_params = dict(
            algorithm=algorithm, table_number=6, key_size=12, multi_probe_level=1
        )
    search_params = dict(checks=32)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    good_matches = []
    for match in matches:
        if len(match) < 2:
            continue
        m, n = match
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    points1 = [kp1[m.queryIdx] for m in good_matches]
    points2 = [kp2[m.trainIdx] for m in good_matches]

    return points1, points2, good_matches


def get_3D_points(
    points_left: cv2.KeyPoint, points_right: cv2.KeyPoint, P_left, P_right
) -> np.ndarray:
    """Triangulate 3D points from matched keypoints."""
    pts_left = np.array([p.pt for p in points_left]).T
    pts_right = np.array([p.pt for p in points_right]).T

    points_4D_hom = cv2.triangulatePoints(P_left, P_right, pts_left, pts_right)
    points_3D = cv2.convertPointsFromHomogeneous(points_4D_hom.T).reshape(-1, 3)

    mask = (points_3D[:, 2] > 0) & (points_3D[:, 2] < 100)

    return points_3D, mask


def compute_pose(src_points: np.ndarray, dst_points: np.ndarray):
    """Estimate the rigid transformation between two sets of 3D points."""
    assert (
        src_points.shape == dst_points.shape
    ), "Source and destination points must have the same shape."

    # Use Singular Value Decomposition (SVD) to find the best-fit transform
    centroid_src = np.mean(src_points, axis=0)
    centroid_dst = np.mean(dst_points, axis=0)

    src_centered = src_points - centroid_src
    dst_centered = dst_points - centroid_dst

    H = src_centered.T @ dst_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure a proper rotation (det(R) = 1)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = centroid_dst - R @ centroid_src

    # Construct the transformation matrix
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = R
    transformation_matrix[:3, 3] = t

    return transformation_matrix


def compute_pose_pnp(
    src_3D_points: np.ndarray,
    dst_2D_points: np.ndarray,
    camera_matrix: np.ndarray,
    R: np.ndarray = None,
    t: np.ndarray = None,
    dist_coeffs: np.ndarray = None,
):
    """Estimate the pose using PnP algorithm with ransac."""
    assert (
        src_3D_points.shape[0] == dst_2D_points.shape[0]
    ), "Source 3D points and destination 2D points must have the same number of points."

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        src_3D_points,
        dst_2D_points,
        camera_matrix,
        dist_coeffs,
        iterationsCount=75,
        flags=cv2.SOLVEPNP_ITERATIVE,
        rvec=R,
        tvec=t,
        useExtrinsicGuess=R is not None and t is not None,
    )

    if not success:
        return None

    R, _ = cv2.Rodrigues(rvec)

    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = R
    transformation_matrix[:3, 3] = tvec.flatten()

    return transformation_matrix, inliers


def visualize_matches(
    img1,
    kp1,
    img2,
    kp2,
    matches,
    max_matches=50,
    img_save_name="matched_keypoints",
    window_name="Matched Keypoints",
):
    matched_image = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        matches[:max_matches],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    # Converter BGR -> RGB
    if len(matched_image.shape) == 3:
        matched_image = cv2.cvtColor(matched_image, cv2.COLOR_BGR2RGB)

    # Display the matched image using matplotlib
    """
    h, w = matched_image.shape[:2]
    dpi = 2000
    plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    plt.imshow(matched_image)
    plt.title(window_name)
    plt.axis("off")
    plt.show()
    """

    # save the matched image
    cv2.imwrite(img_save_name + ".png", matched_image)
