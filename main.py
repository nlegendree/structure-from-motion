import cv2
import numpy as np
import open3d as o3d
import os
from glob import glob
import argparse

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Structure from Motion pipeline")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset folder name (inside ./pa1/)")
    parser.add_argument("--visualize", action="store_true", help="Visualize final pointcloud")
    return parser.parse_args()

def load_intrinsics(k_path):
    """Load camera intrinsics from a file."""
    with open(k_path) as f:
        lines = [line for line in f.read().split('\n') if line.strip()]
        K = np.array([list(map(float, line.split())) for line in lines])
    print("K = ", K)
    return K

def load_image_paths(dataset_path, extensions=(".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")):
    """Load image paths from a dataset directory."""
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob(os.path.join(dataset_path, f"*{ext}")))
    print(f"Found {len(image_paths)} images")
    return sorted(image_paths)

def extract_features(image0, image1, ratio_thresh=0.7):
    """Extract features in two images using SIFT."""
    sift = cv2.SIFT_create()
    keypoints0, descriptor0 = sift.detectAndCompute(cv2.cvtColor(image0, cv2.COLOR_RGB2GRAY), None)
    keypoints1, descriptor1 = sift.detectAndCompute(cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY), None)
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descriptor0, descriptor1, k=2)
    good = [m for m, n in matches if m.distance < ratio_thresh * n.distance]
    pts0 = np.float32([keypoints0[m.queryIdx].pt for m in good])
    pts1 = np.float32([keypoints1[m.trainIdx].pt for m in good])
    return pts0, pts1

def compute_essential_matrix(pts0, pts1, K):
    """Compute the essential matrix from matched points."""
    E, mask = cv2.findEssentialMat(pts0, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=0.4)
    print("E = ", E)
    return E, pts0[mask.ravel() == 1], pts1[mask.ravel() == 1]

def decompose_essential_matrix(E, pts0, pts1, K):
    """Decompose the essential matrix into rotation and translation."""
    def is_in_front_of_cameras(R, t, pts0, pts1, K):
        """Check if points are in front of both cameras."""
        Rt0 = np.hstack((np.eye(3), np.zeros((3, 1))))
        Rt1 = np.hstack((R, t.reshape(3, 1)))
        P0 = K @ Rt0
        P1 = K @ Rt1
        pts0_h = pts0.T
        pts1_h = pts1.T
        points_3d = cv2.triangulatePoints(P0, P1, pts0_h, pts1_h)
        points_3d /= points_3d[3]
        z1 = points_3d[2]
        points_3d_cam2 = R @ points_3d[:3] + t.reshape(3, 1)
        z2 = points_3d_cam2[2]
        mask = (z1 > 0) & (z2 > 0)
        return np.sum(mask), mask

    R1, R2, t = cv2.decomposeEssentialMat(E)
    candidates = [(R1, t), (R1, -t), (R2, t), (R2, -t)]
    best_count = 0
    best_R, best_t, best_mask = None, None, None

    for R_candidate, t_candidate in candidates:
        count, mask = is_in_front_of_cameras(R_candidate, t_candidate, pts0, pts1, K)
        if count > best_count:
            best_count = count
            best_R = R_candidate
            best_t = t_candidate
            best_mask = mask

    print("R = ", best_R)
    print("t = ", best_t)
    return best_R, best_t, pts0[best_mask], pts1[best_mask]

def triangulate_points(P0, P1, pts0, pts1):
    """Triangulate points from two camera matrices and matched points."""
    pts0 = pts0.T
    pts1 = pts1.T
    points3d = cv2.triangulatePoints(P0, P1, pts0, pts1)
    return (points3d[:3] / points3d[3]).T

def run_pnp(points_3d, points_2d, K, distortion=None):
    """Run PnP to estimate camera pose."""
    if distortion is None:
        distortion = np.zeros((5, 1), dtype=np.float32)
    success, rvec, tvec, _ = cv2.solvePnPRansac(points_3d, points_2d, K, distortion)
    if not success:
        raise RuntimeError("PnP failed")
    R, _ = cv2.Rodrigues(rvec)
    return np.hstack((R, tvec))

def match_common_points(pts1, pts2, pts3, tol=1.0):
    """Match common points between two sets of points."""
    idx1, idx2 = [], []
    for i, pt in enumerate(pts1):
        dists = np.linalg.norm(pts2 - pt, axis=1)
        match = np.where(dists < tol)[0]
        if match.size:
            idx1.append(i)
            idx2.append(match[0])
    mask1 = np.delete(pts2, idx2, axis=0)
    mask2 = np.delete(pts3, idx2, axis=0)
    return np.array(idx1), np.array(idx2), mask1, mask2

def open3d_ply(output_dir, points, colors, name, camera_centers):
    """Save point cloud and camera positions to PLY file."""
    points = points.reshape(-1, 3) * 200
    colors = colors.reshape(-1, 3).astype(np.float32) / 255.0
    center = np.mean(points, axis=0)
    dist = np.linalg.norm(points - center, axis=1)
    mask = dist < (np.mean(dist) + 300)
    filtered_points = points[mask]
    filtered_colors = colors[mask]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_points)
    pcd.colors = o3d.utility.Vector3dVector(filtered_colors)

    camera_centers = np.array(camera_centers) * 200
    camera_colors = np.tile(np.array([[1.0, 0.0, 0.0]]), (len(camera_centers), 1))
    cam_pcd = o3d.geometry.PointCloud()
    cam_pcd.points = o3d.utility.Vector3dVector(camera_centers)
    cam_pcd.colors = o3d.utility.Vector3dVector(camera_colors)

    full_pcd = pcd + cam_pcd

    ply_path = os.path.join(output_dir, f"{name}.ply")
    o3d.io.write_point_cloud(ply_path, full_pcd)
    print("Saved step:", ply_path)

def visualize_final_ply(dataset_name, step, output_dir="res"):
    """Visualize the final PLY file."""
    ply_path = os.path.join(output_dir, dataset_name, f"{dataset_name}_step_{step:02d}.ply")
    pcd = o3d.io.read_point_cloud(ply_path)
    print(f"Visualizing ply file : {ply_path}")
    o3d.visualization.draw_geometries([pcd])

def main(dataset_name, visualize=False):
    """Main function to run the SFM pipeline."""

    # Load dataset
    dataset_path = os.path.join("data", dataset_name)
    output_dir = os.path.join("res", dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    K = load_intrinsics(os.path.join(dataset_path, "K.txt"))
    image_paths = load_image_paths(dataset_path)

    # Initialize variables
    total_points = np.zeros((1, 3))
    total_colors = np.zeros((1, 3))
    camera_centers = []

    image0 = cv2.imread(image_paths[0])
    image1 = cv2.imread(image_paths[1])

    # Step 1 : Find features
    feature0, feature1 = extract_features(image0, image1)

    # Step 2 : Compute essential matrix
    E, feature0, feature1 = compute_essential_matrix(feature0, feature1, K)

    # Step 3 : Decompose essential matrix
    R, t, feature0, feature1 = decompose_essential_matrix(E, feature0, feature1, K)

    Rt0 = np.hstack((np.eye(3), np.zeros((3, 1))))
    Rt1 = np.hstack((R, t))
    P0 = K @ Rt0
    P1 = K @ Rt1

    camera_centers.append(np.zeros(3))
    camera_centers.append(-R.T @ t.ravel())

    # Step 4 : Triangulation
    points3d = triangulate_points(P0, P1, feature0, feature1)

    color_vec = np.array([image1[int(p[1]), int(p[0])] for p in feature1.astype(np.int32)])
    total_points = np.vstack((total_points, points3d))
    total_colors = np.vstack((total_colors, color_vec))
    open3d_ply(output_dir, total_points, total_colors, f"{dataset_name}_step_02", camera_centers)

    # Step 5 : Growing step
    for i in range(1, len(image_paths) - 1):
        image2 = cv2.imread(image_paths[i + 1])
        feature_current, feature2 = extract_features(image1, image2)

        if i != 0:
            points3d = triangulate_points(P0, P1, feature0, feature1)

        cm0, cm1, mask0, mask1 = match_common_points(feature1, feature_current, feature2)
        points3d_used = points3d[cm0]
        points2d = feature2[cm1]

        Rt2 = run_pnp(points3d_used, points2d, K)
        P2 = K @ Rt2

        points3d_new = triangulate_points(P1, P2, mask0, mask1)
        total_points = np.vstack((total_points, points3d_new))
        color_vec = np.array([image2[p[1], p[0]] for p in mask1.astype(np.int32)])
        total_colors = np.vstack((total_colors, color_vec))
        camera_position = -Rt2[:3, :3].T @ Rt2[:3, 3]
        camera_centers.append(camera_position)

        name = f"{dataset_name}_step_{i+2:02d}"
        open3d_ply(output_dir, total_points, total_colors, name, camera_centers)

        # Update for next iteration
        Rt0, P0 = Rt1.copy(), P1.copy()
        Rt1, P1 = Rt2.copy(), P2.copy()
        image0, image1 = image1.copy(), image2.copy()
        feature0, feature1 = feature_current.copy(), feature2.copy()

    if visualize:
        visualize_final_ply(dataset_name, len(image_paths))

if __name__ == "__main__":
    args = parse_args()
    main(args.dataset, visualize=args.visualize)