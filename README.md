# Stereo Visual Odometry

A Python implementation of Stereo Visual Odometry for camera pose estimation and trajectory reconstruction in GNSS-denied environments. This project was developed as part of the Image Processing and Vision, and Robotics courses at Instituto Superior Técnico, Lisboa.

## 📋 Overview

This implementation estimates camera motion by analyzing sequences of stereo image pairs. The pipeline includes feature extraction, stereo and temporal matching, and pose estimation using different algorithms to reconstruct the camera's trajectory in 3D space.

The project compares different feature descriptors (ORB, SIFT) and pose estimation methods (Procrustes, PnP, Hybrid) to evaluate their performance on the KITTI dataset benchmark.

## 🎯 Key Features

- **Stereo Visual Odometry Pipeline**: Complete implementation from feature extraction to trajectory reconstruction
- **Multiple Feature Descriptors**: Support for ORB and SIFT features
- **Three Pose Estimation Methods**:
  - Procrustes (Rigid Transformation)
  - Perspective-n-Point (PnP)
  - Hybrid (Procrustes + PnP)
- **KITTI Dataset Integration**: Evaluation using the standard KITTI odometry benchmark
- **Comprehensive Visualization**: Trajectory plots, error analysis, and performance metrics

## 📊 Results

The best performance was achieved using **ORB features with Hybrid pose estimation** on KITTI sequence 00:

| Descriptor | Pose Method | Translation Error (%) | Rotation Error (deg/m) | Time per Frame (ms) |
|------------|-------------|----------------------|------------------------|---------------------|
| **ORB**    | **Hybrid**  | **3.687**            | **0.0221**            | **27.39**           |
| ORB        | PnP         | 3.858                | 0.0220                | 25.55               |
| ORB        | Procrustes  | 13.815               | 0.0709                | 27.01               |
| SIFT       | Hybrid      | 5.633                | 0.0275                | 88.70               |
| SIFT       | PnP         | 5.647                | 0.0275                | 87.19               |
| SIFT       | Procrustes  | 10.719               | 0.0525                | 88.65               |

### Performance Highlights

- **Translation Error**: ~3.6% on KITTI sequence 00
- **Processing Speed**: ~27 ms per frame with ORB (approximately **3× faster** than SIFT)
- **Estimated Path Length**: 3720.59 m (Ground Truth: 3724.19 m)

![Results Visualization](results.png)

*The visualization shows trajectory comparison, translation and rotation errors per frame, and overall performance metrics.*

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy opencv-python matplotlib
```

If you use NixOS or the Nix package manager, there is a flake with a development shell available:

```bash
nix develop --command zsh
```

### Dataset Setup

1. Download the KITTI Odometry Dataset from the [KITTI Vision Benchmark](http://www.cvlibs.net/datasets/kitti/eval_odometry.php)
2. Extract the dataset and organize it as follows:

```
dataset/
└── sequences/
    └── 00/
        ├── image_0/  # Left camera images
        ├── image_1/  # Right camera images
        └── calib.txt # Calibration parameters
```

### Running the Code

#### Basic Usage

To run visual odometry with default settings (ORB + Hybrid):

```bash
python stereo_vo.py <left_dir> <right_dir> <calib_file> <output_dir> <descriptor_type> <pose_method>
```

#### Complete Example

```bash
# Run with SIFT features and PnP pose estimation
python ./script/stereo_vo.py ./dataset/sequences/00/image_0 ./dataset/sequences/00/image_1 ./dataset/sequences/00/calib.txt ./output "SIFT" "pnp"
```

### Command Line Arguments

| Argument | Description | Default | Options |
|----------|-------------|---------|---------|
| `--sequence` | KITTI sequence number | `00` | `00-10` |
| `--detector` | Feature detector/descriptor | `ORB` | `ORB`, `SIFT` |
| `--method` | Pose estimation method | `hybrid` | `procrustes`, `pnp`, `hybrid` |
| `--visualize` | Enable real-time visualization | `False` | flag |
| `--save-results` | Save trajectory and metrics | `True` | flag |

## 🔬 Pipeline Overview

The visual odometry pipeline consists of the following stages:

1. **Feature Detection**: Extract distinctive keypoints using ORB or SIFT
2. **Stereo Matching**: Match features between left and right images at the same time step
3. **Temporal Matching**: Match features across consecutive left images
4. **3D Reconstruction**: Triangulate matched features to obtain 3D points
5. **Pose Estimation**: Compute camera motion using:
   - **Procrustes**: Rigid transformation minimizing 3D point distances
   - **PnP**: Non-linear optimization minimizing reprojection error
   - **Hybrid**: Procrustes initialization followed by PnP refinement
6. **Trajectory Reconstruction**: Compose sequential poses to build the complete trajectory
