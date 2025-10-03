# Structure from Motion (SfM)

> An academic project completed at DGIST as part of the Computer Vision course.

Structure from Motion (SfM) is the process of estimating three-dimensional structures from two-dimensional image sequences. This implementation follows an incremental approach to reconstruct 3D scenes from a set of overlapping images.

## Project Structure

```
.
├── calibrate.py            # Camera calibration script
├── main.py                 # Main SfM implementation
├── data/                   # Input datasets
│   └── dataset_name/       # Each dataset in its own folder
│       ├── K.txt           # Camera intrinsic matrix
│       └── *.jpg/png       # Input images
├── res/                    # Results folder
│   └── dataset_name/       # Results for each dataset
│       └── *_step_XX.ply   # Output point clouds for each step
├── calibration/            # Calibration data
│   ├── images_calibration/ # Images for calibration
│   │   └── *.jpg/png       # Calibration images
│   └── res_calibration/    # Calibration results
│       ├── K.txt           # Camera intrinsic matrix
│       └── distortion.txt  # Camera distortion coefficients
└── README.md               # Project documentation
```

## Pipeline Implementation

The SfM pipeline follows these key steps:

1. **Feature Extraction & Matching (Two-View)**
   - Extract SIFT features from images
   - Find matching features between image pairs
   - Reject outliers using RANSAC

2. **Initialization Step**
   - Select the best image pair
   - Estimate motion (R and t) via essential matrix
   - Reconstruct initial 3D points

3. **Growing Step**
   - Add new images incrementally
   - Compute pose using PnP algorithm
   - Triangulate more 3D points

## Requirements

```bash
pip install numpy
pip install opencv-python
pip install open3d
```

## Usage

Run the SfM pipeline on your dataset:

```bash
python main.py --dataset DATASET_NAME --visualize
```

Parameters:
- `DATASET_NAME`: Name of the folder inside `data/` containing images and K.txt
- `--visualize`: Optional flag to visualize the final point cloud

## Output

- PLY files for each step of the reconstruction (from 2-view to N-view)
- These can be visualized using software like MeshLab or Open3D

## Creating Your Own Dataset

Tips for creating your own dataset:
1. Use a fixed-focus camera
2. Perform camera calibration
3. Take images with sufficient overlap
4. Place the images and K.txt in a new folder within the data directory

### Camera Calibration

Use the provided calibration script with a chessboard pattern:

```bash
python calibrate.py
```

This script:
- Uses a chessboard pattern for calibration of 7x9 squares
- Chessboard pattern images should be stored in `calibration/images_calibration/`
- Calculates the camera intrinsic matrix (K) and distortion coefficients
- Saves results as K.txt and distortion.txt in `calibration/res_calibration/`

## License

Academic project - DGIST South Korea

---

*Developed as part of the Computer Vision course*
