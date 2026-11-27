
# 3D Point Cloud Segmentation and Reconstruction

A Python project for processing 3D point cloud data captured by a depth camera. It implements custom geometric segmentation algorithms to detect and reconstruct one sphere and multiple planar surfaces.

## Features

- Read and parse PCD point cloud files.
- Detect and reconstruct exactly one sphere.
- Detect multiple planar segments.
- Implement geometric segmentation from scratch using RANSAC.
- Export color-coded point clouds in PLY format.
- Automatically distinguish geometric primitives:
  - **Yellow:** Sphere
  - **Distinct colors:** Individual planes
  - **Grey/Black:** Unclassified points (if retained)


## Execution

Run the notebook using Jupyter Notebook or JupyterLab.

The command-line application can also be executed using:

```bash
python main.py input_file.pcd output_file.ply
```

## Output

The application generates colored PLY point clouds that visualize the detected sphere and planar surfaces.

## Implementation Constraints

The geometric segmentation algorithms and PCD/PLY file handling are implemented from scratch. Dedicated 3D processing libraries such as Open3D, PCL, and Trimesh are not used.

## Author

Mariam Zahid

**Course:** 3D Computer Vision  
**Institution:** Eötvös Loránd University (ELTE)
