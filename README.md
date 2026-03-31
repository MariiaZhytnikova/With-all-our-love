# Hearts Segmentation (Noisy Images)

Task from the **IT-Jim Computer Vision course**.

This folder contains code from a computer vision course project where the goal was to **reveal the heart region from noisy images**.

Each script takes one input image from `input/`, processes it using OpenCV operations (color conversion / filtering / thresholding / edges / morphology), extracts the heart contour(s), and saves a **segmentation mask** to `output/`.

## Folder layout

- `scripts/`: runnable Python scripts for each heart variant
- `archive/`: original course submission text files (3rd is missing)
- `input/`: input images (`heart_*.png`)
- `output/`: generated masks (`heart_*.png`)

## How to run

Run from the `hearts/scripts/` directory so the relative paths match:

```bash
cd scripts
python heart_1.py
python heart_2.py
python heart_3.py
python heart_4_v1.py
python heart_4_v2.py
python heart_5.py
python heart_6.py
python heart_7.py
python heart_8.py
python heart_9.py
python heart_10.py
```

Each script expects `../input/heart_X.png` and writes to `../output/heart_X*.png`.

## Inputs -> outputs (and what was used)

The output images are contour-based masks where the heart region is segmented after edge/morphology + contour extraction.


### Pipelines summary

| Heart | Input -> Output | What was used (pipeline summary) |
|---|---|---|
| 1 | `input/heart_1.png` -> `output/heart_1.png` | RGB->gray, fixed threshold (`10`), Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 2 | `input/heart_2.png` -> `output/heart_2.png` | RGB->gray, adaptive threshold (Gaussian, block `171`, `C=2`), Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 3 | `input/heart_3.png` -> `output/heart_3.png` | **Reconstructed**: gray, Otsu threshold + binary inverse, Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 4 (v1) | `input/heart_4.png` -> `output/heart_4_v1.png` | Convert to RGB, K-means color clustering (`K=2`), then gray + mean threshold with binary inverse, Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 4 (v2) | `input/heart_4.png` -> `output/heart_4_v2.png` | HSV in-range masking with fixed green bounds, then invert mask |
| 5 | `input/heart_5.png` -> `output/heart_5.png` | BGR->HSV, zero H & S, HSV->gray, morphological close (`4x4`, `iter=1`), adaptive threshold (Mean, `143`, `C=2`), Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 6 | `input/heart_6.png` -> `output/heart_6.png` | BGR->HSV, zero H & S, morphological close (`6x6`, `iter=2`), bilateral filter, Otsu threshold, Canny edges, dilation, external contours (area filter `>400`), then filled contour(s), then inverted |
| 7 | `input/heart_7.png` -> `output/heart_7.png` | BGR->HSV, split V, equalizeHist(V), bilateral filter, morphological close (`5x5`, `iter=3`), adaptive threshold (Gaussian, `227`, `C=7`), Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 8 | `input/heart_8.png` -> `output/heart_8.png` | BBR->LAB, morphology close + open on the L channel, bilateral filter, adaptive threshold (Gaussian, `271`, `C=2`), Canny edges, dilation, external contours (area filter `>400`), then inverted |
| 9 | `input/heart_9.png` -> `output/heart_9.png` | BGR->gray, threshold with `np.mean(gray)` + binary inverse, Canny edges, dilation, external contours -> filled contour mask, then inverted |
| 10 | `input/heart_10.png` -> `output/heart_10.png` | BGR->gray, Otsu threshold + binary, morphological opening along horizontal structure (`3x1` kernel, `iter=2`), contours, then filled contour mask and inverted |

### Visual “was → become” gallery

| Heart | Input | Output |
| --- | --- | --- |
| 1 | ![heart 1 input](hearts/input/heart_1.png) | ![heart 1 output](hearts/output/heart_1.png) |
| 2 | ![heart 2 input](hearts/input/heart_2.png) | ![heart 2 output](hearts/output/heart_2.png) |
| 3 | ![heart 3 input](hearts/input/heart_3.png) | ![heart 3 output](hearts/output/heart_3.png) |
| 4a | ![heart 4 input](hearts/input/heart_4.png) | ![heart 4 v1 output](hearts/output/heart_4_v1.png) |
| 4b | ![heart 4 input](hearts/input/heart_4.png) | ![heart 4 v2 output](hearts/output/heart_4_v2.png) |
| 5 | ![heart 5 input](hearts/input/heart_5.png) | ![heart 5 output](hearts/output/heart_5.png) |
| 6 | ![heart 6 input](hearts/input/heart_6.png) | ![heart 6 output](hearts/output/heart_6.png) |
| 7 | ![heart 7 input](hearts/input/heart_7.png) | ![heart 7 output](hearts/output/heart_7.png) |
| 8 | ![heart 8 input](hearts/input/heart_8.png) | ![heart 8 output](hearts/output/heart_8.png) |
| 9 | ![heart 9 input](hearts/input/heart_9.png) | ![heart 9 output](hearts/output/heart_9.png) |
| 10 | ![heart 10 input](hearts/input/heart_10.png) | ![heart 10 output](hearts/output/heart_10.png) |
