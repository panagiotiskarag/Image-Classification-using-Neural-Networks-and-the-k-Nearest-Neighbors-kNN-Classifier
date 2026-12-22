Overview
This project evaluates classical handcrafted visual descriptors against two classification paradigms—a PyTorch Multi-Layer Perceptron (MLP) and **scikit-learn k-Nearest Neighbors (kNN)**—on both **CIFAR-10** and **CIFAR-100**.

Feature Engineering & Pipeline

* Color Descriptors: Extracts normalized HSV channel histograms (`H`, `S`, `V`) using OpenCV (`cv2.calcHist`).
* Edge Descriptors: Computes Sobel gradient magnitudes and builds normalized edge-intensity histograms.
* Feature Modes: Benchmarks `color`, `edge`, and `combined` feature representations across a stratified train/validation split.
* Models & Evaluation: Trains an MLP with `ReLU`, `Dropout(0.5)`, `Adam`, and early stopping alongside a `kNN` grid search (`k` in `{1, 5, 11}`, Euclidean distance), logging learning curves, confusion matrices, and a final accuracy comparison table.

Technical Notes
* **Subset Flag Guard:** `USE_SUBSET` is defined at the top of the script, so `SUBSET_SIZE` must be defined before enabling subset runs.
* **Runtime & Hardware:** Runs automatically on CUDA when available, with full CIFAR-100 runs taking noticeably longer due to kNN evaluation and plotting calls.
