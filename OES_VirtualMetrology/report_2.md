# Virtual Metrology of Critical Dimensions in Plasma Etch Processes Using Entire Optical Emission Spectrum

- Keyword combination used for this folder: `OES` + `Virtual Metrology`
- Routine date: 2026-05-27 (paper published 2024-06, within 2-year window)

## Paper
- Title: Virtual Metrology of Critical Dimensions in Plasma Etch Processes Using Entire Optical Emission Spectrum
- Authors: Roberto Dailey, Sam Bertelson, Jinki Kim, Dragan Djurdjanovic
- Journal: IEEE Transactions on Semiconductor Manufacturing, Vol. 37, No. 3, pp. 363-372 (2024)
- DOI: https://doi.org/10.1109/TSM.2024.3416844
- IEEE Xplore: https://ieeexplore.ieee.org/document/10570074

## Keyword match (>=2 required)
1. OES (Optical Emission Spectroscopy) — The input to the VM model is the entire time-wavelength OES signal recorded during the plasma etch process, capturing the full spectral and temporal evolution of plasma emission.
2. Virtual Metrology — The system predicts wafer-level critical dimensions (CD) without physical metrology, using in-situ OES signals as the sole input — the textbook definition of virtual metrology.

## Methods (summary)
- Setting: Plasma etch processes in a 300 mm production wafer fabrication facility. OES sensors record the full optical emission spectrum (hundreds of wavelengths) at multiple time points during each etch step.
- Data representation: Each wafer's OES signal is a 2D matrix (time × wavelength). The entire matrix is flattened into a single high-dimensional vector, preserving all temporal and spectral information.
- Dimensionality reduction: Singular Value Decomposition (SVD) is applied to the matrix of flattened OES vectors from the training set. Low-rank SVD projections serve as compact feature vectors — each wafer is represented by its coordinates in the truncated SVD basis.
- VM models: Three regression architectures are compared:
  - Ridge Regression (linear baseline)
  - Artificial Neural Network (ANN, multi-layer perceptron)
  - Random Forest
  All take the SVD-projected features as inputs and predict critical dimensions (etch depth, line width, etc.).
- Benchmarks: The SVD-based OES features are compared against hand-crafted benchmark features commonly used in production VM (e.g. statistical summaries, selected emission line intensities, PCA of time traces).
- Evaluation: Hold-out wafer-level prediction accuracy, assessed by R², RMSE, and MAPE.

## Conclusions (as stated by the authors)
- SVD-based features extracted from the full OES signal consistently outperform benchmark hand-crafted VM features across all three regression models, demonstrating that retaining the entire time-wavelength structure captures information lost by feature engineering.
- Among the regression models, ANN and Random Forest achieve the best accuracy, with the SVD-ANN combination providing the strongest overall performance.
- The SVD projection is computationally efficient and produces a fixed-length feature vector regardless of the number of OES time points or wavelengths, making it scalable to different tools and recipes.
- The method requires no domain-expert feature selection (no manual choice of emission lines or time windows), reducing setup effort when deploying VM on new etch processes.
- Implication: the full OES spectrum contains rich information about the plasma state that can be leveraged for non-invasive, real-time prediction of wafer quality — a key enabler for closed-loop process control.

## Code availability from the authors
No public code repository accompanies the IEEE TSM paper. We provide a self-contained reference implementation below.

## Reference code
See `reference_code_2.py`. It:
- generates synthetic OES signals (time × wavelength matrices) with embedded spectral features that correlate with a target critical dimension;
- applies SVD to extract compact feature vectors;
- trains Ridge Regression, MLP, and Random Forest models to predict CD from SVD features;
- compares prediction accuracy across models and reports R² and RMSE;
- plots predicted vs actual CD.

Run: `python reference_code_2.py` (NumPy, Scikit-learn, Matplotlib required).
