# Wafer-Level Etch Spatial Profiling for Process Monitoring from Time-Series with Time-LLM

- Keyword combination used for this folder: `Plasma Uniformity Profiling` + `Spatially Resolved Mapping` (+ `Virtual Metrology`)
- Routine date: 2026-05-27 (paper published 2026-03-24, within 2-year window)

## Paper
- Title: Wafer-Level Etch Spatial Profiling for Process Monitoring from Time-Series with Time-LLM
- Authors: Hyunwoo Kim, Munyoung Lee, Seung Hyub Jeon, Kyu Sung Lee
- Affiliation: Electronics and Telecommunications Research Institute (ETRI), Daejeon, Republic of Korea
- Preprint (arXiv): https://arxiv.org/abs/2603.23576
- Published: March 24, 2026
- Dataset: BOSCH plasma-etching dataset (Zenodo: https://zenodo.org/records/17122442)

## Keyword match (>=2 required)
1. Plasma Uniformity Profiling — The paper directly targets wafer-level spatial etch uniformity: predicting how etch depth varies across the wafer from in-situ process signals, enabling real-time uniformity monitoring.
2. Spatially Resolved Mapping — The model outputs a full 2D wafer-level spatial distribution of etch depth (not a scalar or 1D profile), mapping from time-series process signals to multi-site spatial measurements.
3. Virtual Metrology — The system infers post-etch wafer quality (etch depth at multiple spatial locations) from in-situ process sensor time-series, fitting the virtual metrology paradigm.

## Methods (summary)
- Problem formulation: Given multichannel in-situ process time-series X (e.g. OES signals, RF power, pressure, gas flows recorded at each time step during etch), predict the wafer-level etch depth map y = [y_1, ..., y_S] at S spatial measurement sites across the wafer.
- Time-LLM reprogramming: The paper adapts the Time-LLM framework (originally designed for time-series forecasting) to spatial regression. Key modifications:
  - Input embedding: The multichannel process time-series is tokenized and embedded using a patch-based strategy compatible with the pre-trained LLM's token space.
  - LLM backbone: A frozen pre-trained large language model (e.g. GPT-2 or LLaMA) serves as a general-purpose sequence encoder. Its weights are not fine-tuned; instead, lightweight prompt/prefix tokens are learned to reprogram the LLM for the plasma etch domain.
  - Output projection: Instead of forecasting future time steps (as in standard Time-LLM), the output head is redesigned to project the LLM's hidden states into the wafer spatial dimension, predicting etch depth at each measurement site.
- Training: Only the input embeddings, prompt tokens, and output projection layers are trained; the LLM backbone remains frozen, drastically reducing the number of trainable parameters.
- Dataset: The BOSCH plasma-etching dataset, which contains OES time-series and wafer-level etch depth measurements from a BOSCH deep reactive-ion etching (DRIE) process.
- Baselines: Compared against standard regression methods (MLP, CNN-regression, LSTM) and the original Time-LLM configured for multi-output regression.
- Data-limited evaluation: The paper emphasizes performance under small-sample conditions (few hundred wafers), where the frozen LLM's pre-trained representations provide beneficial inductive bias.

## Conclusions (as stated by the authors)
- The Time-LLM-based spatial regression model achieves competitive or superior accuracy compared to fully trained neural networks for wafer-level etch depth prediction, especially under data-limited conditions.
- The frozen LLM backbone provides a strong inductive bias for capturing temporal patterns in process time-series, reducing overfitting when training data is scarce — a common scenario in semiconductor manufacturing.
- The reprogramming approach is modular: different LLM backbones can be swapped without retraining the domain-specific layers, offering flexibility.
- The wafer-level spatial output enables process engineers to monitor etch uniformity in real time, detecting center-to-edge drift, tilt, or localized non-uniformity patterns from in-situ signals alone.
- The BOSCH dataset and codebase provide a reproducible benchmark for future work on spatial virtual metrology.

## Code availability from the authors
The paper references the BOSCH plasma-etching dataset on Zenodo. No standalone code repository is linked in the preprint. We provide a simplified reference implementation below that demonstrates the core idea (time-series → spatial regression) without requiring a full LLM.

## Reference code
See `reference_code.py`. It:
- generates synthetic multichannel process time-series and corresponding wafer etch depth maps with spatial uniformity variations;
- implements a simplified time-series encoder (1D-CNN + attention) that mimics the role of the LLM backbone;
- projects the encoded sequence representation to multi-site spatial predictions;
- trains on a small dataset and evaluates spatial prediction accuracy;
- plots ground-truth vs predicted wafer etch depth maps.

Run: `python reference_code.py` (NumPy, PyTorch, Matplotlib required).
