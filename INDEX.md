# Routine runs: Plasma Reconstruction / State Estimation

Overall topic: Plasma Reconstruction and Mapping, Plasma State Estimation — Data-driven Plasma Modeling / Non-invasive Plasma Diagnostics based on Inverse Problems.

Each subfolder is named `keyword1_keyword2[_keyword3]` (the keyword combination used for the search). Each subfolder contains `report.md` (paper link, methods, conclusion) and `reference_code.py` (runnable reference implementation; written locally since no public code accompanies the paper itself or only the dataset is public).

## Routine run 2026-04-23

Trigger window: 2024-04-23 .. 2026-04-23.

| Folder | Paper | Year | Primary keywords matched |
|---|---|---|---|
| `VirtualMetrology_PlasmaUniformityProfiling/` | Turica et al., "Reconstructions of electron-temperature profiles from EUROfusion Pedestal Database using turbulence models and machine learning", arXiv:2504.17486 | 2025 | Virtual Metrology, Plasma Uniformity Profiling, Spatially Resolved Mapping |
| `InverseProblemSolving_SurrogateModeling/` | Curvo, Ferreira, Jorge, "Using Deep Learning to Design High Aspect Ratio Fusion Devices", J. Plasma Phys. 91 E38 / arXiv:2409.00564 | 2024 | Inverse Problem Solving, Surrogate Modeling, (Invertible Neural Networks in spirit via MDN) |
| `MultiPhysicsModeling_SurrogateModeling/` | Zhao et al., "Physics insights from a large-scale 2D UEDGE simulation database for detachment control in KSTAR", arXiv:2510.16199 | 2025 | Multi-physics Modeling, Surrogate Modeling, Plasma Uniformity Profiling, Spatially Resolved Mapping |

## Routine run 2026-12-30 (this run)

Trigger window: 2024-12-30 .. 2026-12-30. No overlap with prior runs.

| Folder | Paper | Year | Primary keywords matched |
|---|---|---|---|
| `MagneticEquilibriumReconstruction_VirtualMetrology/` | Rousseau et al., "TokaMark: A Comprehensive Benchmark for MAST Tokamak Plasma Models", arXiv:2602.10132 (KDD 2026) | 2026 | Magnetic Equilibrium Reconstruction, Virtual Metrology, Spatially Resolved Mapping, Plasma Uniformity Profiling |
| `InverseProblemSolving_MagneticFluxFunction/` | Ewers et al. (Proxima Fusion), "CoilStellaration: A Dataset and Benchmark for Engineering-Aware Stellarator Coilset Generation", arXiv:2611.12689 | 2026 | Inverse Problem Solving, Magnetic Flux Function, Surrogate Modeling, Free-boundary Equilibrium |
| `VirtualMetrology_MicrowaveInterferometry/` | Gupta et al., "Benchmarking Sensor Robustness in Plasma Diagnostic Models: A Systematic Evaluation on TokaMark", arXiv:2607.11915 | 2026 | Virtual Metrology, Microwave Interferometry, Spatially Resolved Mapping |

## Running the reference code

All six scripts depend only on numpy + torch:

```
pip install numpy torch
# 2026-04-23 run
python VirtualMetrology_PlasmaUniformityProfiling/reference_code.py
python InverseProblemSolving_SurrogateModeling/reference_code.py
python MultiPhysicsModeling_SurrogateModeling/reference_code.py
# 2026-12-30 run
python MagneticEquilibriumReconstruction_VirtualMetrology/reference_code.py
python InverseProblemSolving_MagneticFluxFunction/reference_code.py
python VirtualMetrology_MicrowaveInterferometry/reference_code.py
```

---

# Routine run 2026-05-27: Plasma Reconstruction / State Estimation

Trigger: papers published within 2 years of routine-run date (2024-05-27 .. 2026-05-27).
Overall topic: Plasma Reconstruction and Mapping, Plasma State Estimation — Data-driven Plasma Modeling / Non-invasive Plasma Diagnostics based on Inverse Problems.

## Papers included (new for this routine, no overlap with prior runs)

| Folder | Paper | Year | Primary keywords matched |
|---|---|---|---|
| `MagneticEquilibriumReconstruction_FreeBoundaryEquilibrium/` | Gianfico et al., "CARONTE: a Physics-Informed Extreme Learning Machine-Based Algorithm for Plasma Boundary Reconstruction", arXiv:2512.16689 | 2025 | Magnetic Equilibrium Reconstruction, Free-boundary Equilibrium, Equilibrium Fitting, Magnetic Flux Function |
| `TomographicReconstruction_SpatiallyResolvedMapping/` | Czarski et al., "Reconstruction of Tokamak Plasma Emissivity Distribution by Approximation with Basis Functions", Sensors 25(10):3162 | 2025 | Tomographic Reconstruction, Spatially Resolved Mapping, Inverse Problem Solving |
| `SurrogateModeling_SpatiallyResolvedMapping/` | Pamarty et al., "Data-driven surrogate model for etch rate profiles using sensor data from a reactive ion etcher", arXiv:2409.12925 | 2024 | Surrogate Modeling, Spatially Resolved Mapping, Virtual Metrology, Plasma Uniformity Profiling |
| `OES_VirtualMetrology/` | Dailey et al., "Virtual Metrology of Critical Dimensions in Plasma Etch Processes Using Entire Optical Emission Spectrum", IEEE TSM 37(3):363-372 | 2024 | OES, Virtual Metrology |
| `PlasmaUniformityProfiling_SpatiallyResolvedMapping/` | Kim et al., "Wafer-Level Etch Spatial Profiling for Process Monitoring from Time-Series with Time-LLM", arXiv:2603.23576 | 2026 | Plasma Uniformity Profiling, Spatially Resolved Mapping, Virtual Metrology |

## Running the reference code

Scripts 1-2 require numpy + scipy + matplotlib:
```
pip install numpy scipy matplotlib
python MagneticEquilibriumReconstruction_FreeBoundaryEquilibrium/reference_code.py
python TomographicReconstruction_SpatiallyResolvedMapping/reference_code.py
```

Script 3 requires numpy + torch + scipy + matplotlib:
```
pip install numpy torch scipy matplotlib
python SurrogateModeling_SpatiallyResolvedMapping/reference_code.py
```

Script 4 requires numpy + scikit-learn + matplotlib:
```
pip install numpy scikit-learn matplotlib
python OES_VirtualMetrology/reference_code.py
```

Script 5 requires numpy + torch + matplotlib:
```
pip install numpy torch matplotlib
python PlasmaUniformityProfiling_SpatiallyResolvedMapping/reference_code.py
```
