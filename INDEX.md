# Routine runs: Plasma Reconstruction / State Estimation

Overall topic: Plasma Reconstruction and Mapping, Plasma State Estimation — Data-driven Plasma Modeling / Non-invasive Plasma Diagnostics based on Inverse Problems.

Each subfolder is named `keyword1_keyword2[_keyword3]` (the keyword combination used for the search). Each subfolder contains `report.md` (paper link, methods, conclusion) and `reference_code.py` (runnable reference implementation of the paper's core idea, since no public code accompanied the papers themselves).

## Routine run 2026-04-23

Window: 2024-04-23 .. 2026-04-23.

| Folder | Paper | Year | Primary keywords matched |
|---|---|---|---|
| `VirtualMetrology_PlasmaUniformityProfiling/` | Turica et al., "Reconstructions of electron-temperature profiles from EUROfusion Pedestal Database using turbulence models and machine learning", arXiv:2504.17486 | 2025 | Virtual Metrology, Plasma Uniformity Profiling, Spatially Resolved Mapping |
| `InverseProblemSolving_SurrogateModeling/` | Curvo, Ferreira, Jorge, "Using Deep Learning to Design High Aspect Ratio Fusion Devices", J. Plasma Phys. 91 E38 / arXiv:2409.00564 | 2024 | Inverse Problem Solving, Surrogate Modeling, (Invertible Neural Networks in spirit via MDN) |
| `MultiPhysicsModeling_SurrogateModeling/` | Zhao et al., "Physics insights from a large-scale 2D UEDGE simulation database for detachment control in KSTAR", arXiv:2510.16199 | 2025 | Multi-physics Modeling, Surrogate Modeling, Plasma Uniformity Profiling, Spatially Resolved Mapping |

## Routine run 2026-06-03

Window: 2024-06-03 .. 2026-06-03. No overlap with the 2026-04-23 papers.

| Folder | Paper | Year | Primary keywords matched |
|---|---|---|---|
| `LangmuirProbe_InverseProblemSolving/` | J. Y. Kim, "Robust Extraction of Electron Energy Probability Function via Neural Network-Based Smoothing", arXiv:2503.23643 | 2025 | Plato/Langmuir Probe, Inverse Problem Solving, (Plasma Sheath Dynamics) |
| `PlasmaSheathDynamics_SurrogateModeling/` | Webb, Li & McDevitt, "A Deep Learning Approach to Describing the Plasma Sheath", arXiv:2604.22566 | 2026 | Plasma Sheath Dynamics, Surrogate Modeling, Multi-physics Modeling |
| `MagneticEquilibriumReconstruction_EquilibriumFitting/` | Zheng et al., "PTEFIT — Real-time Plasma Equilibrium Reconstruction in EXL-50U Spherical Torus", arXiv:2601.12378 | 2026 | Magnetic Equilibrium Reconstruction, Equilibrium Fitting, Free-boundary Equilibrium, Magnetic Flux Function |

## Running the reference code

All scripts depend only on numpy + torch (+ scipy for some of the 2026-04-23 batch).

```
pip install numpy torch scipy

# 2026-04-23 batch
python VirtualMetrology_PlasmaUniformityProfiling/reference_code.py
python InverseProblemSolving_SurrogateModeling/reference_code.py
python MultiPhysicsModeling_SurrogateModeling/reference_code.py

# 2026-06-03 batch
python LangmuirProbe_InverseProblemSolving/reference_code.py
python PlasmaSheathDynamics_SurrogateModeling/reference_code.py
python MagneticEquilibriumReconstruction_EquilibriumFitting/reference_code.py
```
