# bw-geometry

This package implements the reference-anchored Bures–Wasserstein (BW) energy
decomposition in **[Geometric Decomposition of Generative Feature Shift with an
Application to Classifier-Free Guidance Scheduling](https://arxiv.org/abs/2611.36791)**
using NumPy.

**Authors:** Jihyoung Yi and Zhou Wang  
**Affiliation:** University of Waterloo

It includes BW geometry and shrinkage calibration.

## Installation

The package requires Python 3.10 or later and NumPy. To install it, run the
following command from the downloaded repository directory:

```bash
python -m pip install .
```

Alternatively, install NumPy and place `bw_geometry.py` in the same directory as your script.

## Compare feature collections

Each row represents one sample. Use the same feature encoder and feature
dimension for both collections; the number of samples can differ.

```python
import numpy as np
from bw_geometry import BuresWasserstein

rng = np.random.default_rng(42)

# Synthetic example: 32 samples, each with 384 feature coordinates.
reference_features = rng.normal(size=(32, 384))
comparison_features = rng.normal(size=(32, 384))
comparison_features[:, 0] += 1.0

# Illustrative shrinkage; calibrate separately for your data, as below.
geometry = BuresWasserstein(delta=1e-4)
result = geometry.compare_features(reference_features, comparison_features)

print(result.total_sq)             # Squared BW distance, D.
print(result.spectral_sq)          # Energy within reference eigenspaces.
print(result.organizational_sq)    # Energy across reference eigenspaces.
print(result.spectral_fraction)    # Fraction, not a percentage.

# Valid for trace-one operators constructed from features.
excess_energy = result.spectral_sq - result.total_sq**2 / 4
```

For positive-definite operators, the energies satisfy

$$d_{\mathrm{BW}}^2(A,B)=E_{\mathrm{spec}\mid A}(B)+E_{\mathrm{org}\mid A}(B).$$

Swapping the reference and comparison leaves the total distance unchanged,
but can change how the energy is allocated. The two components split the BW
logarithmic displacement within and across reference eigenspaces. They do not
separately measure changes in eigenvalues and eigenvectors. For trace-one
operators, the paper establishes $E_{\mathrm{spec}}\geq D^2/4$, where
$D=d_{\mathrm{BW}}^2(A,B)$.
Excess energy is $E_{\mathrm{spec}}-D^2/4$; excess share is
$E_{\mathrm{spec}}/D-D/4$ when $D>0$.

## Independent shrinkage calibration

Use calibration collections independent of the evaluation data. Select the
grid, conditioning threshold, and margin without using evaluation outcomes.

```python
from bw_geometry import ShrinkageCalibrator

# Additional synthetic draws, separate from the example collections above.
calibration_sets = {
    "reference_0": rng.normal(size=(16, 384)),
    "reference_1": rng.normal(size=(16, 384)),
}
calibration = ShrinkageCalibrator(
    grid=(1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4),
    margin=10.0,
).fit(calibration_sets)

geometry = BuresWasserstein(delta=calibration.delta_used)
print(calibration.delta_min, calibration.delta_used)
```

The calibrator selects the smallest grid value that passes the conditioning
check for every calibration operator. By default, it uses ten times that value
for the analysis. The default condition-number threshold, `np.finfo(np.float64).eps**-0.5`,
sets the maximum permitted condition number for the calibrated operators.

## API and numerical conventions

| Method | Purpose |
|---|---|
| `geometry.compare_features(X, Y)` | Construct regularized operators from the feature collections and return the squared BW distance, spectral and organizational energies, and their shares. |
| `geometry.operator(X)` | Construct a trace-one operator as a full matrix. |
| `geometry.compare_operators(A, B)` | Compare already-constructed positive-definite matrices. |
| `geometry.prepare_reference(A)` | Prepare a reference once, then reuse it with `reference.compare(B)`. |
| `ShrinkageCalibrator(...).fit(collections)` | Select shrinkage using independent collections. |

Each feature row is normalized to unit length. The code then constructs the
second-moment matrix, normalizes it to trace one, and applies isotropic shrinkage:
`(1 - delta) * rho + delta * I / d`.

To center the features, set `center=True` in `operator` or `compare_features`.
This subtracts each collection's mean after row normalization, before trace
normalization and shrinkage. If centering leaves no feature variation, the code
raises an error since the resulting zero-trace matrix cannot be normalized.

The feature comparison uses an exact QR reduction to the joint sample span,
retaining the original dimension `d` in the shrinkage term. The distance uses
Cholesky factors and orthogonal Procrustes alignment; solving a linear system yields
the transport displacement used to compute the component energies.

`compare_operators` and `prepare_reference` use the matrices as supplied, without
normalization or shrinkage. Both matrices must have trace one for the trace-one
bound to apply. `prepare_reference` stores a copy of the input matrix, so subsequent changes
to the original leave the stored reference unchanged.

The default grouping tolerances are `atol=1e-12` and `rtol=1e-10`. Adjacent reference
eigenvalues are grouped when their gap is at most
`atol + rtol * max(1, abs(lambda_i), abs(lambda_j))`. Consecutive qualifying pairs
form one group. This treats sufficiently close eigenvalues as a numerical
approximation to an exactly repeated eigenspace.

The summary fields are:

- `spectral_fraction`: spectral energy divided by the sum of both energies.
- `organizational_fraction`: organizational energy divided by the sum of both energies.
- `spec_minus_org`: spectral energy minus organizational energy.
- `org_minus_spec`: organizational energy minus spectral energy.
- `residual`: total squared distance minus the sum of both energies.

Both fractions are returned as `NaN` when the sum of the component energies
is at most `1e-10`. The two gaps are negatives of each other.

Calculations use NumPy float64 on the CPU. Batching and automatic differentiation
are not supported.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check the BW formula, energy additivity, invariance, joint-span
reduction, the trace-one bound, centering, calibration, and input validation.
They use synthetic data and require no GPU or external datasets.

## Citation and mathematical references

If you use this implementation or the decomposition in research, please cite:

```bibtex
@misc{yi2026geometric,
  title         = {{Geometric Decomposition of Generative Feature Shift with an Application to Classifier-Free Guidance Scheduling}},
  author        = {Jihyoung Yi and Zhou Wang},
  year          = {2026},
  eprint        = {2611.36791},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2611.36791},
  url           = {https://arxiv.org/abs/2611.36791}
}
```

[CITATION.cff](CITATION.cff) sets the paper as GitHub's preferred citation.
The BW factor and transport identities follow
[Bhatia, Jain, and Lim (2019)](https://doi.org/10.1016/j.exmath.2018.01.002).
For the classical commuting–orbit tangent-space decomposition, see
[Dittmann (1999)](https://doi.org/10.1088/0305-4470/32/14/007).

## License

[MIT License](LICENSE). Copyright (c) 2026 Jihyoung Yi and Zhou Wang.
The citation request is separate from the MIT license conditions.
