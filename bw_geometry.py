"""Reference-anchored Bures-Wasserstein energy allocation in NumPy float64.

See README.md and the paper for usage and mathematical details."""
from dataclasses import dataclass
import numpy as np

__all__ = [
    "BuresWasserstein", "PreparedReference", "Decomposition",
    "ShrinkageCalibrator", "ShrinkageCalibration",
]

# ---------------------------------------------------------------------------
# Public object-oriented API
# ---------------------------------------------------------------------------


def _feature_array(features, name="features"):
    """Validate feature dimensions, values, and row norms."""
    if np.iscomplexobj(features):
        raise ValueError(f"{name} must contain real-valued features.")
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError(f"{name} must have shape (n_samples, n_features), both nonzero.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinity.")
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError(f"{name} contains zero or numerically overflowing rows.")
    return values


def _operator_array(operator, name="operator"):
    """Validate a real, finite, symmetric positive-definite matrix."""
    if np.iscomplexobj(operator):
        raise ValueError(f"{name} must be real-valued.")
    values = np.asarray(operator, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError(f"{name} must be a nonempty square matrix.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinity.")
    if not np.allclose(values, values.T, atol=1e-12, rtol=1e-10):
        raise ValueError(f"{name} must be symmetric.")
    values = _symmetrize(values)
    try:
        np.linalg.cholesky(values)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite; regularize features first.") from error
    return values


@dataclass(frozen=True)
class BuresWasserstein:
    """Construct feature operators and decompose squared BW distance.
    
    Use 0 < delta < 1 for shrinkage; calibrate it for the data.
    atol and rtol control eigenspace grouping. Features are normalized
    row-wise by default, then operators are trace-normalized and shrunk.
    Create a new instance to change these settings."""

    delta: float = 1e-4
    atol: float = 1e-12
    rtol: float = 1e-10

    def __post_init__(self):
        if not np.isfinite(self.delta) or not 0 < self.delta < 1:
            raise ValueError("delta must be finite and strictly between zero and one.")
        for name in ("atol", "rtol"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")

    def operator(self, features, *, normalize=True, center=False):
        """Construct a positive-definite, trace-one matrix from features.
        
        Optional centering follows row normalization and precedes shrinkage."""
        values = _feature_array(features)
        return _density_operator(
            values, normalize=normalize, center=center, delta=self.delta,
        )

    def compare_features(self, reference, endpoint, *, center=False):
        """Construct operators and return squared BW distance, energies, and shares.
        
        Rows are samples; feature dimensions must match, but sample counts may differ.
        QR factorization reduces matrix size. center=True centers each collection."""
        x = _feature_array(reference, "reference")
        y = _feature_array(endpoint, "endpoint")
        if x.shape[1] != y.shape[1]:
            raise ValueError("Reference and endpoint feature dimensions differ.")
        if not center:
            # Compare uncentered operators.
            return _bw_pair(x, y, self.delta, atol=self.atol, rtol=self.rtol)

        # Normalize rows, then center each collection.
        x, y = _row_normalize(x), _row_normalize(y)
        x, y = x - x.mean(axis=0), y - y.mean(axis=0)
        dimension = x.shape[1]
        # Use QR factorization for the shared basis.
        basis = np.linalg.qr(np.vstack((x, y)).T, mode="reduced")[0]

        def reduced_operator(values):
            coordinates = values @ basis
            trace = float(np.sum(coordinates ** 2))
            if trace <= 1e-15:
                raise ValueError("Cannot trace-normalize a degenerate centered collection.")
            return _symmetrize(
                (1 - self.delta) * (coordinates.T @ coordinates) / trace
                + self.delta / dimension * np.eye(basis.shape[1])
            )

        return self.compare_operators(reduced_operator(x), reduced_operator(y))

    def prepare_reference(self, operator):
        """Store a reference matrix and its eigenspaces for reuse.
        
        No normalization or shrinkage is applied; construct feature operators first."""
        return PreparedReference(operator, atol=self.atol, rtol=self.rtol)

    def compare_operators(self, reference, endpoint):
        """Compare positive-definite matrices without normalization or shrinkage.
        
        Both traces must equal one to use the trace-one excess-energy formulas."""
        return self.prepare_reference(reference).compare(endpoint)


class PreparedReference:
    """Reuse a reference matrix and its eigenspaces across comparisons.
    
    The input is copied, so edits to the original do not affect the reference.
    For feature arrays with few samples, prefer compare_features."""

    def __init__(self, operator, *, atol=1e-12, rtol=1e-10):
        for value in (atol, rtol):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Grouping tolerances must be finite and nonnegative.")
        self._operator = _operator_array(operator, "reference").copy()
        self._partition = _build_fine_empirical_partition(
            self._operator, atol=atol, rtol=rtol,
        )
        self._context = _make_bures_reference_context(self._operator)
        self._operator.setflags(write=False)

    @property
    def operator(self):
        """Return a copy of the stored reference matrix."""
        return self._operator.copy()

    @property
    def eigenvalues(self):
        """Return a copy of the reference eigenvalues in descending order."""
        return self._context.eigenvalues_descending.copy()

    @property
    def group_sizes(self):
        """Return the number of eigenvalues in each group."""
        return self._partition.cluster_sizes

    def compare(self, endpoint):
        """Return squared BW distance, energies, and shares relative to this reference."""
        endpoint = _operator_array(endpoint, "endpoint")
        if endpoint.shape != self._operator.shape:
            raise ValueError("Reference and endpoint operator shapes differ.")
        return _decompose(
            self._operator, endpoint,
            partition=self._partition, context=self._context,
        )


@dataclass(frozen=True)
class ShrinkageCalibration:
    """Store calibration results.
    
    delta_min is the smallest passing candidate; delta_used = delta_min * margin.
    threshold limits the condition number. audit stores (label, delta, condition)."""

    delta_min: float
    delta_used: float
    threshold: float
    margin: float
    audit: tuple


@dataclass(frozen=True)
class ShrinkageCalibrator:
    """Select shrinkage using independent calibration collections.
    
    Supply a dictionary of collection labels and feature arrays.
    Every collection must meet the condition-number threshold."""

    grid: tuple
    threshold: float = float(np.finfo(np.float64).eps ** -0.5)
    margin: float = 10.0

    def __post_init__(self):
        grid = tuple(sorted(set(float(value) for value in self.grid)))
        if not grid or any(not np.isfinite(v) or not 0 < v < 1 for v in grid):
            raise ValueError("grid must contain finite candidates strictly between 0 and 1.")
        if not np.isfinite(self.threshold) or self.threshold < 1:
            raise ValueError("threshold must be finite and at least one.")
        if not np.isfinite(self.margin) or self.margin < 1:
            raise ValueError("margin must be finite and at least one.")
        object.__setattr__(self, "grid", grid)

    def fit(self, reference_features, *, center=False):
        """Calibrate from reference features, without evaluation outcomes."""
        if not reference_features:
            raise ValueError("At least one independent calibration collection is required.")
        bounds = []
        for label, features in reference_features.items():
            x = _row_normalize(_feature_array(features, str(label)))
            if center:
                x = x - x.mean(axis=0)
            trace = float(np.sum(x * x))
            if trace <= 1e-15:
                raise ValueError("Degenerate calibration collection.")
            singular_values = np.linalg.svd(x, compute_uv=False)
            largest = float(singular_values[0] ** 2 / trace)
            # If n < d, the unshrunk operator has a zero eigenvalue.
            smallest = 0.0 if len(x) < x.shape[1] else float(singular_values[-1] ** 2 / trace)
            bounds.append((str(label), smallest, largest, x.shape[1]))

        # Check all collections for each candidate.
        audit, passing = [], []
        for delta in self.grid:
            conditions = []
            for label, smallest, largest, dimension in bounds:
                condition = (
                    ((1 - delta) * largest + delta / dimension)
                    / ((1 - delta) * smallest + delta / dimension)
                )
                conditions.append(condition)
                audit.append((label, delta, float(condition)))
            if all(value <= self.threshold for value in conditions):
                passing.append(delta)
        if not passing:
            raise ValueError("No candidate passes all calibration operators.")
        # Apply the margin to the smallest passing candidate.
        minimum = passing[0]
        used = float(minimum * self.margin)
        if not np.isfinite(used) or not 0 < used < 1:
            raise ValueError("The selected minimum times the margin must remain below one.")
        return ShrinkageCalibration(minimum, used, self.threshold, self.margin, tuple(audit))


# ---------------------------------------------------------------------------
# Internal numerical routines
# ---------------------------------------------------------------------------

# Remove rounding asymmetry.

def _symmetrize(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    return 0.5 * (A + A.T)

# Normalize each feature row to unit length.

def _row_normalize(features: np.ndarray) -> np.ndarray:
    X = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    # Norms have already been validated.
    return X / norms

# Construct, trace-normalize, and shrink the second moment.

def _density_operator(
    features: np.ndarray,
    *,
    normalize=True,
    center=False,
    delta=0.0001,
) -> np.ndarray:
    X = np.asarray(features, dtype=np.float64)
    if normalize:
        X = _row_normalize(X)
    if center:
        if np.all(X == X[0]):
            raise ValueError("Cannot trace-normalize a degenerate centered collection.")
        X = X - X.mean(axis=0, keepdims=True)
        # Match the normalized-feature cutoff; preserve raw-feature scale freedom.
        minimum_variation = 1e-15 if normalize else 0.0
        if float(np.sum(X * X)) <= minimum_variation:
            raise ValueError("Cannot trace-normalize a degenerate centered collection.")

    # Average sample outer products.
    with np.errstate(over="ignore", invalid="ignore"):
        C = _symmetrize(X.T @ X / len(X))
        trace = float(np.trace(C))
    if not np.isfinite(trace):
        raise ValueError("Feature second moment overflowed; rescale the input features.")
    if trace <= 0:
        raise ValueError('Feature second moment has nonpositive trace.')

    # Normalize the trace before shrinkage.
    rho = C / trace
    d = rho.shape[0]
    eps = float(delta)
    return _symmetrize((1.0 - eps) * rho + eps * np.eye(d, dtype=np.float64) / d)


@dataclass
class _SpectralPartition:
    """Eigenvalue indices grouped into numerical eigenspaces."""

    groups: list[np.ndarray]

    @property
    def cluster_sizes(self) -> tuple[int, ...]:
        return tuple((int(len(group)) for group in self.groups))

# Group consecutive eigenvalues whose adjacent gaps are within tolerance.

def _build_fine_empirical_partition(A: np.ndarray, *, atol=1e-12, rtol=1e-10) -> _SpectralPartition:
    values_ascending, _ = np.linalg.eigh(_symmetrize(A))
    values = values_ascending[::-1]
    gaps = values[:-1] - values[1:]
    groups = [[0]]
    for index, gap in enumerate(gaps):
        numerical_floor = atol + rtol * max(1.0, abs(values[index]), abs(values[index + 1]))
        if gap <= numerical_floor:
            groups[-1].append(index + 1)
        else:
            groups.append([index + 1])
    return _SpectralPartition(
        groups=[np.asarray(group, dtype=int) for group in groups],
    )


@dataclass
class _BuresReferenceContext:
    """Reference eigenvalues, eigenvectors, and energy weights."""

    eigenvalues_descending: np.ndarray
    eigenvectors_descending: np.ndarray
    metric_denominator: np.ndarray


def _make_bures_reference_context(A: np.ndarray) -> _BuresReferenceContext:
    A = _symmetrize(A)
    values_ascending, vectors_ascending = np.linalg.eigh(A)
    values = values_ascending[::-1]
    vectors = vectors_ascending[:, ::-1]
    if values.min() <= 0:
        raise ValueError('The regularized reference operator must be positive definite.')
    return _BuresReferenceContext(
        eigenvalues_descending=values,
        eigenvectors_descending=vectors,
        metric_denominator=values[:, None] + values[None, :],
    )


@dataclass
class Decomposition:
    """Squared BW distance, component energies, and shares.
    
    Shares are NaN when summed energy is at most 1e-10.
    residual = total_sq - spectral_sq - organizational_sq.
    For trace-one operators, excess energy = spectral_sq - total_sq**2 / 4."""
    total_sq: float
    spectral_sq: float
    organizational_sq: float
    spectral_fraction: float
    organizational_fraction: float
    residual: float

    @property
    def spec_minus_org(self) -> float:
        """Spectral energy minus organizational energy."""
        return self.spectral_sq - self.organizational_sq

    @property
    def org_minus_spec(self) -> float:
        """Organizational energy minus spectral energy."""
        return self.organizational_sq - self.spectral_sq

# Align factors and allocate energy within and across eigenspaces.

def _decompose(A, B, *, partition, context=None):
    context = _make_bures_reference_context(A) if context is None else context
    if np.array_equal(A, B):
        return Decomposition(0.0, 0.0, 0.0, np.nan, np.nan, 0.0)

    # Cholesky factors: A = LA @ LA.T and B = LB @ LB.T.
    LA, LB = (np.linalg.cholesky(A), np.linalg.cholesky(B))

    # Align the factors by orthogonal Procrustes.
    U, _, Vt = np.linalg.svd(LA.T @ LB, full_matrices=False)

    # Aligned factor difference; delta here is not the shrinkage parameter.
    delta = LB @ (Vt.T @ U.T) - LA

    # Solve for the transport displacement E = T - I.
    E = _symmetrize(np.linalg.solve(LA.T, delta.T).T)

    # Express E in the reference eigenbasis and mark within-group entries.
    H = context.eigenvectors_descending.T @ E @ context.eigenvectors_descending
    weight = 0.5 * context.metric_denominator
    block = np.zeros_like(H, dtype=bool)
    for g in partition.groups:
        block[np.ix_(g, g)] = True

    # Sum weighted squared entries within groups and across groups.
    spec = float(np.sum(weight[block] * H[block] ** 2))
    org = float(np.sum(weight[~block] * H[~block] ** 2))
    total = float(np.sum(delta ** 2))

    # Check energy additivity against the squared BW distance.
    residual = total - spec - org
    if abs(residual) > 1e-08 * max(total, 0.0001):
        raise FloatingPointError('BW decomposition residual too large')
    den = spec + org
    fs = spec / den if den > 1e-10 else np.nan
    return Decomposition(
        total,
        spec,
        org,
        fs,
        1 - fs,
        residual,
    )

# Reduce to a shared basis, retaining the original d in delta/d.
# Omitted directions are identical in both operators and contribute zero energy.

def _bw_pair(x, y, delta, *, atol=1e-12, rtol=1e-10):
    x, y = (_row_normalize(x), _row_normalize(y))
    if np.array_equal(x, y):
        return Decomposition(0.0, 0.0, 0.0, np.nan, np.nan, 0.0)

    # Compute the shared basis by QR factorization.
    d = x.shape[1]
    q = np.linalg.qr(np.vstack((x, y)).T, mode='reduced')[0]


    def matrix(a):
        v = a @ q
        return _symmetrize(
            (1 - delta) * (v.T @ v) / (a * a).sum() + delta / d * np.eye(q.shape[1]),
        )
    a, b = (matrix(x), matrix(y))
    return _decompose(a, b, partition=_build_fine_empirical_partition(a, atol=atol, rtol=rtol))
