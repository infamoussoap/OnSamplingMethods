import numpy as np
from scipy.stats import norm, t


def sliced_wasserstein_history(
    samples,
    distribution="normal",
    df=None,
    location=None,
    scale_matrix=None,
    n_projections=100,
    order=1,
    cumulative=True,
    rng=None,
):
    """
    Sliced Wasserstein distance at every iteration.

    Parameters
    ----------
    samples : ndarray, shape (n_iterations, n_chains, dimension)
    distribution : {"normal", "student_t"}
    df : float, optional
        Degrees of freedom for the Student-t target.
    location : ndarray, shape (dimension,), optional
    scale_matrix : ndarray, shape (dimension, dimension), optional
        Covariance matrix for a Gaussian target or scale matrix for a
        Student-t target.
    n_projections : int
    order : float
        Wasserstein order. For Student-t, require order < df.
    cumulative : bool
        If True, distance at iteration i uses samples[:i + 1].
        If False, distance at iteration i uses only samples[i].
    rng : int or numpy.random.Generator, optional

    Returns
    -------
    distances : ndarray, shape (n_iterations,)
    """
    samples = np.asarray(samples, dtype=float)

    if samples.ndim != 3:
        raise ValueError(
            "samples must have shape (n_iterations, n_chains, dimension)"
        )

    n_iterations, n_chains, dimension = samples.shape
    rng = np.random.default_rng(rng)

    if location is None:
        location = np.zeros(dimension)
    if scale_matrix is None:
        scale_matrix = np.eye(dimension)

    location = np.asarray(location, dtype=float)
    scale_matrix = np.asarray(scale_matrix, dtype=float)

    if location.shape != (dimension,):
        raise ValueError(f"location must have shape ({dimension},)")

    if scale_matrix.shape != (dimension, dimension):
        raise ValueError(
            f"scale_matrix must have shape ({dimension}, {dimension})"
        )

    if distribution == "student_t":
        if df is None:
            raise ValueError("df must be supplied for a Student-t target")
        if order >= df:
            raise ValueError("For a Student-t target, order must be less than df")
    elif distribution != "normal":
        raise ValueError("distribution must be 'normal' or 'student_t'")

    # Use the same projection directions at every iteration.
    directions = rng.normal(size=(n_projections, dimension))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    projected_location = directions @ location
    projected_scale = np.sqrt(
        np.einsum(
            "ki,ij,kj->k",
            directions,
            scale_matrix,
            directions,
        )
    )

    # Shape: (iteration, chain, projection)
    projected_samples = samples @ directions.T

    distances = np.empty(n_iterations)

    for iteration in range(n_iterations):
        if cumulative:
            empirical = projected_samples[: iteration + 1].reshape(
                -1, n_projections
            )
        else:
            empirical = projected_samples[iteration]

        empirical = np.sort(empirical, axis=0)
        n_empirical = empirical.shape[0]

        probabilities = (
            np.arange(n_empirical, dtype=float) + 0.5
        ) / n_empirical

        if distribution == "normal":
            standard_quantiles = norm.ppf(probabilities)
        else:
            standard_quantiles = t.ppf(probabilities, df=df)

        target_quantiles = (
            projected_location[None, :]
            + standard_quantiles[:, None] * projected_scale[None, :]
        )

        projection_distances_p = np.mean(
            np.abs(empirical - target_quantiles) ** order,
            axis=0,
        )

        distances[iteration] = (
            np.mean(projection_distances_p) ** (1.0 / order)
        )

    return distances