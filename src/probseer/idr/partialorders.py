import numpy as np
import pandas as pd  # type: ignore
from scipy.stats import rankdata  # type: ignore


def comp_order(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the componentwise order of the input data.

    Args:
        X (pd.DataFrame): Input data (n_samples, n_features)

    Returns:
        paths: List of tuples representing the componentwise order. $$(i, j)$$ means $$X_i \preceq X_j$$.
        col_order: Componentwise order of the input data. (n_samples, n_features)
        tr_paths: Transitive reduction of the paths.
    """ ""
    n_samples, n_features = X.shape

    col_order = np.zeros((n_samples, n_features), dtype=int)
    ranks = np.zeros((n_samples, n_features), dtype=int)
    for j in range(n_features):
        col_order[:, j] = np.argsort(X[:, j])
        ranks[:, j] = rankdata(X[:, j], method="max").astype(int)

    paths_list = []

    for k in range(n_samples):
        non_zeros = np.zeros(n_samples, dtype=bool)

        # Process the first column
        non_zeros[col_order[: ranks[k, 0], 0]] = True

        # Process the remaining columns
        for j in range(1, n_features):
            if ranks[k, j] < n_samples:
                non_zeros[col_order[ranks[k, j] :, j]] = False

        for m in np.where(non_zeros)[0]:
            paths_list.append(np.array([m, k]))

    paths = np.stack(paths_list, axis=0)
    tr_paths = trans_reduction(paths, n_samples)
    return paths, col_order, tr_paths


def trans_reduction(paths, n):
    """Transitive reduction of the paths.
    This function computes the transitive reduction of the path matrix of a directed acyclic
    graph.

    Args:
        paths: List of tuples representing the paths.
        n: Number of samples.
    Returns:
        List of tuples representing the transitive reduction.
    """
    edges = np.zeros((n, n), dtype=bool)
    for i in range(paths.shape[0]):
        edges[paths[i, 0], paths[i, 1]] = True
    np.fill_diagonal(edges, False)

    for k in range(n):
        edges[np.outer(edges[:, k], edges[k, :])] = False

    return np.argwhere(edges)


def neighboring_points(
    x: np.ndarray | pd.DataFrame,
    X: np.ndarray | pd.DataFrame,
    X_paths: np.ndarray,
    X_col_order: np.ndarray,
):
    """Find the neighboring points of x in X based on the order.

    Args:
        x: New data point (n_samples_x, n_features)
        X: Original data (n_samples, n_features)
        paths_X: List of tuples representing the componentwise order. $$(i, j)$$ means $$X_i \preceq X_j$$. First output of comp_order.
        col_order_X: Componentwise order of  X. (n_samples, n_features), second output of comp_order.

    Returns:
        list of indices of the smaller neighbor points within in X.
        list of indices of the greater neighbor points within in X.
    """
    assert x.shape[1] == X.shape[1], "x and X must have the same number of features."
    # if X is DataFrame, convert to numpy array
    if isinstance(x, pd.DataFrame):
        x = x.to_numpy()
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()
    n_new, k = x.shape
    n = X.shape[0]
    ranks_greater = np.zeros((n_new, k), dtype=int)
    ranks_smaller = np.zeros((n_new, k), dtype=int)

    for j in range(k):
        sorted_col = X[X_col_order[:, j], j]
        ranks_greater[:, j] = np.searchsorted(sorted_col, x[:, j], side="right")
        ranks_smaller[:, j] = np.searchsorted(sorted_col, x[:, j], side="left")

    x_geq_X = np.full((n, n_new), False)
    x_leq_X = np.full((n, n_new), True)

    for i in range(n_new):
        if ranks_greater[i, 0] > 0:
            x_geq_X[X_col_order[: ranks_greater[i, 0], 0], i] = True
        if ranks_smaller[i, 0] > 0:
            x_leq_X[X_col_order[: ranks_smaller[i, 0], 0], i] = False
        for j in range(1, k):
            if ranks_greater[i, j] < n:
                x_geq_X[X_col_order[ranks_greater[i, j] :, j], i] = False
            if ranks_smaller[i, j] > 0:
                x_leq_X[X_col_order[: ranks_smaller[i, j], j], i] = False

    paths = np.zeros((n, n), dtype=bool)
    paths[X_paths[:, 0], X_paths[:, 1]] = True
    np.fill_diagonal(paths, False)

    mask = np.any(x_geq_X | x_leq_X, axis=1)
    for k in np.where(mask)[0]:
        x_leq_indices = np.where(x_leq_X[k, :])[0]
        x_leq_X[paths[k, :], :][:, x_leq_indices] = False
        x_geq_indices = np.where(x_geq_X[k, :])[0]
        x_geq_X[:, x_geq_indices] &= ~paths[:, [k]]

    predecessors = [list(np.where(x_geq_X[:, i])[0]) for i in range(n_new)]  # smaller in X
    successors = [list(np.where(x_leq_X[:, i])[0]) for i in range(n_new)]  # greater in X
    return predecessors, successors
