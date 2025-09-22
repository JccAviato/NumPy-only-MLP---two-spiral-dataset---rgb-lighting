
import numpy as np

def make_spiral(n_per_class=400, noise=0.2, seed=42):
    """
    Two interleaving spirals in 2D.
    Returns: (X_train,y_train),(X_val,y_val),(X_test,y_test)
    Shapes: X (N,2), y (N,1)
    """
    rng = np.random.default_rng(seed)

    def spiral(n, delta_t, label):
        t = np.linspace(0, 4*np.pi, n) + delta_t
        r = t
        x = r * np.cos(t) + rng.normal(scale=noise, size=n)
        y = r * np.sin(t) + rng.normal(scale=noise, size=n)
        X = np.stack([x, y], axis=1).astype(np.float64)
        ylab = np.full((n,1), label, dtype=np.float64)
        return X, ylab

    X0, y0 = spiral(n_per_class, 0.0, 0.0)
    X1, y1 = spiral(n_per_class, np.pi, 1.0)
    X = np.vstack([X0, X1])
    y = np.vstack([y0, y1])

    # shuffle
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)
    X, y = X[idx], y[idx]

    # train/val/test 70/15/15
    N = X.shape[0]
    n_train = int(0.70 * N)
    n_val   = int(0.15 * N)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:], y[n_train+n_val:]

    # standardize features (fit on train)
    mu = X_train.mean(axis=0, keepdims=True)
    sigma = X_train.std(axis=0, keepdims=True) + 1e-8
    X_train = (X_train - mu) / sigma
    X_val   = (X_val - mu) / sigma
    X_test  = (X_test - mu) / sigma

    stats = {"mean": mu, "std": sigma}
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), stats
