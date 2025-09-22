
import numpy as np

class MLP:
    def __init__(self, layer_sizes, l2=1e-4, seed=0):
        """
        layer_sizes: list like [input_dim, h1, h2, ..., output_dim]
        """
        self.layer_sizes = layer_sizes
        self.L = len(layer_sizes) - 1
        self.l2 = l2
        rng = np.random.default_rng(seed)
        self.params = {}
        for l in range(1, self.L + 1):
            in_dim, out_dim = layer_sizes[l-1], layer_sizes[l]
            w = rng.standard_normal((in_dim, out_dim)) * np.sqrt(1.0 / in_dim)
            b = np.zeros((1, out_dim))
            self.params[f"W{l}"] = w
            self.params[f"b{l}"] = b

    @staticmethod
    def tanh(z): return np.tanh(z)

    @staticmethod
    def tanh_backward(dA, Z):
        t = np.tanh(Z)
        return dA * (1 - t**2)

    @staticmethod
    def sigmoid(z): return 1.0/(1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_backward(dA, Z):
        s = 1.0/(1.0 + np.exp(-Z))
        return dA * s * (1 - s)

    def forward(self, X):
        """
        Returns caches needed for backprop.
        """
        A = X
        caches = {"A0": A}
        for l in range(1, self.L + 1):
            W, b = self.params[f"W{l}"], self.params[f"b{l}"]
            Z = A @ W + b
            if l < self.L:
                A = self.tanh(Z)
            else:
                A = self.sigmoid(Z)
            caches[f"Z{l}"] = Z
            caches[f"A{l}"] = A
        return A, caches

    def compute_loss(self, y_hat, y_true, m):
        # Binary cross entropy + L2
        eps = 1e-12
        y_hat = np.clip(y_hat, eps, 1 - eps)
        bce = -np.mean(y_true * np.log(y_hat) + (1 - y_true) * np.log(1 - y_hat))
        l2_term = 0.0
        for l in range(1, self.L + 1):
            W = self.params[f"W{l}"]
            l2_term += 0.5 * self.l2 * np.sum(W*W)
        return bce + l2_term / m

    def backward(self, caches, y_true):
        grads = {}
        m = y_true.shape[0]
        # dA at output using BCE derivative with sigmoid
        A_L = caches[f"A{self.L}"]
        dA = (A_L - y_true) / m  # derivative of BCE wrt logits with sigmoid simplified incorporated
        for l in reversed(range(1, self.L + 1)):
            A_prev = caches[f"A{l-1}"]
            Z = caches[f"Z{l}"]
            if l == self.L:
                dZ = dA  # already accounts for sigmoid+BCE combo
            else:
                dZ = self.tanh_backward(dA, Z)
            dW = A_prev.T @ dZ + self.l2 * self.params[f"W{l}"] / m
            db = np.sum(dZ, axis=0, keepdims=True)
            dA = dZ @ self.params[f"W{l}"].T
            grads[f"dW{l}"] = dW
            grads[f"db{l}"] = db
        return grads

    def update(self, grads, lr):
        for l in range(1, self.L + 1):
            self.params[f"W{l}"] -= lr * grads[f"dW{l}"]
            self.params[f"b{l}"] -= lr * grads[f"db{l}"]

    def fit(self, X, y, X_val=None, y_val=None, epochs=300, batch_size=64, lr=0.03, patience=30, verbose=True):
        best = {"loss": np.inf, "params": None, "epoch": -1}
        m = X.shape[0]
        rng = np.random.default_rng(123)
        for epoch in range(1, epochs + 1):
            idx = rng.permutation(m)
            X, y = X[idx], y[idx]
            # mini-batch training
            for start in range(0, m, batch_size):
                end = start + batch_size
                Xb, yb = X[start:end], y[start:end]
                y_hat, caches = self.forward(Xb)
                grads = self.backward(caches, yb)
                self.update(grads, lr)

            # end of epoch: compute train/val loss
            y_hat_train, _ = self.forward(X)
            train_loss = self.compute_loss(y_hat_train, y, m)
            val_loss = None
            if X_val is not None:
                y_hat_val, _ = self.forward(X_val)
                val_loss = self.compute_loss(y_hat_val, y_val, X_val.shape[0])
                if val_loss < best["loss"]:
                    best = {"loss": float(val_loss), "params": {k: v.copy() for k, v in self.params.items()}, "epoch": epoch}

            if verbose and (epoch % 20 == 0 or epoch == 1):
                if val_loss is not None:
                    print(f"Epoch {epoch:4d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
                else:
                    print(f"Epoch {epoch:4d} | train_loss={train_loss:.4f}")

            # Early stopping
            if val_loss is not None and epoch - best["epoch"] >= patience and best["epoch"] != -1:
                if verbose:
                    print(f"Early stopping at epoch {epoch}. Best val_loss={best['loss']:.4f} at epoch {best['epoch']}")
                self.params = best["params"]
                break
        return self

    def predict_proba(self, X):
        y_hat, _ = self.forward(X)
        return y_hat

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(np.int32)

    def save(self, path):
        np.savez(path, **self.params, layer_sizes=np.array(self.layer_sizes), l2=np.array([self.l2]))

    @staticmethod
    def load(path):
        data = np.load(path, allow_pickle=True)
        layer_sizes = data["layer_sizes"].tolist()
        l2 = float(data["l2"][0])
        model = MLP(layer_sizes, l2=l2)
        for l in range(1, model.L + 1):
            model.params[f"W{l}"] = data[f"W{l}"]
            model.params[f"b{l}"] = data[f"b{l}"]
        return model
