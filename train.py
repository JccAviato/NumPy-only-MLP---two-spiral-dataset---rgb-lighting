
import argparse, numpy as np
from data import make_spiral
from model import MLP

def accuracy(yhat, y):
    yhat_bin = (yhat >= 0.5).astype(int)
    return (yhat_bin == y).mean()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, nargs="*", default=[32, 16], help="Hidden layer sizes")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model_out", type=str, default="model.npz")
    args = p.parse_args()

    ( (Xtr, ytr), (Xval, yval), (Xte, yte), _ ) = make_spiral(seed=args.seed)
    layer_sizes = [2] + args.hidden + [1]
    model = MLP(layer_sizes, l2=args.l2, seed=args.seed)
    model.fit(Xtr, ytr, X_val=Xval, y_val=yval, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=40, verbose=True)
    # Evaluate on test
    yhat_te = model.predict_proba(Xte)
    acc = accuracy(yhat_te, yte)
    print(f"Test accuracy: {acc*100:.2f}%")
    model.save(args.model_out)
    print(f"Saved model to {args.model_out}")

if __name__ == "__main__":
    main()
