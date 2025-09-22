
import argparse, numpy as np
from data import make_spiral
from model import MLP

def accuracy(yhat, y):
    yhat_bin = (yhat >= 0.5).astype(int)
    return (yhat_bin == y).mean()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_path", type=str)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ( (Xtr, ytr), (Xval, yval), (Xte, yte), _ ) = make_spiral(seed=args.seed)
    model = MLP.load(args.model_path)
    yhat_te = model.predict_proba(Xte)
    acc = accuracy(yhat_te, yte)
    print(f"Test accuracy: {acc*100:.2f}%")

if __name__ == "__main__":
    main()
