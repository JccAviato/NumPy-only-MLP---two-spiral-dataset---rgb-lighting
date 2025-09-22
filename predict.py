
import argparse, numpy as np
from model import MLP

def main():
    p = argparse.ArgumentParser(description="Predict class for 2D points (two-spiral dataset).")
    p.add_argument("model_path", type=str, help="Path to saved model .npz")
    p.add_argument("--xy", type=float, nargs="+", help="Pairs of x y (standardized with training mean/std). e.g., --xy 0.1 -0.3 1.2 0.5")
    args = p.parse_args()

    model = MLP.load(args.model_path)
    if not args.xy or len(args.xy) % 2 != 0:
        raise SystemExit("Provide --xy with an even number of values: x1 y1 x2 y2 ...")
    pts = np.array(args.xy, dtype=np.float64).reshape(-1,2)
    probs = model.predict_proba(pts).ravel()
    preds = (probs >= 0.5).astype(int)
    for (x,y), p, yhat in zip(pts, probs, preds):
        print(f"({x:.3f}, {y:.3f}) -> class1_prob={p:.4f} | predicted={yhat}")

if __name__ == "__main__":
    main()
