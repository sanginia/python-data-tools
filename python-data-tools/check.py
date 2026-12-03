"""
Sanity checks for main.py. Run from the same folder:

    python check.py --data data/wallhack1.8k
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from main import FEATURES, MODELS, Threshold, load_recordings, make_table


def fit_predict(name, Xtr, ytr, Xte):
    model = Threshold() if name == "threshold" else clone(MODELS[name])
    return model.fit(Xtr, ytr).predict(Xte), model


def score(y, pred):
    return (f"balanced acc {balanced_accuracy_score(y, pred):.3f} | "
            f"empty correct {(pred[y == 0] == 0).mean():.0%} | "
            f"occupied correct {(pred[y == 1] == 1).mean():.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wallhack1.8k")
    args = ap.parse_args()

    recs = load_recordings(args.data)
    df = make_table(recs)
    df["antenna"] = df.recording.str.split("/").str[0]
    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, ytr = tr[FEATURES].to_numpy(), tr.label.to_numpy()
    Xte, yte = te[FEATURES].to_numpy(), te.label.to_numpy()

    # ------------------------------------------------------------------
    print("\n=== CHECK 1: Do the two antennas behave differently? ===")
    print("If the numbers differ a lot between BQ and PIFA, one shared threshold can't fit both.")
    print(df.groupby(["antenna", "label"])[FEATURES].mean()
            .rename(index={0: "empty", 1: "occupied"}).round(3).to_string())

    # ------------------------------------------------------------------
    print("\n=== CHECK 2: Is the training data different from the test data? ===")
    print("Test windows are the END of each recording. If the person stopped moving or left\n"
          "towards the end, occupied test windows will fluctuate less.")
    print(df.groupby(["label", "split"])["std_mean"].describe()[["mean", "25%", "50%", "75%"]]
            .rename(index={0: "empty", 1: "occupied"}).round(3).to_string())

    # ------------------------------------------------------------------
    print("\n=== CHECK 3: Which test recordings does each model get wrong? ===")
    rows = []
    for name in ["threshold", "logistic regression"]:
        pred, _ = fit_predict(name, Xtr, ytr, Xte)
        t = te.assign(correct=(pred == yte))
        acc = t.groupby("recording")["correct"].mean()
        rows.append(acc.rename(name))
    print((pd.concat(rows, axis=1) * 100).round(0).astype(int).astype(str).add("%").to_string())

    # ------------------------------------------------------------------
    print("\n=== CHECK 4: Shuffled labels (should give ~0.5) ===")
    print("Train on randomly shuffled labels. If accuracy is still high, something is leaking.")
    print("(The threshold model is skipped: it always assumes 'more fluctuation = occupied',\n"
          " so it doesn't learn a direction from the labels and this check doesn't apply.)")
    rng = np.random.default_rng(0)
    for name in ["logistic regression", "random forest"]:
        pred, _ = fit_predict(name, Xtr, rng.permutation(ytr), Xte)
        print(f"  {name:<20} {balanced_accuracy_score(yte, pred):.3f}")

    # ------------------------------------------------------------------
    print("\n=== CHECK 5: Train on one antenna, test on the other ===")
    print("This is the most honest test available: the empty recording in the test set\n"
          "is a DIFFERENT session from the one the model trained on.")
    for a, b in [("BQ", "PIFA"), ("PIFA", "BQ")]:
        A, B = df[df.antenna == a], df[df.antenna == b]
        for name in MODELS:
            pred, _ = fit_predict(name, A[FEATURES].to_numpy(), A.label.to_numpy(), B[FEATURES].to_numpy())
            print(f"  train {a:<4} -> test {b:<4} {name:<20} {score(B.label.to_numpy(), pred)}")

    # ------------------------------------------------------------------
    print("\n=== CHECK 6: Which features does logistic regression rely on? ===")
    print("Bigger |weight| = more important. Positive = pushes towards 'occupied'.")
    _, lr = fit_predict("logistic regression", Xtr, ytr, Xte)
    weights = lr[-1].coef_[0]
    for f, w in sorted(zip(FEATURES, weights), key=lambda x: -abs(x[1])):
        print(f"  {f:<10} {w:+.2f}")

    # ------------------------------------------------------------------
    print("\n=== CHECK 7: Using only one feature at a time ===")
    print("If a single feature gets ~99%, the problem is easy. If only the combination does,\n"
          "look at whether that combination makes physical sense.")
    for i, f in enumerate(FEATURES):
        pred, _ = fit_predict("logistic regression", Xtr[:, [i]], ytr, Xte[:, [i]])
        print(f"  {f:<10} {balanced_accuracy_score(yte, pred):.3f}")


if __name__ == "__main__":
    main()