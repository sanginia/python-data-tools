"""

Dataset: Wallhack1.8k  (https://zenodo.org/records/13950918)
Uses the line-of-sight (LOS) recordings: one room, transmitter and receiver inside it, recorded either empty or with a person walking.
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 100                 # packets per second
WINDOW = 400             # 4 seconds per example
STEP = 200               # a new window every 2 seconds
SUBCARRIERS = list(range(6, 32)) + list(range(33, 59))   # the 52 useful ones
FEATURES = ["std_mean", "std_max", "cv_mean", "diff_mean"]
EMPTY_C, OCC_C = "#4C72B0", "#DD8452"


# LOAD
def load_amplitude(path):
    """One CSV -> array (n_packets, 52) of CSI amplitudes."""
    df = pd.read_csv(path)
    col = next((c for c in df.columns if str(c).strip().lower() == "data"), None)
    if col is None:
        col = next(c for c in df.columns if str(df[c].iloc[0]).strip().startswith("["))
    rows = [np.array(re.findall(r"-?\d+", str(s)), dtype=float) for s in df[col]]
    n = Counter(len(r) for r in rows).most_common(1)[0][0]      # drop damaged packets
    raw = np.stack([r for r in rows if len(r) == n])
    H = raw[:, 1::2] + 1j * raw[:, 0::2]                         # imag, real, imag, real ...
    amp = np.abs(H)
    return amp[:, SUBCARRIERS] if amp.shape[1] > max(SUBCARRIERS) else amp


def load_recordings(root, scenario="LOS"):
    """Returns a list of (name, label, amplitude). label 0 = empty, 1 = occupied."""
    root = Path(root)
    hits = [p for p in [root, *root.glob("*")] if (p / scenario).is_dir()]
    if not hits:
        raise FileNotFoundError(f"No {scenario}/ folder under {root}. Did you unzip the dataset?")
    recs = []
    for csv in sorted((hits[0] / scenario).glob("*/*.csv")):
        m = re.fullmatch(r"(ww|w|b)\d+", csv.stem)
        if not m:
            continue
        label = 0 if m.group(1) == "b" else 1        # b = empty, w/ww = person walking
        amp = load_amplitude(csv)
        name = f"{csv.parent.name}/{csv.stem}"
        recs.append((name, label, amp))
        print(f"  {name:<10} {'empty' if label == 0 else 'occupied':<9} {amp.shape[0]} packets")
    return recs


# FEATURES
def window_features(w):
    """How much does the signal fluctuate in this 4-second window?"""
    std = w.std(axis=0)                                  # per subcarrier
    return [std.mean(),                                  # average fluctuation
            std.max(),                                   # strongest fluctuation
            (std / (w.mean(axis=0) + 1e-9)).mean(),      # fluctuation relative to level
            np.abs(np.diff(w, axis=0)).mean()]           # packet-to-packet change


def make_table(recs, train_frac=0.7, gap=2):
    """One row per window. First 70% of each recording -> train, last 30% -> test
    (split in time, not randomly, so overlapping windows can't leak into the test set)."""
    rows = []
    for name, label, amp in recs:
        starts = list(range(0, len(amp) - WINDOW + 1, STEP))
        cut = int(len(starts) * train_frac)
        for i, s in enumerate(starts):
            if cut <= i < cut + gap:
                continue
            rows.append({"recording": name, "label": label,
                         "split": "train" if i < cut else "test",
                         **dict(zip(FEATURES, window_features(amp[s:s + WINDOW])))})
    return pd.DataFrame(rows)


# MODELS
class Threshold:
    # If average fluctuation > T, someone is there.  
    # T is learned from training data.
    def fit(self, X, y):
        x = X[:, 0]
        cands = np.quantile(x, np.linspace(0.01, 0.99, 199))
        self.t = max(cands, key=lambda t: balanced_accuracy_score(y, x > t))
        return self

    def predict(self, X):
        return (X[:, 0] > self.t).astype(int)


MODELS = {
    "threshold": Threshold(),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=0),
}


# PLOTS
def plot_heatmaps(recs, out, seconds=30):
    pick = {}
    for name, label, amp in recs:
        kind = "empty" if label == 0 else ("walking" if "/w" in name and "/ww" not in name else None)
        if kind and kind not in pick:
            pick[kind] = (name, amp[: seconds * FS])
    vmin, vmax = np.percentile(np.concatenate([a for _, a in pick.values()]), [1, 99])
    fig, axes = plt.subplots(1, len(pick), figsize=(6 * len(pick), 4), sharey=True)
    for ax, (kind, (name, a)) in zip(np.atleast_1d(axes), pick.items()):
        im = ax.imshow(a.T, aspect="auto", origin="lower", vmin=vmin, vmax=vmax,
                       extent=[0, len(a) / FS, 0, a.shape[1]])
        ax.set_title(f"{kind} ({name})")
        ax.set_xlabel("time (s)")
    np.atleast_1d(axes)[0].set_ylabel("subcarrier")
    fig.colorbar(im, ax=axes, label="CSI amplitude", shrink=0.8)
    fig.savefig(out / "1_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_timeseries(recs, out, sub=20, seconds=30):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    done = set()
    for name, label, amp in recs:
        if label not in done:
            a = amp[: seconds * FS, sub]
            ax.plot(np.arange(len(a)) / FS, a, lw=0.8, color=[EMPTY_C, OCC_C][label],
                    label=["empty", "occupied"][label])
            done.add(label)
    ax.set_xlabel("time (s)"); ax.set_ylabel(f"amplitude (subcarrier {sub})")
    ax.legend(frameon=False)
    fig.savefig(out / "2_timeseries.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_histogram(df, out):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.histogram_bin_edges(df.std_mean, bins=40)
    for lab, color, name in [(0, EMPTY_C, "empty"), (1, OCC_C, "occupied")]:
        ax.hist(df[df.label == lab].std_mean, bins=bins, alpha=0.6, color=color,
                density=True, label=name)
    ax.set_xlabel("average signal fluctuation per 4 s window (std_mean)")
    ax.set_ylabel("density"); ax.legend(frameon=False)
    fig.savefig(out / "3_histogram.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_confusion(y, pred, title, out):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=[0, 1]),
                           display_labels=["empty", "occupied"]).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.savefig(out / "4_confusion.png", dpi=150, bbox_inches="tight"); plt.close(fig)


# MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wallhack1.8k")
    ap.add_argument("--out", default="results")
    ap.add_argument("--inspect", help="print what one CSV looks like and exit")
    args = ap.parse_args()

    if args.inspect:
        df = pd.read_csv(args.inspect)
        print("columns:", list(df.columns), "| packets:", len(df))
        col = "data" if "data" in df.columns else df.columns[-1]
        print(f"first row of '{col}':", str(df[col].iloc[0])[:120], "...")
        print("amplitude array shape:", load_amplitude(args.inspect).shape)
        return

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print("Loading...")
    recs = load_recordings(args.data)

    df = make_table(recs)
    print(f"\n{len(df)} windows: {(df.label == 0).sum()} empty, {(df.label == 1).sum()} occupied")
    print(df.groupby("label")[FEATURES].mean().rename(index={0: "empty", 1: "occupied"}).round(3))

    plot_heatmaps(recs, out); plot_timeseries(recs, out); plot_histogram(df, out)

    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, ytr = tr[FEATURES].to_numpy(), tr.label.to_numpy()
    Xte, yte = te[FEATURES].to_numpy(), te.label.to_numpy()

    print("\nResults on held-out test windows (balanced accuracy: 0.5 = guessing, 1.0 = perfect)")
    best = None
    for name, model in MODELS.items():
        pred = model.fit(Xtr, ytr).predict(Xte)
        acc = balanced_accuracy_score(yte, pred)
        empty_ok = (pred[yte == 0] == 0).mean(); occ_ok = (pred[yte == 1] == 1).mean()
        print(f"  {name:<20} {acc:.3f}   (empty correct {empty_ok:.0%}, occupied correct {occ_ok:.0%})")
        if best is None or acc > best[0]:
            best = (acc, name, pred)
    print(f"  learned threshold: std_mean > {MODELS['threshold'].t:.3f} means 'someone is there'")

    plot_confusion(yte, best[2], best[1], out)
    print(f"\nFigures saved in {out.resolve()}")


if __name__ == "__main__":
    main()