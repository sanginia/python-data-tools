"""
Follow-up experiments on Wallhack1.8k (line-of-sight recordings only).

Experiment 1  - Hold out ENTIRE recordings for testing.
                5 folds: in fold k, the walking recordings w_k and ww_k (both
                antennas) are test-only, and the model trains on the other 8 per
                antenna. Each antenna has only ONE empty recording (b1), so it is
                cut into 5 consecutive time blocks and fold k tests on block k.
                Every recording ends up in the test set exactly once.

Experiment 2  - Train on one antenna, test on the other, three ways:
                raw          : features straight from the amplitudes
                per-window   : each 4 s window divided by its own average level
                calibrated   : features divided by that antenna's empty-room values
                The first 20 % of each antenna's empty recording is used for
                calibration and is NEVER tested on (in any of the three versions,
                so all three are scored on exactly the same test windows).

    python experiments.py --data data/wallhack1.8k --out results
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from main import FEATURES, MODELS, STEP, WINDOW, load_recordings, make_table, window_features

N_FOLDS = 5          # = number of walking recordings per type (w1..w5)
CAL_FRAC = 0.2       # share of the empty recording used for calibration
MODEL_NAMES = list(MODELS)


# ---------------------------------------------------------------- helpers
class Threshold:
    """'If std_mean > T, someone is there.'
    Improved over main.py: T is placed in the MIDDLE of the gap between the
    classes (main.py put it right at the edge of the occupied values, which
    breaks as soon as a new antenna gives slightly lower numbers)."""
    def fit(self, X, y):
        x = X[:, 0]
        order = np.argsort(x)
        xs, ys = x[order], y[order]
        n0, n1 = (ys == 0).sum(), (ys == 1).sum()
        # cut i = between xs[i-1] and xs[i]; everything from xs[i] up is 'occupied'
        empty_below = np.concatenate([[0], np.cumsum(ys == 0)])
        occ_above = n1 - np.concatenate([[0], np.cumsum(ys == 1)])
        bal = 0.5 * (empty_below / n0 + occ_above / n1)
        best = np.flatnonzero(np.isclose(bal, bal.max()))
        i = best[len(best) // 2]
        lo = xs[i - 1] if i > 0 else xs[0] - 1
        hi = xs[i] if i < len(xs) else xs[-1] + 1
        self.t = (lo + hi) / 2
        return self

    def predict(self, X):
        return (X[:, 0] > self.t).astype(int)


def split_recordings(recs):
    """Turn (name, label, amp) into a list of dicts with antenna/number info."""
    out = []
    for name, label, amp in recs:
        antenna, stem = name.split("/")
        number = int(re.search(r"\d+", stem).group())
        out.append({"recording": name, "antenna": antenna, "label": label,
                    "number": number, "amp": amp})
    return out


def blocks(amp, n):
    """Cut a recording into n consecutive, non-overlapping time blocks."""
    edges = np.linspace(0, len(amp), n + 1).astype(int)
    return [amp[edges[i]:edges[i + 1]] for i in range(n)]


def window_rows(amp, meta, mode="raw"):
    """Features for every 4 s window inside one piece of a recording.
    Windows never cross the edges of the piece, so pieces never share packets."""
    rows = []
    for s in range(0, len(amp) - WINDOW + 1, STEP):
        w = amp[s:s + WINDOW]
        if mode == "per-window":
            w = w / (w.mean() + 1e-9)       # divide by this window's own average level
        rows.append({**meta, **dict(zip(FEATURES, window_features(w)))})
    return rows


def fit_predict(name, train, test):
    model = Threshold() if name == "threshold" else clone(MODELS[name])
    model.fit(train[FEATURES].to_numpy(), train.label.to_numpy())
    return model.predict(test[FEATURES].to_numpy())


def summarise(y, pred):
    return {"balanced_acc": balanced_accuracy_score(y, pred),
            "empty_correct": (pred[y == 0] == 0).mean(),
            "occupied_correct": (pred[y == 1] == 1).mean()}


# ----------------------------------------------------------- experiment 1
def previous_time_split(recs):
    """The original result, recomputed for comparison: first 70 % / last 30 %
    of the SAME recordings."""
    df = make_table(recs)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    res = {m: summarise(te.label.to_numpy(), fit_predict(m, tr, te)) for m in MODEL_NAMES}
    n = df.recording.nunique()
    return res, f"{n} (first 70 % of each)", f"same {n} (last 30 % of each)", len(tr), len(te)


def held_out_recordings(items):
    preds = {m: [] for m in MODEL_NAMES}
    ys, per_fold = [], []
    for k in range(1, N_FOLDS + 1):
        train_rows, test_rows = [], []
        for it in items:
            meta = {"recording": it["recording"], "antenna": it["antenna"], "label": it["label"]}
            if it["label"] == 0:                       # empty: split into time blocks
                for b, piece in enumerate(blocks(it["amp"], N_FOLDS), start=1):
                    (test_rows if b == k else train_rows).extend(window_rows(piece, meta))
            else:                                      # occupied: whole recording
                (test_rows if it["number"] == k else train_rows).extend(window_rows(it["amp"], meta))
        tr, te = pd.DataFrame(train_rows), pd.DataFrame(test_rows)
        y = te.label.to_numpy()
        ys.append(y)
        fold = {"fold": k,
                "test_occupied_recordings": ", ".join(sorted(te[te.label == 1].recording.unique()))}
        for m in MODEL_NAMES:
            p = fit_predict(m, tr, te)
            preds[m].append(p)
            fold[m] = balanced_accuracy_score(y, p)
        per_fold.append(fold)

    y_all = np.concatenate(ys)
    res = {m: summarise(y_all, np.concatenate(preds[m])) for m in MODEL_NAMES}
    n_ant = len({it["antenna"] for it in items})
    n_occ = sum(it["label"] == 1 for it in items) // n_ant
    train_desc = (f"{(n_occ - 2) * n_ant} occupied + {n_ant} empty (4/5 of each) per fold")
    test_desc = (f"{2 * n_ant} unseen occupied + {n_ant} empty (other 1/5) per fold")
    return res, train_desc, test_desc, pd.DataFrame(per_fold)


# ----------------------------------------------------------- experiment 2
def build_antenna_table(items, mode):
    """Window table for all recordings. The first CAL_FRAC of each empty
    recording is tagged part='cal'; everything else part='main'."""
    rows = []
    for it in items:
        meta = {"recording": it["recording"], "antenna": it["antenna"], "label": it["label"]}
        amp = it["amp"]
        if it["label"] == 0:
            cut = int(len(amp) * CAL_FRAC)
            rows += window_rows(amp[:cut], {**meta, "part": "cal"}, mode)
            rows += window_rows(amp[cut:], {**meta, "part": "main"}, mode)
        else:
            rows += window_rows(amp, {**meta, "part": "main"}, mode)
    return pd.DataFrame(rows)


def calibrate(df):
    """Divide every feature by the median of that antenna's calibration windows
    (the empty room). 1.0 then means 'same as this antenna's empty room'."""
    df = df.copy()
    for ant, grp in df.groupby("antenna"):
        baseline = grp[grp.part == "cal"][FEATURES].median()
        df.loc[df.antenna == ant, FEATURES] = grp[FEATURES] / baseline
    return df


def cross_antenna(items):
    raw = build_antenna_table(items, "raw")
    tables = {"raw": raw,
              "per-window normalized": build_antenna_table(items, "per-window"),
              "calibrated (empty room)": calibrate(raw)}
    antennas = sorted(raw.antenna.unique())
    results = []
    for a in antennas:
        for b in antennas:
            if a == b:
                continue
            for method, df in tables.items():
                tr = df[df.antenna == a]                           # all of antenna A
                te = df[(df.antenna == b) & (df.part == "main")]   # antenna B minus its calibration block
                y = te.label.to_numpy()
                row = {"train": a, "test": b, "method": method,
                       "n_train_rec": tr.recording.nunique(), "n_test_rec": te.recording.nunique(),
                       "n_train_win": len(tr), "n_test_win": len(te)}
                for m in MODEL_NAMES:
                    s = summarise(y, fit_predict(m, tr, te))
                    row[m] = s["balanced_acc"]
                    row[f"{m} (empty/occupied correct)"] = f"{s['empty_correct']:.0%} / {s['occupied_correct']:.0%}"
                results.append(row)
    return pd.DataFrame(results)


# ------------------------------------------------------------------ main
def fmt(x):
    return f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/wallhack1.8k")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    print("Loading LOS recordings...")
    recs = load_recordings(args.data)
    items = split_recordings(recs)

    # ---- Experiment 1
    print("\nExperiment 1: previous time split vs. held-out recordings...")
    prev, prev_tr, prev_te, ntr, nte = previous_time_split(recs)
    held, held_tr, held_te, folds = held_out_recordings(items)
    folds.to_csv(out / "exp1_per_fold.csv", index=False)

    # ---- Experiment 2
    print("Experiment 2: cross-antenna with three normalizations...")
    cross = cross_antenna(items)
    cross.to_csv(out / "exp2_cross_antenna.csv", index=False)

    # ---- Table for the email / README
    lines = ["| Experiment | Training recordings | Test recordings | Threshold | Logistic reg. | Random forest |",
             "|---|---|---|---|---|---|"]
    lines.append(f"| Same recordings, split in time (previous) | {prev_tr} | {prev_te} | "
                 + " | ".join(fmt(prev[m]["balanced_acc"]) for m in MODEL_NAMES) + " |")
    lines.append(f"| Whole recordings held out (5 folds) | {held_tr} | {held_te} | "
                 + " | ".join(fmt(held[m]["balanced_acc"]) for m in MODEL_NAMES) + " |")
    for _, r in cross.iterrows():
        lines.append(f"| {r.train} → {r.test}, {r.method} | {r.n_train_rec} ({r.train}) | "
                     f"{r.n_test_rec} ({r.test}; first {CAL_FRAC:.0%} of empty held back) | "
                     + " | ".join(fmt(r[m]) for m in MODEL_NAMES) + " |")
    table = "\n".join(lines)
    note = ("\nBalanced accuracy (0.5 = chance, 1.0 = perfect). LOS recordings only. "
            "Each antenna has 1 empty and 10 occupied recordings (w1–w5, ww1–ww5).\n")
    (out / "accuracy_table.md").write_text(table + "\n" + note)

    print("\n" + "=" * 70 + "\nRESULTS (also saved to " + str(out / "accuracy_table.md") + ")\n" + "=" * 70)
    print(table)
    print(note)

    print("Experiment 1 detail: empty / occupied correct")
    for name, res in [("previous", prev), ("held-out", held)]:
        print(f"  {name:<9} " + "   ".join(
            f"{m}: {res[m]['empty_correct']:.0%} / {res[m]['occupied_correct']:.0%}" for m in MODEL_NAMES))
    print("\nExperiment 1 per fold (balanced accuracy):")
    print(folds.round(3).to_string(index=False))
    print("\nExperiment 2 detail: empty / occupied correct")
    cols = ["train", "test", "method"] + [f"{m} (empty/occupied correct)" for m in MODEL_NAMES]
    print(cross[cols].to_string(index=False))


if __name__ == "__main__":
    main()