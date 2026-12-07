"""
04_evaluate.py - The ONE-TIME test on Pokémon HOME, plus significance tests
Case study: "Who's That Pokémon?" (Hollow Pixel / Name That Shadow)

*** STARTER CODE: fill in TODO A and TODO B below. ***

What this script does
    1. Runs each final CNN (from 03) once on the 151 HOME test images and
       loads the k-NN predictions (from 02).
    2. Computes top-1 and top-5 accuracy for every model    <- TODO A
    3. Runs exact McNemar tests to compare models             <- TODO B
    4. Checks the launch goal: silhouette CNN top-1 >= 70% AND significantly
       better than the k-NN silhouette baseline (p < 0.05).
    5. Adds 95% bootstrap confidence intervals, a bar chart, the most
       confident mistakes, and a list of Pokémon only one CNN got right.

Run (from the repo root), after 02 and both 03 runs:
    python SCRIPTS/04_evaluate.py
Runtime: ~10 s

The test-set rule: the test set is your "final exam". Make every modeling
decision (epochs, learning rate, augmentation...) using validation only, then
run this script. If you go back and tune after seeing test results, your
test accuracy is no longer an honest estimate. Say so in your report if you do.

Outputs (OUTPUT/tables/): results_summary.csv, mcnemar_tests.csv,
    goal_check.csv, test_predictions.csv, top_mistakes_<model>.csv,
    disagreements_color_vs_silhouette.csv
Outputs (OUTPUT/figures/): accuracy_comparison.png
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from statsmodels.stats.contingency_tables import mcnemar

from cnn_utils import (FIGURES, MODELS, N_CLASSES, SEED, TABLES, describe_device,
                       get_device, load_checkpoint, load_images, load_manifest,
                       predict_logits)

GOAL = 0.70        # launch goal for the silhouette CNN's top-1 accuracy
ALPHA = 0.05       # significance level for McNemar tests
N_BOOT = 10_000    # bootstrap resamples for confidence intervals

MODEL_NAMES = ["cnn_color", "cnn_silhouette", "knn_color", "knn_silhouette"]
COMPARISONS = [    # (model A, model B) pairs to test
    ("cnn_silhouette", "knn_silhouette"),   # does the CNN beat the simple baseline?
    ("cnn_color", "knn_color"),
    ("cnn_color", "cnn_silhouette"),        # the big question: color vs shape
]


# ===========================================================================
# TODO A: top-k accuracy
# `top5` is an array of shape (n_images, 5): each row is a model's 5 best
# guesses (Pokédex numbers), best guess first. `y` holds the true Pokédex
# numbers, shape (n_images,).
#   - top-1 accuracy = share of images where the FIRST guess is right
#   - top-5 accuracy = share of images where the right answer is ANYWHERE
#     in the 5 guesses
# Return a float between 0 and 1.
# Hint: top5[:, :k] keeps the first k guesses. Compare it with y[:, None]
# (that adds a column axis so NumPy can compare each row with its own label),
# then use .any(axis=1) and .mean().
# ===========================================================================
def topk_accuracy(y, top5, k):
    raise NotImplementedError("TODO A in SCRIPTS/04_evaluate.py: write topk_accuracy().")


# ===========================================================================
# TODO B: exact McNemar test for two models scored on the SAME test images
# `correct_a` and `correct_b` are boolean arrays: True where that model's
# top-1 guess was right. McNemar ignores images both models got right (or
# both got wrong) and asks: among the images where they DISAGREE, is one
# model right much more often than you'd expect by chance (50/50)?
#   1. Count the 4 cells of a 2x2 table:
#          both right       | A right, B wrong
#          A wrong, B right | both wrong
#      (hint: np.sum(correct_a & ~correct_b) counts "A right, B wrong")
#   2. result = mcnemar(table, exact=True)    # table = [[.., ..], [.., ..]]
#   3. Return the dict below, filled in.
# ===========================================================================
def mcnemar_test(correct_a, correct_b):
    raise NotImplementedError("TODO B in SCRIPTS/04_evaluate.py: write mcnemar_test().")
    return {"both_right": ..., "a_right_b_wrong": ..., "a_wrong_b_right": ...,
            "both_wrong": ..., "p_value": ...}


# ---------------------------------------------------------------------------
# Everything below is provided.
# ---------------------------------------------------------------------------
def cnn_predictions(test, device):
    """Run each final CNN once on HOME. Returns {name: (top5 Pokédex #s, probabilities)}."""
    out = {}
    for mode in ["color", "silhouette"]:
        path = MODELS / f"cnn_{mode}_best.pt"
        if not path.exists():
            sys.exit(f"Missing {path.name}. Run: python SCRIPTS/03_train_cnn.py --mode {mode}")
        model, meta = load_checkpoint(path, device)
        print(f"cnn_{mode}: best epoch {meta['best_epoch']}, val top-1 {meta['val_top1']:.3f}")
        probs = torch.softmax(predict_logits(model, load_images(test, mode), device), 1).numpy()
        top5 = np.argsort(-probs, axis=1)[:, :5] + 1            # class index -> Pokédex #
        out[f"cnn_{mode}"] = (top5, probs)
    return out


def knn_predictions(test):
    """k-NN predictions saved by 02, in the same row order as `test`."""
    path = TABLES / "knn_test_predictions.csv"
    if not path.exists():
        sys.exit("Missing knn_test_predictions.csv. Run: python SCRIPTS/02_knn_baseline.py")
    knn = pd.read_csv(path)
    out = {}
    for model, g in knn.groupby("model"):
        g = g.set_index("image_id").loc[test["image_id"]]
        out[model] = (g[[f"pred_{r}" for r in range(1, 6)]].to_numpy(), None)
    return out


def bootstrap_ci(correct, rng):
    """95% CI for accuracy: resample the 151 test images with replacement 10,000 times."""
    idx = rng.integers(0, len(correct), size=(N_BOOT, len(correct)))
    return np.percentile(correct[idx].mean(axis=1), [2.5, 97.5])


def top_mistakes(test, top5, probs, names, n=10):
    """The model's most confident wrong answers (CNNs only)."""
    y = test["pokedex_id"].to_numpy()
    rows = [{"true": names[t], "predicted": names[p[0]], "confidence": probs[i, p[0] - 1],
             "true_in_top5": t in p}
            for i, (t, p) in enumerate(zip(y, top5)) if p[0] != t]
    return pd.DataFrame(rows).sort_values("confidence", ascending=False).head(n)


def plot_accuracy(summary):
    """Bar chart of top-1 accuracy with 95% CIs, 70% goal line, random-guess line."""
    colors = {"color": "#2a78d6", "silhouette": "#eb6834"}
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for i, (name, r) in enumerate(summary.iterrows()):
        kind = name.split("_")[1]
        ax.bar(i, r["top1"], color=colors[kind], alpha=0.45 if name.startswith("knn") else 1)
        ax.errorbar(i, r["top1"], yerr=[[r["top1"] - r["ci_low"]], [r["ci_high"] - r["top1"]]],
                    color="black", capsize=4)
        ax.text(i, r["ci_high"] + 0.02, f"{100 * r['top1']:.1f}%", ha="center", fontsize=8)
    ax.axhline(GOAL, color="black", ls="--", lw=1, label="70% launch goal")
    ax.axhline(1 / N_CLASSES, color="gray", ls=":", lw=1, label="random guess (0.7%)")
    ax.set_xticks(range(len(summary)), [n.replace("_", "\n") for n in summary.index])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Top-1 accuracy on HOME (test)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Test accuracy by model (error bars = 95% bootstrap CI)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "accuracy_comparison.png", dpi=200)
    plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Device: {describe_device(device)}")

    df = load_manifest()
    test = df[df["split"] == "test"].reset_index(drop=True)   # the 151 HOME images
    names = dict(zip(df["pokedex_id"], df["name"]))
    y = test["pokedex_id"].to_numpy()

    preds = {**cnn_predictions(test, device), **knn_predictions(test)}
    correct = {m: preds[m][0][:, 0] == y for m in MODEL_NAMES}   # top-1 right? per image

    # 1. Accuracy table
    rng = np.random.default_rng(SEED)
    rows = []
    for m in MODEL_NAMES:
        lo, hi = bootstrap_ci(correct[m], rng)
        rows.append({"model": m, "top1": topk_accuracy(y, preds[m][0], 1),
                     "top5": topk_accuracy(y, preds[m][0], 5),
                     "n_correct": int(correct[m].sum()), "ci_low": lo, "ci_high": hi})
    summary = pd.DataFrame(rows).set_index("model")
    summary.to_csv(TABLES / "results_summary.csv")

    # 2. McNemar tests
    tests = pd.DataFrame([{"model_a": a, "model_b": b, **mcnemar_test(correct[a], correct[b])}
                          for a, b in COMPARISONS])
    tests["significant"] = tests["p_value"] < ALPHA
    tests.to_csv(TABLES / "mcnemar_tests.csv", index=False)

    # 3. Launch goal
    sil = summary.loc["cnn_silhouette", "top1"]
    vs_knn = tests.iloc[0]
    beats_knn = bool(vs_knn["significant"] and sil > summary.loc["knn_silhouette", "top1"])
    passed = bool(sil >= GOAL and beats_knn)
    pd.DataFrame([{"criterion": "silhouette CNN top-1 >= 70%", "value": sil, "met": sil >= GOAL},
                  {"criterion": "silhouette CNN beats k-NN silhouette (McNemar p < 0.05)",
                   "value": vs_knn["p_value"], "met": beats_knn},
                  {"criterion": "OVERALL", "value": np.nan, "met": passed}]) \
        .to_csv(TABLES / "goal_check.csv", index=False)

    # 4. Per-image predictions (05_gradcam.py reads this), mistakes, disagreements
    long = [{"model": m, "image_id": test.loc[i, "image_id"], "pokedex_id": y[i],
             "name": names[y[i]], "pred_1": preds[m][0][i, 0],
             "pred_1_name": names[preds[m][0][i, 0]], "correct_top1": bool(correct[m][i])}
            for m in MODEL_NAMES for i in range(len(y))]
    pd.DataFrame(long).to_csv(TABLES / "test_predictions.csv", index=False)
    for m in ["cnn_color", "cnn_silhouette"]:
        top_mistakes(test, *preds[m], names).to_csv(TABLES / f"top_mistakes_{m}.csv", index=False)
    c, s = correct["cnn_color"], correct["cnn_silhouette"]
    dis = test.loc[c != s, ["pokedex_id", "name", "primary_type"]].copy()
    dis["who_was_right"] = np.where(c[c != s], "color only", "silhouette only")
    dis.to_csv(TABLES / "disagreements_color_vs_silhouette.csv", index=False)

    plot_accuracy(summary)

    # 5. Console report
    pd.set_option("display.width", 120)
    print("\n=== HOME test results (n = 151; random guess = 0.7% top-1, 3.3% top-5) ===")
    print(summary.round(3).to_string())
    print("\n=== Exact McNemar tests (two-sided) ===")
    print(tests.to_string(index=False))
    print("\n=== Most confident silhouette-CNN mistakes ===")
    print(pd.read_csv(TABLES / "top_mistakes_cnn_silhouette.csv").head(5).to_string(index=False))
    print("\n" + "=" * 62)
    print(f"LAUNCH GOAL: silhouette CNN top-1 = {100 * sil:.1f}% "
          f"({'>=' if sil >= GOAL else '<'} 70%), vs k-NN p = {vs_knn['p_value']:.3g}")
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    print("=" * 62)


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as e:   # an unfinished TODO: show the hint, skip the traceback
        print(f"\nSTOPPED: {str(e).strip()}\nFill in that TODO, save the file, and run this step again.")
        raise SystemExit(1)
