"""
03_train_cnn.py - Fine-tune a pretrained ResNet-18 on color OR silhouette images
Case study: "Who's That Pokémon?" (Hollow Pixel / Name That Shadow)

*** STARTER CODE: fill in the three TODO blocks marked below. ***
Search this file for "TODO" to find them. Each one has hints. Until a TODO is
filled in, the script stops with a message telling you which one is missing.

What this script does
    1. Loads the TRAIN images (12 old game styles) and the VALIDATION images
       (Black/White style). The TEST images (Pokémon HOME) are never loaded here.
    2. Starts from ResNet-18 already trained on ImageNet (1.2 million everyday
       photos) and swaps its last layer for a new 151-way layer, one output
       per Pokémon. This is "transfer learning".
    3. Trains for up to MAX_EPOCHS passes over the training set. After every
       epoch it checks validation accuracy and keeps the best weights.
       If validation accuracy stops improving for PATIENCE epochs in a row, it
       stops early ("early stopping").
    4. Saves the best model to MODEL/cnn_<mode>_best.pt and a per-epoch log to
       OUTPUT/tables/training_history_<mode>.csv, then plots the learning curve.

Run (from the repo root):
    python SCRIPTS/03_train_cnn.py --mode silhouette
    python SCRIPTS/03_train_cnn.py --mode color
Quick smoke test while you're debugging (2 epochs, ~1 min on GPU):
    python SCRIPTS/03_train_cnn.py --mode silhouette --max-epochs 2

Runtime: ~2-5 min per mode on a GPU (Colab T4, Apple M-series); 30-60 min on CPU.

IMPORTANT: use the SAME settings for color and silhouette. If you change a
hyperparameter, change it for both, or your comparison is not fair.
"""

import argparse
import time

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from cnn_utils import (FIGURES, GEN1_STYLES, MODELS, ROOT, SEED, TABLES,
                       ImageTensorDataset, build_model, describe_device,
                       get_device, load_images, load_manifest, predict_logits,
                       set_seed, to_model_input)

# ---------------------------------------------------------------------------
# Hyperparameters ("knobs" you choose before training). Same for both modes.
# ---------------------------------------------------------------------------
LEARNING_RATE = 3e-4   # how big a step the optimizer takes each update
BATCH_SIZE = 32        # images per update step
WEIGHT_DECAY = 1e-4    # small penalty on large weights (helps generalization)
MAX_EPOCHS = 30        # upper limit on passes over the training set
PATIENCE = 5           # stop after this many epochs with no val improvement


def val_accuracy(model, images, labels, device):
    """Top-1 accuracy and average loss on the validation set (provided)."""
    logits = predict_logits(model, images, device)          # scores, shape (N, 151)
    top1 = (logits.argmax(dim=1) == labels).float().mean().item()
    loss = nn.functional.cross_entropy(logits, labels).item()
    return top1, loss


def todo(n, msg):
    raise NotImplementedError(f"\n\n  TODO {n} in SCRIPTS/03_train_cnn.py is not filled in yet.\n"
                              f"  Hint: {msg}\n")


def train(mode, exclude_gen1, max_epochs, patience):
    device = get_device()
    print(f"Device: {describe_device(device)}   (torch {torch.__version__})")

    # ----- Data: train + validation only. HOME (test) is never loaded here. -----
    df = load_manifest()
    train_df = df[df["split"] == "train"]
    if exclude_gen1:                                        # stretch-goal option
        train_df = train_df[~train_df["source_style"].isin(GEN1_STYLES)]
    val_df = df[df["split"] == "val"]
    x_train = load_images(train_df, mode)                   # uint8, (N, C, 224, 224)
    y_train = torch.tensor(train_df["label"].to_numpy())    # 0..150
    x_val = load_images(val_df, mode)
    y_val = torch.tensor(val_df["label"].to_numpy())
    print(f"{mode}: {len(y_train)} training images, {len(y_val)} validation images")

    # ----- Model, loss, optimizer -----
    set_seed(SEED)                                          # same start every run
    model = build_model(pretrained=True).to(device)         # ImageNet ResNet-18, new 151-way head
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)

    # =======================================================================
    # TODO 1: Build the training DataLoader.
    # A DataLoader hands the training images to the model in shuffled
    # mini-batches. Steps:
    #   a) Wrap the training data in ImageTensorDataset(x_train, y_train, augment=True).
    #      augment=True randomly rotates/shifts/scales each image a little every
    #      epoch, so the model can't just memorize exact pixels.
    #   b) Pass it to torch.utils.data.DataLoader with batch_size=BATCH_SIZE,
    #      shuffle=True, and generator=torch.Generator().manual_seed(SEED)
    #      (the generator makes the shuffling reproducible).
    # Why augment training data but NOT validation data?
    # =======================================================================
    loader = None  # <- replace with your DataLoader
    if loader is None:
        todo(1, "loader = torch.utils.data.DataLoader(ImageTensorDataset(...), ...)")

    best_acc, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    history = []
    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()                                       # turn on training behavior
        total_loss, total_correct, n_seen = 0.0, 0, 0

        for xb, yb in loader:
            xb = to_model_input(xb).to(device)              # scale + normalize, move to GPU
            yb = yb.to(device)

            # ===============================================================
            # TODO 2: One training step on this mini-batch. In order:
            #   1. clear old gradients:         optimizer.zero_grad()
            #   2. forward pass (get scores):    outputs = model(xb)
            #   3. measure how wrong they are:   loss = loss_fn(outputs, yb)
            #   4. backpropagate:                loss.backward()
            #   5. nudge the weights:            optimizer.step()
            # Keep the variable names `outputs` and `loss`; the lines below use them.
            # ===============================================================
            outputs, loss = None, None  # <- replace with your 5 lines
            if loss is None:
                todo(2, "zero_grad -> forward -> loss -> backward -> step")

            total_loss += loss.item() * len(yb)
            total_correct += (outputs.argmax(dim=1) == yb).sum().item()
            n_seen += len(yb)

        train_loss, train_acc = total_loss / n_seen, total_correct / n_seen
        val_acc, val_loss = val_accuracy(model, x_val, y_val, device)
        history.append({"mode": mode, "epoch": epoch, "train_loss": train_loss,
                        "train_top1": train_acc, "val_loss": val_loss, "val_top1": val_acc})
        print(f"  epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} "
              f"| val loss {val_loss:.3f} acc {val_acc:.3f}")

        # ===================================================================
        # TODO 3: Early stopping. After each epoch:
        #   - If val_acc is HIGHER than best_acc: update best_acc and best_epoch,
        #     reset bad_epochs to 0, and save a copy of the weights:
        #         best_state = {k: v.detach().cpu().clone()
        #                       for k, v in model.state_dict().items()}
        #   - Otherwise: add 1 to bad_epochs, and if bad_epochs >= patience,
        #     print a message and `break` out of the epoch loop.
        # Why pick the epoch using VALIDATION accuracy, and never test accuracy?
        # ===================================================================
        raise NotImplementedError(
            "\n\n  TODO 3 in SCRIPTS/03_train_cnn.py is not filled in yet.\n"
            "  Hint: compare val_acc to best_acc; save weights or count a bad epoch.\n"
            "  (Delete this raise statement once your code is in place.)\n")

    minutes = (time.time() - t_start) / 60
    print(f"Best epoch {best_epoch}: val top-1 {best_acc:.4f}  ({minutes:.1f} min)")

    # ----- Save the best weights + a log of every epoch (provided) -----
    MODELS.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "mode": mode, "exclude_gen1": exclude_gen1,
                "lr": LEARNING_RATE, "best_epoch": best_epoch, "val_top1": best_acc,
                "seed": SEED}, MODELS / f"cnn_{mode}_best.pt")
    hist = pd.DataFrame(history)
    hist.to_csv(TABLES / f"training_history_{mode}.csv", index=False)
    plot_history(hist, mode, best_epoch)
    print(f"Saved MODEL/cnn_{mode}_best.pt and OUTPUT/tables/training_history_{mode}.csv")


def plot_history(hist, mode, best_epoch):
    """Learning curves: loss and accuracy per epoch (provided)."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
    for ax, metric, label in [(a1, "loss", "Loss (lower = better)"),
                              (a2, "top1", "Top-1 accuracy")]:
        ax.plot(hist["epoch"], hist[f"train_{metric}"], marker="o", ms=3, label="train")
        ax.plot(hist["epoch"], hist[f"val_{metric}"], marker="o", ms=3, label="validation")
        ax.axvline(best_epoch, color="gray", ls="--", lw=0.8, label="best epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    a1.legend()
    fig.suptitle(f"Training curves: {mode} CNN")
    fig.tight_layout()
    fig.savefig(FIGURES / f"training_curves_{mode}.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Fine-tune ResNet-18 on color or silhouette images.")
    p.add_argument("--mode", choices=["color", "silhouette"], required=True)
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--exclude-gen1", action="store_true",
                   help="(stretch goal) drop the three Gen I styles from training")
    args = p.parse_args()
    train(args.mode, args.exclude_gen1, args.max_epochs, args.patience)


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as e:   # an unfinished TODO: show the hint, skip the traceback
        print(f"\nSTOPPED: {str(e).strip()}\nFill in that TODO, save the file, and run this step again.")
        raise SystemExit(1)
