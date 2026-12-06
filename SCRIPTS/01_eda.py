"""
01_eda.py - Get to know the dataset (exploratory data analysis)
Case study: "Who's That Pokémon?" (Hollow Pixel / Name That Shadow)

Provided. Run it, look at every figure, and answer the questions printed at
the end in your own notes. They feed the "Data" section of your report.

What it makes
    OUTPUT/figures/eda_sample_grid.png   - 4 Pokémon x 5 art styles, color and silhouette
                                           (shows copyrighted artwork: do NOT commit it;
                                           it is already in .gitignore)
    OUTPUT/figures/eda_fill_ratio.png    - how much of each frame the Pokémon fills, by style
    OUTPUT/tables/images_per_split.csv   - image counts per split and style

Run (from the repo root):  python SCRIPTS/01_eda.py      Runtime: ~5 s
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "OUTPUT" / "figures"
TAB = ROOT / "OUTPUT" / "tables"
SPLIT_COLOR = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a", "excluded": "#b9b7b0"}

df = pd.read_csv(ROOT / "DATA" / "manifest.csv")
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
if not (ROOT / df["silhouette_path"].iloc[0]).exists():
    raise SystemExit("Images not found. Run: python SCRIPTS/00_build_dataset.py")

# 1. Counts: how many images per split and per art style?
counts = df.groupby(["split", "source_style"], sort=False).size().rename("n_images")
counts.to_csv(TAB / "images_per_split.csv")
print("Images per split:\n" + df["split"].value_counts().to_string())
print(f"\nPokémon (classes): {df['pokedex_id'].nunique()}, "
      f"art styles: {df['source_style'].nunique()}")

# 2. Sample grid: the same Pokémon across eras, color row + silhouette row
styles = ["red-blue", "crystal", "emerald", "black-white", "home"]   # oldest -> test style
dex = [6, 25, 94, 143]                                              # a few familiar faces
fig, axes = plt.subplots(2 * len(dex), len(styles), figsize=(len(styles) * 1.4, len(dex) * 2.8))
for r, d in enumerate(dex):
    for c, s in enumerate(styles):
        row = df[(df["pokedex_id"] == d) & (df["source_style"] == s)].iloc[0]
        for k, col in enumerate(["color_path", "silhouette_path"]):
            ax = axes[2 * r + k, c]
            ax.imshow(Image.open(ROOT / row[col]), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0 and k == 0:
                ax.set_title(f"{s}\n({row['split']})", fontsize=7)
fig.suptitle("Same Pokémon, different art styles (rightmost column = TEST style)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "eda_sample_grid.png", dpi=150)
plt.close(fig)

# 3. Fill ratio: share of the 224x224 frame covered by the Pokémon, by style
order = list(dict.fromkeys(df["source_style"]))
split_of = df.drop_duplicates("source_style").set_index("source_style")["split"]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.boxplot([df.loc[df["source_style"] == s, "fill_ratio"] for s in order], showfliers=False)
for i, s in enumerate(order, start=1):
    ax.scatter([i], [df.loc[df["source_style"] == s, "fill_ratio"].mean()],
               color=SPLIT_COLOR[split_of[s]], zorder=3, s=25)
ax.set_xticks(range(1, len(order) + 1), order, rotation=60, ha="right", fontsize=7)
ax.set_ylabel("Fill ratio (share of frame)")
ax.set_title("How much of the frame each Pokémon fills (dot = mean; color = split: "
             "blue train, orange val, green test, gray excluded)", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "eda_fill_ratio.png", dpi=150)
plt.close(fig)
print("\nMean fill ratio by split:\n" + df.groupby("split")["fill_ratio"].mean().round(3).to_string())

print(f"\nSaved figures to {FIG.relative_to(ROOT)}/ and counts to {TAB.relative_to(ROOT)}/")
print("""
Questions to answer in your notes:
  1. Why is the data split BY ART STYLE instead of randomly? What would a random
     split let the model "cheat" on?
  2. Look at eda_sample_grid.png. How does HOME (the test style) differ from the
     training sprites? Which differences survive in the silhouette, and which vanish?
  3. Each Pokémon has how many test images? What does that mean for how much one
     mistake moves test accuracy?
  4. Before you train anything: do you predict the color or the silhouette model
     will do better on HOME? Write your guess down now. You'll revisit it.
""")
