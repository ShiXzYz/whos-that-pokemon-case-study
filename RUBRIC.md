# Rubric: Name That Shadow

**Case study:** Who's That Pokémon? Shape vs. Color in Image Recognition · **Repo:** <https://github.com/ShiXzYz/whos-that-pokemon-case-study>

## Why am I doing this?

Hollow Pixel wants to know whether an AI rival can name a Pokémon from its **black silhouette alone**, and whether shape or color carries more of the information an image-recognition model needs. Along the way you will practice four skills every data scientist uses: **(1)** comparing a model against a simple baseline, **(2)** transfer learning with a pretrained convolutional neural network (CNN), **(3)** honest evaluation on a held-out test set with a significance test, and **(4)** explaining *why* a model behaves the way it does.

## What am I going to do?

Work through `SCRIPTS/00` to `05` in order (or follow `SCRIPTS/starter_notebook.ipynb`). Fill in the five marked **TODOs** in `03_train_cnn.py` (3) and `04_evaluate.py` (2). Then write a recommendation to Hollow Pixel's CEO. The data is split **by art style**: train on 12 old game styles (Gen I–IV), tune on Black/White (validation), and test **once** on Pokémon HOME 3D renders.

## Tips for Success

- **Guess first.** Before you train anything, write down whether you think color or silhouette will win on the test style. Compare your guess with the results at the end.
- **Smoke-test first.** Run `03_train_cnn.py --max-epochs 2` to catch bugs in a minute instead of waiting for a full run.
- **Treat the test set like a final exam.** Make every decision using validation results, then run `04_evaluate.py`. If you tune again after seeing test results, say so in your report.
- **Plain language wins.** The CEO is smart but not technical. Every number needs a "so what".
- **Ask for help.** Read `SUPPLEMENTAL_MATERIALS/glossary.md`, talk to classmates, and come to office hours.

## How will I know I have succeeded?

You meet expectations when you satisfy every row below. Stretch goals are optional.

| Spec Category | Spec Details |
|---|---|
| **Formatting** | Submit **one PDF**: either a memo (at most 2 pages, 11–12 pt font) or slides (5–7), plus a link to your GitHub repo or notebook with your completed code. Use these sections: **Bottom Line · Data & Methods · Results · Interpretation · Recommendation & Limitations**. Cite your sources. |
| **1. Data & EDA** | Run `00_build_dataset.py` and confirm **2,265** images: 1,812 train / 151 val / 151 test / 151 excluded. Run `01_eda.py`. In your report, explain **in 2–3 sentences why the split is by art style rather than random**, and what that means for how your results generalize. Include **one EDA observation** in words (do **not** include images of Pokémon artwork in anything you post publicly). |
| **2. Baseline** | Run `02_knn_baseline.py`. Report k-NN **top-1 and top-5 accuracy** for color and for silhouettes, next to the random-guess rate (1/151 ≈ 0.7%). In one sentence, explain what k-NN does and why a baseline matters. |
| **3. CNN training** | Complete **TODOs 1–3** in `03_train_cnn.py` (DataLoader, training step, early stopping). Train **both** a color and a silhouette model with **identical settings**. Include **one training-curve figure** (`OUTPUT/figures/training_curves_*.png`) and report each model's best epoch and validation accuracy. In 1–2 sentences, explain what transfer learning is and why you start from ImageNet weights. |
| **4. Test evaluation** | Complete **TODOs A–B** in `04_evaluate.py`. Run it **once** on your final models. Present **one table** with top-1 and top-5 for all four models plus random guess, and state **PASS or FAIL on the launch goal**: silhouette CNN top-1 ≥ **70%** *and* significantly better than k-NN silhouette (exact **McNemar** test, p < 0.05). Report the McNemar p-value for **CNN color vs. CNN silhouette**, and explain in plain words what the discordant counts (`a_right_b_wrong`, `a_wrong_b_right`) mean. |
| **5. Interpretation** | Using `top_mistakes_*.csv` and `disagreements_color_vs_silhouette.csv`, discuss **at least two specific mistakes** and whether they make sense (would *you* confuse those two shadows?). Run `05_gradcam.py` and include **one Grad-CAM figure** (silhouette version) with 2–3 sentences on what the model attends to. **Connect to the readings:** the anime's "Who's That Pokémon?" segment bets that fans can name a Pokémon from its outline alone. Can your model? Use CNN Explainer to explain which layers could pick up outline shape. |
| **6. Recommendation (deliverable)** | Submit **either** a memo of at most 2 pages **or** a 5-minute slide deck (5–7 slides) addressed to Hollow Pixel's CEO. It must contain: **(a)** the bottom line in the first two sentences (ship / don't ship / ship with conditions); **(b)** what you did, in plain language; **(c)** your results table and one figure; **(d)** shape vs. color, in your own words; **(e)** at least **two limitations** (for example, the test set has one image per Pokémon, there is one art style, and one training seed); **(f)** one next step. Revisit your "guess first" prediction, and add one sentence on something new you learned. |
| **7. Code & reproducibility** | Your scripts or notebook run top to bottom without errors. Keep the fixed random seed (4002). Do **not** commit Pokémon images, `DATA/images/`, `DATA/raw/`, or model weights (`.gitignore` already handles this). If you change any setting, state it in your report and apply it to both models. |
| **8. Stretch goals (optional)** | Pick any: **(a)** a different pretrained architecture (for example, `resnet50` or `efficientnet_b0` in `cnn_utils.build_model`); **(b)** train without Gen I sprites (`--exclude-gen1`) and compare on validation; **(c)** a different learning rate, chosen on validation for both modes; **(d)** stronger or different data augmentation; **(e)** 95% bootstrap confidence intervals (already printed by `04`) and what they say about the gap; **(f)** a "hybrid" model that sees color *and* outline. |

## Submission checklist

- [ ] Report or slide deck (PDF), addressed to the CEO, covering rows 1–6
- [ ] Completed `03_train_cnn.py` and `04_evaluate.py` (or notebook) that run end to end
- [ ] Figures: one training curve, `accuracy_comparison.png`, one silhouette Grad-CAM
- [ ] Tables: `results_summary.csv`, `mcnemar_tests.csv`, `goal_check.csv`
- [ ] References for any source you cite (at minimum, the two supplemental readings)
