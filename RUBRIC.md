# Rubric: Name That Shadow

**Case study:** Who's That Pokémon? Shape vs. Color in Image Recognition · **Repo:** <https://github.com/ShiXzYz/whos-that-pokemon-case-study>

## Why am I doing this?

- Hollow Pixel wants to know whether an AI rival can name a Pokémon from its **black silhouette alone**, and whether **shape or color** matters more to an image-recognition model.
- You'll practice four core data science skills:
    - comparing a model against a simple **baseline**
    - **transfer learning** with a pretrained convolutional neural network (CNN)
    - **honest evaluation** on a held-out test set, with a significance test
    - **explaining** *why* a model behaves the way it does

## What am I going to do?

- Work through `SCRIPTS/00` to `05` in order, or follow `SCRIPTS/starter_notebook.ipynb`.
- Fill in the **five TODOs**: three in `03_train_cnn.py` and two in `04_evaluate.py`.
- The data is split **by art style**:
    - Train: 12 old game styles (Gen I–IV)
    - Validate: Black/White
    - Test **once**: Pokémon HOME 3D renders
- Write a recommendation to Hollow Pixel's CEO.

## Tips for Success

- **Guess first.** Before you train anything, write down whether color or silhouette will win.
- **Smoke-test first.** Run `03_train_cnn.py --max-epochs 2` to catch bugs in a minute.
- **Treat the test set like a final exam.** Make every decision on validation, then run `04_evaluate.py`.
- **Plain language wins.** The CEO isn't technical, so every number needs a "so what".
- **Ask for help.** Use `SUPPLEMENTAL_MATERIALS/glossary.md`, your classmates, and office hours.

## How will I know I have succeeded?

You will meet expectations on this case study when you follow the criteria in the rubric below.

<table>
<tr><th>Spec Category</th><th>Spec Details</th></tr>
<tr><td><b>Formatting</b></td><td><ul>
<li><b>Deliverable</b> – one PDF addressed to Hollow Pixel's CEO
  <ul><li>Either a memo (2 pages max, 11–12 pt font) or a slide deck (5–7 slides)</li>
  <li>Sections: Bottom Line · Data &amp; Methods · Results · Interpretation · Recommendation &amp; Limitations</li></ul></li>
<li><b>Code</b> – a link to your GitHub repo or notebook with your completed scripts</li>
<li><b>References</b> – cite every source you use, including both supplemental readings</li>
</ul></td></tr>
<tr><td><b>Data &amp; EDA</b></td><td><ul>
<li><b>Build</b> – run <code>00_build_dataset.py</code>; confirm 2,265 images (1,812 train / 151 val / 151 test / 151 excluded)</li>
<li><b>Explore</b> – run <code>01_eda.py</code>
  <ul><li>In 2–3 sentences, explain why the split is <b>by art style</b> rather than random</li>
  <li>Describe one EDA observation in words. Don't post Pokémon artwork publicly.</li></ul></li>
</ul></td></tr>
<tr><td><b>Baseline</b></td><td><ul>
<li><b>Run</b> – <code>02_knn_baseline.py</code></li>
<li><b>Report</b> – k-NN top-1 and top-5 accuracy for color and silhouette, next to random guessing (1/151 ≈ 0.7%)</li>
<li><b>Explain</b> – in one sentence, what k-NN does and why a baseline matters</li>
</ul></td></tr>
<tr><td><b>CNN Training</b></td><td><ul>
<li><b>Code</b> – complete TODOs 1–3 in <code>03_train_cnn.py</code> (DataLoader, training step, early stopping)</li>
<li><b>Train</b> – a color model and a silhouette model with <b>identical settings</b></li>
<li><b>Report</b>
  <ul><li>One training-curve figure</li>
  <li>Each model's best epoch and validation accuracy</li>
  <li>1–2 sentences on transfer learning, and why you start from ImageNet weights</li></ul></li>
</ul></td></tr>
<tr><td><b>Test Evaluation</b></td><td><ul>
<li><b>Code</b> – complete TODOs A–B in <code>04_evaluate.py</code>, then run it <b>once</b></li>
<li><b>Results table</b> – top-1 and top-5 for all four models, plus random guessing</li>
<li><b>Launch goal</b> – state PASS or FAIL
  <ul><li>Silhouette CNN top-1 ≥ 70%</li>
  <li><i>and</i> significantly better than k-NN silhouette (exact McNemar test, p &lt; 0.05)</li></ul></li>
<li><b>Color vs. shape</b> – report the McNemar p-value for CNN color vs. CNN silhouette, and explain the discordant counts in plain words</li>
</ul></td></tr>
<tr><td><b>Interpretation</b></td><td><ul>
<li><b>Mistakes</b> – discuss at least two specific errors (<code>top_mistakes_*.csv</code>). Would <i>you</i> confuse those shadows?</li>
<li><b>Grad-CAM</b> – run <code>05_gradcam.py</code>; include one silhouette heatmap and 2–3 sentences on what the model focuses on</li>
<li><b>Readings</b>
  <ul><li>NOVA: compare how players' brains learned Pokémon with how your CNN did</li>
  <li>CNN Explainer: which layers could pick up outline shape?</li></ul></li>
</ul></td></tr>
<tr><td><b>Recommendation</b></td><td><ul>
<li><b>Bottom line first</b> – ship, don't ship, or ship with conditions, in the first two sentences</li>
<li><b>Evidence</b> – your results table and one figure</li>
<li><b>Shape vs. color</b> – your answer, in your own words</li>
<li><b>Limitations</b> – at least two (e.g., one test image per Pokémon, one test art style, one training seed)</li>
<li><b>Next step</b> – one concrete idea for the team</li>
<li><b>Reflection</b> – revisit your "guess first" prediction and name one new thing you learned</li>
</ul></td></tr>
<tr><td><b>Code &amp; Reproducibility</b></td><td><ul>
<li><b>Runs cleanly</b> – your scripts or notebook run top to bottom without errors</li>
<li><b>Fair comparison</b> – keep seed 4002; any setting you change applies to both models and goes in your report</li>
<li><b>Copyright</b> – never commit Pokémon images, <code>DATA/images/</code>, <code>DATA/raw/</code>, or model weights</li>
</ul></td></tr>
<tr><td><b>Stretch Goals</b> (optional)</td><td><ul>
<li><b>Architecture</b> – try a different pretrained model (e.g., <code>resnet50</code>)</li>
<li><b>Data</b> – train without Gen I sprites (<code>--exclude-gen1</code>) or with different augmentation</li>
<li><b>Uncertainty</b> – interpret the 95% bootstrap confidence intervals printed by <code>04</code></li>
<li><b>Hybrid</b> – a model that sees both color and outline</li>
</ul></td></tr>
</table>
