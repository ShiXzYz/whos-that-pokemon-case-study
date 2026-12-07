# Who's That Pokémon? Shape vs. Color in Image Recognition

**A DS 4002 case study.** You're the first data scientist at **Hollow Pixel**, a (fictional) game studio building **Name That Shadow**: a trivia mode where players race an AI rival to name a Pokémon from its black silhouette. Can a neural network recognize a Pokémon from shape alone? Does it need color? And will it still work on an art style it has never seen?

> **Start with [`HOOK.pdf`](HOOK.pdf)** (the one-page mission), then read **[`RUBRIC.pdf`](RUBRIC.pdf)** (what you'll hand in and how it's assessed).

## What you'll do

| Step | Script | What happens | You write code? |
|---|---|---|---|
| 0 | `00_build_dataset.py` | Downloads the sprites and builds 2,265 color + silhouette images | No |
| 1 | `01_eda.py` | Exploratory figures and questions to think about | No |
| 2 | `02_knn_baseline.py` | Simple "most similar picture" baseline (worked example) | No, but read it closely |
| 3 | `03_train_cnn.py` | Fine-tune a pretrained ResNet-18, once on color and once on silhouettes | **Yes: TODOs 1–3** |
| 4 | `04_evaluate.py` | The one-time test on 3D HOME renders, plus McNemar tests | **Yes: TODOs A–B** |
| 5 | `05_gradcam.py` | Heatmaps of what each model "looks at" | No |

Then write your recommendation to the CEO (see the rubric).

**The twist: the data is split by art style.**

| Split | Art styles | Images |
|---|---|---:|
| Train | 12 game styles, Gen I–IV (1996–2010 handheld sprites) | 1,812 |
| Validation | Pokémon Black/White (Gen V) | 151 |
| Test | **Pokémon HOME 3D renders** (used **once**, at the end) | 151 |
| Excluded | Official artwork (too similar to HOME, so it would leak test answers) | 151 |

## Getting started

### Option A: Google Colab (no install, free GPU)

1. Open `SCRIPTS/starter_notebook.ipynb` in Colab (**File → Open notebook → GitHub**, then paste this repo's URL).
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order. To fill in the TODOs, open the script in Colab's file browser (📁 on the left), double-click it to edit, and save with Ctrl/Cmd+S.

Colab deletes files when the session ends, so download your `OUTPUT/` folder before you close the tab.

**No GPU available?** Colab's free GPU time is limited and isn't guaranteed. If you get a "no compute units" message, you have three options:
- Use a CPU runtime (training takes about 30–60 minutes per model).
- Try again later. The free GPU time usually resets within a day.
- Run the notebook on your own computer (Option B). Apple-silicon Macs use their built-in GPU.

### Option B: Your own computer

You need Python 3.10+ and `git`. Run every command **from the repository root**:

```bash
git clone https://github.com/ShiXzYz/whos-that-pokemon-case-study.git
cd whos-that-pokemon-case-study
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r SCRIPTS/requirements.txt

python SCRIPTS/00_build_dataset.py     # ~1-3 min, needs internet (~800 MB download)
python SCRIPTS/01_eda.py
python SCRIPTS/02_knn_baseline.py
python SCRIPTS/03_train_cnn.py --mode silhouette --max-epochs 2   # smoke test after your TODOs
python SCRIPTS/03_train_cnn.py --mode silhouette
python SCRIPTS/03_train_cnn.py --mode color
python SCRIPTS/04_evaluate.py          # run once you're happy with your models
python SCRIPTS/05_gradcam.py
```

The scripts pick the fastest hardware automatically: an NVIDIA GPU (CUDA), then an Apple-silicon GPU (MPS), then the CPU. Training takes about **2–5 minutes per model on a GPU** and 30–60 minutes on a CPU.

## Repository map

```text
whos-that-pokemon-case-study/
├── README.md                  <- you are here
├── HOOK.md / HOOK.pdf         <- one-page mission brief
├── RUBRIC.md / RUBRIC.pdf     <- purpose, task, and criteria for success
├── LICENSE.md                 <- MIT for the code; Pokémon images are NOT included
├── DATA/
│   ├── README.md              <- provenance, copyright note, data dictionary
│   ├── manifest.csv           <- one row per image: label, art style, split, paths
│   └── pokeapi_cache.json     <- Pokédex # -> name and primary type
├── SCRIPTS/
│   ├── 00_build_dataset.py    <- downloads + builds images (provided)
│   ├── 01_eda.py              <- exploratory figures (provided)
│   ├── 02_knn_baseline.py     <- k-NN baseline (worked example)
│   ├── 03_train_cnn.py        <- STARTER: CNN training, TODOs 1-3
│   ├── 04_evaluate.py         <- STARTER: test metrics + McNemar, TODOs A-B
│   ├── 05_gradcam.py          <- Grad-CAM heatmaps (provided)
│   ├── cnn_utils.py           <- shared helpers: model, data loading, device
│   ├── starter_notebook.ipynb <- Colab-friendly walkthrough
│   └── requirements.txt
└── SUPPLEMENTAL_MATERIALS/
    ├── README.md              <- the two readings (explainer + technical article) and extras
    ├── NOVA_explainer.md      <- reading 1: citation + link (PBS copyright, so linked, not copied)
    ├── 2_Technical_CNN_Explainer.pdf <- printed CNN Explainer article (MIT License)
    ├── CNN_Explainer_LICENSE.txt
    └── glossary.md            <- CNN, transfer learning, top-k, McNemar, Grad-CAM... in plain words
```

The scripts create `DATA/images/`, `DATA/raw/`, `MODEL/`, and `OUTPUT/` as you go. The first three are in `.gitignore`.

## About the data

The images come from the community-run [PokeAPI sprites repository](https://github.com/PokeAPI/sprites), pinned to one commit so everyone gets identical data. **The Pokémon images are copyrighted** (© The Pokémon Company / Nintendo / Creatures Inc. / GAME FREAK inc.), so this repo does not include them. `00_build_dataset.py` downloads them to your computer for non-commercial coursework. Please don't commit or post them. See [`DATA/README.md`](DATA/README.md) for full details.

## Where this came from

**Case study author:** Brian Ryu (DS 4002 CS3, an individual assignment).

The case study is adapted from the group project "Who's That Pokémon? Identifying Pokémon from Shape Versus Color" (DS 4002 Project 3, UVA, Fall 2026) by **Brian Ryu, Keegan Jewell, and Nathan Nguyen**. The dataset builder, model, evaluation, and Grad-CAM code in `SCRIPTS/` come from that project, and the original group holds the copyright on them. Hollow Pixel, its staff, and the Name That Shadow app are made up for this exercise. This repo isn't affiliated with or endorsed by The Pokémon Company, Nintendo, Creatures Inc., or GAME FREAK inc.

## References

1. K. J. Wu, "Pokémon characters activate a special region in the brains of veteran players," *NOVA Next*, PBS, May 7, 2019. <https://www.pbs.org/wgbh/nova/article/pokemon-brain-region/>
2. Z. J. Wang *et al.*, "CNN Explainer: Learning convolutional neural networks with interactive visualization," *IEEE TVCG*, 2021. <https://poloclub.github.io/cnn-explainer/>
3. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016.
4. R. R. Selvaraju *et al.*, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *ICCV*, 2017. <https://arxiv.org/abs/1610.02391>
5. T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Computation*, vol. 10, no. 7, 1998.
6. PokeAPI, "sprites," GitHub repository. <https://github.com/PokeAPI/sprites>
7. R. Geirhos *et al.*, "ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness," *ICLR*, 2019. <https://arxiv.org/abs/1811.12231>
8. H. M. Soares, "Who is that neural network?" *Journal of Geek Studies*, vol. 4, no. 1, pp. 24–38, 2017. <https://jgeekstudies.org/2017/03/12/who-is-that-neural-network/>
