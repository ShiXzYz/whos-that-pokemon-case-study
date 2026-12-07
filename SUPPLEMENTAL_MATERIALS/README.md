# Supplemental Materials

Two readings come with the printed case study, plus a glossary and optional extras. **(1)** An explainer on how *people* learn to recognize Pokémon. **(2)** A technical article on how CNNs work. Both are free to read online. CNN Explainer is MIT-licensed, so a printed copy is included here. The NOVA article is linked only, because PBS owns its copyright. [`NOVA_explainer.md`](NOVA_explainer.md) has the citation and the link.

## 1. Explainer: your brain has a Pokémon region

**K. J. Wu**, "Pokémon characters activate a special region in the brains of veteran players," *NOVA Next*, PBS, May 7, 2019.

- **Link:** <https://www.pbs.org/wgbh/nova/article/pokemon-brain-region/>
- **Printed:** about 3 pages. Citation and copyright note: [`NOVA_explainer.md`](NOVA_explainer.md)

**Why it's here:** Stanford researchers scanned the brains of adults who played Pokémon nonstop as kids, while they looked at all 151 original Pokémon. Those players had a small patch of visual cortex that lit up for Pokémon specifically, and novices didn't. Years of staring at the same tiny Game Boy sprites trained a dedicated recognizer *in their heads*. In this case study you build the machine version: a model trained on those same old sprites. The question is whether it can still recognize Pokémon when the art style changes.

**Read for:**
- How the brain learns to recognize a category of images from repeated exposure. Compare that with how your CNN learns from the training sprites.
- Why the researchers called Pokémon "the perfect natural experiment." Hundreds of similar-looking characters is exactly what makes your classification task hard.

## 2. Technical article: CNN Explainer

**Z. J. Wang, R. Turko, O. Shaikh, H. Park, N. Das, F. Hohman, M. Kahng, and D. H. Chau**, "CNN Explainer: Learning Convolutional Neural Networks with Interactive Visualization," *IEEE TVCG*, 2021.

- **Interactive article:** <https://poloclub.github.io/cnn-explainer/>
- **Printed copy in this folder:** [`2_Technical_CNN_Explainer.pdf`](2_Technical_CNN_Explainer.pdf) (7 pages), redistributed under the authors' MIT License ([`CNN_Explainer_LICENSE.txt`](CNN_Explainer_LICENSE.txt))
- Paper version: <https://arxiv.org/abs/2004.15004>

**Why it's here:** It's the friendliest introduction to the technical core of this case study: the convolutional neural network. You can click on a real network and watch an image flow through each layer: convolutions, ReLU activations, pooling, and the final softmax. Spend 20 minutes with it before opening `03_train_cnn.py`, and the code will make much more sense.

**Read for:**
- what a convolution filter does, and why early layers find **edges**, which is exactly what's left in a silhouette
- what pooling does
- what softmax outputs mean (they're the "confidence" values in `04_evaluate.py`)

Rubric row 5 asks you to use it when you explain your Grad-CAM heatmaps.

## 3. Glossary

[`glossary.md`](glossary.md) defines every technical term used in the case study in one or two plain sentences.

## Optional extras (not printed)

- **The "Who's That Pokémon?" segment:** Bulbapedia, "Who's That Pokémon?" <https://bulbapedia.bulbagarden.net/wiki/Who%27s_That_Pok%C3%A9mon%3F> (text under CC BY-NC-SA 2.5). The history of the anime's silhouette quiz, which inspired this case study.
- **The original study behind reading 1:** J. Gomez, M. Barnett, and K. Grill-Spector, "Extensive childhood experience with Pokémon suggests eccentricity drives organization of visual cortex," *Nature Human Behaviour* 3, 611–624, 2019.
- **Someone else's Pokémon CNN:** H. M. Soares, "Who is that neural network?" *Journal of Geek Studies* 4(1): 24–38, 2017. <https://jgeekstudies.org/2017/03/12/who-is-that-neural-network/>. A fun, informal paper that trains a CNN to predict Pokémon *types* from sprites. He suspects his model leans on color. Read it **after** you finish, and compare it with your results.
- **Shape vs. texture in ImageNet CNNs:** R. Geirhos *et al.*, "ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness," *ICLR* 2019. <https://arxiv.org/abs/1811.12231>. A research paper on the bigger question behind this case study: do CNNs recognize objects by shape or by texture? It's a good read if you finish early or want to go deeper in your interpretation.
- **Grad-CAM paper:** R. R. Selvaraju *et al.*, *ICCV* 2017. <https://arxiv.org/abs/1610.02391>. This is where the heatmaps in `05_gradcam.py` come from.
- **PyTorch transfer-learning tutorial:** <https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html>. A second walkthrough of fine-tuning a pretrained ResNet, very close to what `03_train_cnn.py` does.
- **McNemar's test:** T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Computation*, 1998. This explains why McNemar is the right test for comparing two classifiers on one test set.
- **torchvision models:** <https://pytorch.org/vision/stable/models.html>. Useful for the "different architecture" stretch goal.
