# Supplemental Materials

Two readings come with the printed case study, plus a glossary and optional extras. **(1)** A Pokémon explainer on where the "Who's That Pokémon?" idea comes from. **(2)** A technical article on how CNNs work. Both are free to read online. CNN Explainer is MIT-licensed, so a printed copy is included here. Bulbapedia is linked only.

## 1. Explainer: where the idea comes from, the "Who's That Pokémon?" segment

**Bulbapedia**, "Who's That Pokémon?" (community encyclopedia article, revision 4570628, last edited 11 June 2026). Text available under [CC BY-NC-SA 2.5](https://creativecommons.org/licenses/by-nc-sa/2.5/). Pokémon images on the page are © The Pokémon Company / Nintendo / Creatures / GAME FREAK.

- **Link:** <https://bulbapedia.bulbagarden.net/wiki/Who%27s_That_Pok%C3%A9mon%3F> (the exact revision we used: <https://bulbapedia.bulbagarden.net/w/index.php?title=Who%27s_That_Pok%C3%A9mon%3F&oldid=4570628>)

**Why it's here:** Since 1997, the Pokémon anime has paused mid-episode to flash a black silhouette and ask viewers, "Who's that Pokémon?" This article covers the segment's history: the original Japanese version, how the format changed across series (multiple-choice silhouette flashcards in *XY*, and a zoomed-in body part instead of a silhouette in *Journeys*), and how it became a meme. Millions of kids learned to name Pokémon from their outlines alone. That's the bet behind Hollow Pixel's *Name That Shadow* mode, and the question your case study asks of a computer.

**Read for:** what information a silhouette keeps and what it throws away, and why the segment's designers thought shape alone was enough of a clue. Keep that in mind when you write your "guess first" prediction.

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

- **Someone else's Pokémon CNN:** H. M. Soares, "Who is that neural network?" *Journal of Geek Studies* 4(1): 24–38, 2017. <https://jgeekstudies.org/2017/03/12/who-is-that-neural-network/>. A fun, informal paper that trains a CNN to predict Pokémon *types* from sprites. He suspects his model leans on color. Read it **after** you finish, and compare it with your results.
- **Shape vs. texture in ImageNet CNNs:** R. Geirhos *et al.*, "ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness," *ICLR* 2019. <https://arxiv.org/abs/1811.12231>. A research paper on the bigger question behind this case study: do CNNs recognize objects by shape or by texture? It's a good read if you finish early or want to go deeper in your interpretation.
- **Grad-CAM paper:** R. R. Selvaraju *et al.*, *ICCV* 2017. <https://arxiv.org/abs/1610.02391>. This is where the heatmaps in `05_gradcam.py` come from.
- **PyTorch transfer-learning tutorial:** <https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html>. A second walkthrough of fine-tuning a pretrained ResNet, very close to what `03_train_cnn.py` does.
- **McNemar's test:** T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Computation*, 1998. This explains why McNemar is the right test for comparing two classifiers on one test set.
- **torchvision models:** <https://pytorch.org/vision/stable/models.html>. Useful for the "different architecture" stretch goal.
