# Glossary (plain-language definitions)

**Image classifier.** A program that takes a picture and outputs a label. Here the labels are the 151 original Pokémon.

**Pixel.** One tiny colored square of an image. Our images are 224 × 224 pixels. A color pixel is three numbers (red, green, blue), and a silhouette pixel is one number (black or white).

**Silhouette.** The image with every Pokémon pixel painted black and the background white. It keeps the outline but removes all color and interior detail.

**Baseline.** The simplest reasonable method, used as a yardstick. A fancy model is only interesting if it clearly beats the baseline.

**k-nearest-neighbors (k-NN).** A baseline that labels a new image by finding the *k* most similar training images and copying their label. We use k = 1 and measure "similar" as the straight-line (Euclidean) distance between raw pixel values.

**Neural network.** A model made of many layers of simple math operations, each with adjustable numbers called **weights**. Training means nudging the weights so the outputs get closer to the right answers.

**Convolutional neural network (CNN).** A neural network built for images. Early layers slide small filters across the picture to detect edges and blobs. Later layers combine those into parts (ears, tails) and then whole objects.

**ResNet-18.** A specific, well-known CNN with 18 layers (He et al., 2016). It's small enough to train on a laptop or Colab.

**ImageNet.** A dataset of about 1.2 million everyday photos in 1,000 categories (dogs, cars, mugs...). Many CNNs are first trained on it.

**Transfer learning / fine-tuning.** Start from a network already trained on ImageNet, so it already "knows" edges, textures, and shapes. Then replace its last layer and keep training on your own, smaller dataset. It needs far less data than starting from scratch.

**Epoch.** One full pass through all training images.

**Batch (mini-batch).** A small group of images (we use 32) that the model looks at before each weight update.

**Loss (cross-entropy).** A single number for how wrong the model's guesses are. Lower is better. Training tries to make it small.

**Learning rate.** How big a step the optimizer takes when it updates the weights. Too big and training is unstable; too small and it's slow.

**Optimizer (AdamW).** The algorithm that uses the gradients to update the weights.

**Gradient / backpropagation.** The gradient says which direction to nudge each weight to reduce the loss. Backpropagation is the method that computes it, working backward from the output.

**Data augmentation.** Randomly rotating, shifting, or scaling training images a little, so the model learns the object and not exact pixel positions. It's applied only to training data.

**Train / validation / test split.** *Train* images are used to learn weights. *Validation* images are used to make choices, like when to stop training. *Test* images are used **once**, at the end, for an honest final score, like a final exam you haven't seen.

**Early stopping.** Stop training when validation accuracy hasn't improved for several epochs in a row (the *patience*), and keep the best version. This prevents **overfitting**, which is memorizing the training images instead of learning general patterns.

**Generalization / distribution shift.** How well a model does on data that looks different from its training data. Testing on a brand-new art style measures this directly.

**Top-1 accuracy.** The share of test images where the model's *first* guess is right.

**Top-5 accuracy.** The share of test images where the right answer appears *anywhere* in the model's five best guesses.

**Softmax / confidence.** Converts the model's 151 raw scores into probabilities that add up to 1. The highest one is the model's "confidence" in its top guess.

**McNemar test.** A significance test for two classifiers scored on the *same* test images. It looks only at images where they **disagree** (A right and B wrong, or the reverse). If the models were equally good, those disagreements should split about 50/50. A small **p-value** (< 0.05) means a split as lopsided as yours would be unlikely if the models were equally good.

**p-value.** The probability of seeing a difference at least as large as yours if there were truly no difference. Small p-values are evidence that the difference is real, not luck.

**Bootstrap confidence interval.** Resample the test images with replacement thousands of times and recompute accuracy each time. The middle 95% of those values is a 95% confidence interval, a range of plausible values for the true accuracy.

**Confusion / confused pair.** Two Pokémon the model mixes up, for example two evolutionary relatives with nearly the same outline.

**Grad-CAM.** Short for "gradient-weighted class activation map". It makes a heatmap over the image showing which regions pushed the model toward its answer. Bright areas mattered most. It's coarse (7 × 7 regions, stretched to the image size), so read it as a rough guide.

**Texture bias.** Geirhos et al. (2019) found that ImageNet-trained CNNs often rely on surface texture (fur, scales, patterns) more than overall shape, which is the opposite of humans. Keep this in mind when you interpret your results.
