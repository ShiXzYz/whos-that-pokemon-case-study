# Name That Shadow: Can a Computer Guess the Pokémon?

*A DS 4002 case study · GitHub repo: <https://github.com/ShiXzYz/whos-that-pokemon-case-study>*

## Welcome to Hollow Pixel. You're our first data scientist.

Hollow Pixel is a small (and entirely fictional) game studio building a trivia app for fans. Its next headline mode is **Name That Shadow**. A black silhouette flashes on screen, you race to name the Pokémon, and you play against an **AI rival** that sees exactly the same shadow you do.

Launch is six weeks away, and the AI rival doesn't exist yet. That's your job.

## The catch

The app shows creatures in sleek, modern **3D renders**. But the only labeled images the team could get are about **1,800 tiny pixel sprites** from handheld games released between 1996 and 2010. So your AI rival has to learn from old 2D art and then perform on an art style it has **never seen**.

## The argument in the office

> **The head of product:** "Without color it's hopeless. Pikachu is *yellow*. Train it on full-color images."
>
> **The lead designer:** "Color changes every time the art style changes. Shape doesn't. The whole game is about the outline!"

Nobody has actually checked. **You will.**

## Your mission

1. **Build the dataset.** Turn 151 Pokémon from 14 art styles into color images *and* black silhouettes.
2. **Set a baseline.** Find out how far a simple "most similar picture" method (k-nearest-neighbors) gets.
3. **Train two AI rivals.** Teach a pretrained image-recognition network (a CNN) once on color and once on silhouettes.
4. **Give the final exam once.** Test both on the never-seen 3D style. The launch bar is **70% correct on the first guess**, and the AI has to clearly beat the simple baseline.
5. **Look inside the model's head.** Use heatmaps to see *what part of the shadow* the AI was looking at.

## What you'll hand in

A **short recommendation to Hollow Pixel's CEO** (a memo or a 5-minute pitch). It answers two questions: **does shape or color matter more**, and **should we ship the silhouette AI rival?** The rubric in the repo spells out the details.

## You've got this

You'll need some Python and a little curiosity. The starter code handles the heavy lifting and marks exactly where you fill in the important pieces. It runs on a laptop or for free on Google Colab. A team that tried this before was **surprised by what they found**. Will you be?

**Start here:** <https://github.com/ShiXzYz/whos-that-pokemon-case-study>
