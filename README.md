---
title: Industrial Surface Defect Detection
emoji: 🏭
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Industrial Surface Defect Detection

Gradio demo for the trained four-channel U-Net ensemble from the project notebook.

## Required model files

Place these two trained PyTorch state dictionaries in `weights/`:

- `weights/unet_resnet34_best.pt`
- `weights/unet_efficientnet_b0_best.pt`

The app uses the final notebook-selected ResNet34 + EfficientNet-B0 ensemble, three-view flip test-time augmentation, grayscale ImageNet normalization (mean 0.449, std 0.226), and per-class threshold / minimum-area / peak-confidence post-processing.

## Input format

The app expects a grayscale industrial image of exactly 800 × 128 pixels (width × height), matching the training images. It deliberately does not resize inputs.
