"""
Image Authenticity Prediction Package

A deep learning framework for predicting image authenticity using multiple CNN architectures
and advanced techniques including feature map pruning and explainability analysis.

Main Components:
- main.Models: 8 pre-trained architectures (VGG16, VGG19, ResNet152, DenseNet161, InceptionV3, EfficientNetB3, BarlowTwins, CLIP ViT-B/16)
- main.data: Dataset and data loader definitions
- main.train: Training and evaluation utilities
- main.Utils: Explainability (GradCAM, MPM, LIME), pruning, and visualization tools
- main.Experiments: Three research experiments (training/pruning, XAI consistency, ensemble methods) and behavioral analyses

Usage:
    uv run python -m Image_Authenticity_prediction train --model vgg16
    uv run python -m Image_Authenticity_prediction experiment-one --train --test
    uv run python -m Image_Authenticity_prediction experiment-two --xai-methods all
    uv run python -m Image_Authenticity_prediction experiment-three --strategy all

For more information, see README.md or docs/SETUP_GUIDE.md
"""

__version__ = "2.1.0"
__author__ = "Icaro Redepaolini"
