"""Spark metadata pipeline for the Diabetic Retinopathy project.

Spark is used only for dataset *metadata* (paths, labels, splits, sizes).
Image pixels, preprocessing and CNN training stay in PyTorch.
"""
