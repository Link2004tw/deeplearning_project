"""El evaluation module"""

from .predict import predict_all
from .metrics import (compute_metrics, top_k_accuracy, per_class_report, evaluate_model)
from .colorization import (
    evaluate_colorization,
    grayscale_baseline_metrics,
    l1_ab,
    psnr,
    ssim,
)

__all__ = [
    "predict_all",
    "compute_metrics",
    "top_k_accuracy",
    "per_class_report",
    "evaluate_model",
    "evaluate_colorization",
    "grayscale_baseline_metrics",
    "l1_ab",
    "psnr",
    "ssim",
]