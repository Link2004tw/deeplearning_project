"""Models module: encoders and classifier."""

from .encoder import BaseEncoder
from .classifier import ImageClassifier
from .registry import build_encoder, register_encoder
from .scratch_cnn import ScratchCNN
from .resnet import ResNetEncoder
from .efficientnet import EfficientNetEncoder
from .colorization import ColorizationModel, build_colorization_model
from .unet_decoder import UnetDecoder

__all__ = [
    "BaseEncoder",
    "ImageClassifier",
    "build_encoder",
    "register_encoder",
    "ScratchCNN",
    "ResNetEncoder",
    "EfficientNetEncoder",
    "ColorizationModel",
    "build_colorization_model",
    "UnetDecoder",
]