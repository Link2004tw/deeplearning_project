import pytest
import torch
import torch.nn as nn

from src.models import ImageClassifier, ScratchCNN
from src.models.registry import build_encoder


def test_scratch_cnn_output_shape():
    model = ScratchCNN(feature_dim=128)
    logits = model(torch.randn(2, 3, 128, 128))
    assert logits.shape == (2, 128)


def test_scratch_encoder_accepts_and_ignores_pretrained():
    """A config that sets `pretrained: false` for every encoder must work."""
    encoder = build_encoder("scratch_cnn", feature_dim=128, pretrained=False)
    assert encoder(torch.randn(2, 3, 64, 64)).shape == (2, 128)


def test_classifier_output_shape():
    model = ImageClassifier(ScratchCNN(feature_dim=128), num_classes=200)
    logits = model(torch.randn(2, 3, 128, 128))
    assert logits.shape == (2, 200)


def test_forward_features_shape():
    model = ScratchCNN(feature_dim=128)
    features = model.forward_features(torch.randn(2, 3, 128, 128))
    assert features.shape == (2, 512, 4, 4)


def test_cam_target_is_conv():
    model = ScratchCNN(feature_dim=128)
    assert isinstance(model.cam_target_layer(), nn.Conv2d)


def test_classifier_backward():
    model = ImageClassifier(ScratchCNN(feature_dim=128), num_classes=10)
    x = torch.randn(2, 3, 128, 128)
    y = torch.tensor([1, 3])

    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    assert model.encoder.stem[0].weight.grad is not None


def test_scratch_cnn_default_architecture_summary():
    model = ScratchCNN(feature_dim=128)
    summary = model.architecture_summary()
    assert summary["stage_widths"] == [64, 128, 256, 512]
    assert summary["blocks_per_stage"] == [2, 2, 2, 2]
    assert summary["kernel_size"] == 3
    assert summary["activation"] == "relu"
    assert summary["batch_norm"] is True
    assert summary["num_params"] > 0


def test_scratch_cnn_configurable_width_depth_and_normalisation():
    model = ScratchCNN(
        feature_dim=32,
        stage_widths=[16, 32, 64, 64],
        blocks_per_stage=[1, 2, 1, 3],
        kernel_size=5,
        activation="gelu",
        batch_norm=False,
    )
    assert model.stage_widths == (16, 32, 64, 64)
    assert model.blocks_per_stage == (1, 2, 1, 3)
    assert len(model.layer1) == 1
    assert len(model.layer4) == 3
    assert not any(isinstance(module, nn.BatchNorm2d) for module in model.modules())

    maps = model.feature_maps(torch.randn(2, 3, 64, 64))
    assert len(maps) == 4
    assert [int(feature.shape[1]) for feature in maps] == [16, 32, 64, 64]
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 32)


def test_scratch_cnn_configurable_activation_and_cam_target():
    model = ScratchCNN(feature_dim=16, activation="leaky_relu")
    assert isinstance(model.layer4[-1].activation1, nn.LeakyReLU)
    assert isinstance(model.cam_target_layer(), nn.Conv2d)


def test_scratch_cnn_rejects_invalid_architecture():
    with pytest.raises(ValueError, match="exactly four"):
        ScratchCNN(stage_widths=[16, 32])
    with pytest.raises(ValueError, match="positive"):
        ScratchCNN(stage_widths=[16, 0, 32, 64])
    with pytest.raises(ValueError, match="at least 1"):
        ScratchCNN(blocks_per_stage=[1, 0, 1, 1])
    with pytest.raises(ValueError, match="positive odd"):
        ScratchCNN(kernel_size=4)
    with pytest.raises(ValueError, match="Unknown activation"):
        ScratchCNN(activation="mish")


def test_registry_builds_configurable_scratch_cnn():
    encoder = build_encoder(
        "scratch_cnn",
        feature_dim=16,
        stage_widths=[8, 16, 16, 32],
        blocks_per_stage=1,
        activation="relu",
    )
    assert encoder.architecture_summary()["stage_widths"] == [8, 16, 16, 32]
    assert encoder(torch.randn(2, 3, 64, 64)).shape == (2, 16)
