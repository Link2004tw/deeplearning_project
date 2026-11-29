import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import ImageClassifier, ScratchCNN
from src.training.trainer import Trainer


def make_loader(num_samples=16, num_classes=2, image_size=32, batch_size=4):
    images = torch.randn(num_samples, 3, image_size, image_size)
    labels = torch.randint(0, num_classes, (num_samples,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


class ConstantModel(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x):
        return self.bias.expand(x.size(0), -1)


def test_trainer_history_and_checkpoints(tmp_path):
    model = ImageClassifier(ScratchCNN(feature_dim=32), num_classes=2)
    loader = make_loader()
    cfg = {
        "epochs": 2,
        "optimizer": "adam",
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "amp": True,
        "run_name": "trainer_test",
        "output_dir": str(tmp_path / "checkpoints"),
        "early_stopping": {"monitor": "val_acc", "patience": 5},
    }

    trainer = Trainer(
        model,
        loader,
        loader,
        cfg,
        tracker=None,
        metadata={"class_names": ["a", "b"], "image_size": 32, "encoder": "scratch_cnn"},
    )
    history = trainer.fit()

    expected_keys = {"train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr"}
    assert expected_keys.issubset(history.keys())
    assert all(len(values) == 2 for values in history.values())
    assert history["lr"][-1] < cfg["lr"]

    checkpoint_dir = tmp_path / "checkpoints"
    assert (checkpoint_dir / "best.pt").exists()
    assert (checkpoint_dir / "last.pt").exists()

    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu")
    assert checkpoint["metadata"]["class_names"] == ["a", "b"]
    assert checkpoint["config"]["run_name"] == "trainer_test"
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint


def test_trainer_early_stopping(tmp_path):
    model = ConstantModel(num_classes=2)
    loader = make_loader()
    cfg = {
        "epochs": 5,
        "optimizer": "adam",
        "lr": 0.0,
        "scheduler": "none",
        "run_name": "early_stop",
        "output_dir": str(tmp_path / "checkpoints"),
        "early_stopping": {"monitor": "val_acc", "patience": 1},
    }

    trainer = Trainer(model, loader, loader, cfg)
    history = trainer.fit()

    assert len(history["train_loss"]) == 2
    assert trainer.best_epoch == 1
    assert (tmp_path / "checkpoints" / "best.pt").exists()


class ConvBNModel(nn.Module):
    """Minimal conv + batch-norm model to observe BN running statistics."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(8, num_classes)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return self.head(self.pool(x).flatten(1))


def _bn_trainer(model, tmp_path, **overrides):
    cfg = {
        "epochs": 1,
        "optimizer": "adam",
        "lr": 1e-3,
        "scheduler": "none",
        "run_name": "bn_test",
        "output_dir": str(tmp_path / "checkpoints"),
    }
    cfg.update(overrides)
    return Trainer(model, make_loader(), make_loader(), cfg)


def test_frozen_batchnorm_keeps_running_stats(tmp_path):
    """A frozen norm layer must not update statistics during training.

    `.train()` re-enables running-stat updates even when every parameter has
    `requires_grad=False`; that silently corrupts a pretrained backbone.
    """
    model = ConvBNModel()
    for module in (model.conv, model.bn):
        for param in module.parameters():
            param.requires_grad = False

    trainer = _bn_trainer(model, tmp_path)
    running_mean_before = model.bn.running_mean.clone()

    trainer._train_epoch(1)

    assert not model.bn.training, "frozen BN must be in eval mode while training"
    assert torch.equal(model.bn.running_mean, running_mean_before)
    assert model.head.weight.requires_grad, "trainable head must stay trainable"


def test_trainable_batchnorm_keeps_updating_stats(tmp_path):
    """Unfrozen norms keep their normal training behaviour by default."""
    model = ConvBNModel()
    trainer = _bn_trainer(model, tmp_path)
    running_mean_before = model.bn.running_mean.clone()

    trainer._train_epoch(1)

    assert model.bn.training
    assert not torch.equal(model.bn.running_mean, running_mean_before)


def test_freeze_bn_config_freezes_all_norm_stats(tmp_path):
    """`freeze_bn: true` freezes BN statistics everywhere, not just on frozen params."""
    model = ConvBNModel()
    trainer = _bn_trainer(model, tmp_path, freeze_bn=True)
    running_mean_before = model.bn.running_mean.clone()

    trainer._train_epoch(1)

    assert not model.bn.training
    assert torch.equal(model.bn.running_mean, running_mean_before)


def test_freeze_bn_warns_when_norms_are_still_trainable(tmp_path, capsys):
    """The dangerous combination (trainable weights + frozen BN stats) must warn.

    This is what collapsed resnet50_reg: features decayed to exactly 0 and the
    loss pinned at ln(num_classes) within ~150 steps.
    """
    _bn_trainer(ConvBNModel(), tmp_path, freeze_bn=True)
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "freeze_bn=true" in out


def test_no_freeze_bn_warning_when_norms_are_frozen(tmp_path, capsys):
    """A fully frozen backbone + freeze_bn is safe, so it stays silent."""
    model = ConvBNModel()
    for param in model.bn.parameters():
        param.requires_grad = False
    _bn_trainer(model, tmp_path, freeze_bn=True)
    assert "WARNING" not in capsys.readouterr().out


def test_no_freeze_bn_warning_by_default(tmp_path, capsys):
    _bn_trainer(ConvBNModel(), tmp_path)
    assert "WARNING" not in capsys.readouterr().out


def test_frozen_norms_are_left_alone_when_freeze_bn_is_off(tmp_path):
    """Autofreeze of frozen params alone must not trip the warning either."""
    model = ConvBNModel()
    for param in model.conv.parameters():
        param.requires_grad = False
    model.bn.weight.requires_grad = False
    model.bn.bias.requires_grad = False
    trainer = _bn_trainer(model, tmp_path)
    trainer._train_epoch(1)
    assert not model.bn.training


def test_warmup_ramps_up_from_below_base_lr(tmp_path):
    """Warmup must run before each epoch — never starting at the full base lr."""
    model = ConstantModel(num_classes=2)
    loader = make_loader()
    base_lr = 1e-2
    cfg = {
        "epochs": 4,
        "warmup_epochs": 2,
        "optimizer": "adam",
        "lr": base_lr,
        "scheduler": "cosine",
        "min_lr": 0.0,
        "run_name": "warmup",
        "output_dir": str(tmp_path / "checkpoints"),
        "early_stopping": {"monitor": "val_acc", "patience": 10},
    }

    trainer = Trainer(model, loader, loader, cfg)
    history = trainer.fit()

    lrs = history["lr"]
    assert len(lrs) == 4
    # Epoch 1 trains at base/warmup, not at base (the previous behaviour).
    assert lrs[0] == pytest.approx(base_lr / 2)
    assert lrs[0] < lrs[1]
    # Warmup finishes at base, then cosine decays below it.
    assert lrs[1] == pytest.approx(base_lr)
    assert lrs[-1] < base_lr

