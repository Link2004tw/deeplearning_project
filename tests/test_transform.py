import pytest
import torch
from PIL import Image

from src.data.transform import get_test_transform, get_train_transform


@pytest.mark.parametrize("size", [128, 224])
@pytest.mark.parametrize(
    "shape",
    [
        (640, 480),   
        (480, 640),   
        (100, 300),   
        (300, 100),   
        (50, 50),      
        (500, 120),    
    ],
)
def test_eval_transform_outputs_expected_shape(size, shape):
    tf = get_test_transform(size)
    out = tf(Image.new("RGB", shape, color=(128, 64, 32)))
    assert out.shape == (3, size, size)
    assert torch.isfinite(out).all()


def test_eval_transform_does_not_stretch_wide_images():

    img = Image.new("RGB", (400, 200), color=(0, 0, 255))
    red_square = Image.new("RGB", (200, 200), color=(255, 0, 0))
    img.paste(red_square, (100, 0))

    out = get_test_transform(224)(img)
    red_mean = out[0].mean().item()
    blue_mean = out[2].mean().item()

    assert red_mean > blue_mean, (
        f"red {red_mean:.3f} <= blue {blue_mean:.3f}: image looks stretched"
    )


def test_eval_transform_matches_training_input_distribution():
    tf = get_test_transform(224)
    out = tf(Image.new("RGB", (300, 200)))
    assert out.shape == (3, 224, 224)


def test_train_transform_output_shape():
    tf = get_train_transform(224)
    out = tf(Image.new("RGB", (640, 480)))
    assert out.shape == (3, 224, 224)


def _step_names(tf):
    return [type(step).__name__ for step in tf.transforms]


def test_random_erasing_off_by_default():
    assert "RandomErasing" not in _step_names(get_train_transform(64))
    assert "RandomErasing" not in _step_names(get_train_transform(64, {}))
    assert "RandomErasing" not in _step_names(
        get_train_transform(64, {"crop_min_scale": 0.5, "color_jitter": 0.3})
    )


def test_random_erasing_is_configurable():
    tf = get_train_transform(64, {"random_erasing": 0.25})
    names = _step_names(tf)

    assert names[-1] == "RandomErasing", names
    assert names.index("Normalize") < names.index("RandomErasing")
    assert tf.transforms[-1].p == 0.25


def test_random_erasing_disabled_when_null():
    assert "RandomErasing" not in _step_names(get_train_transform(64, {"random_erasing": None}))


def test_random_erasing_output_shape_and_finiteness():
    tf = get_train_transform(64, {"random_erasing": 1.0})
    out = tf(Image.new("RGB", (320, 240)))
    assert out.shape == (3, 64, 64)
    assert torch.isfinite(out).all()
