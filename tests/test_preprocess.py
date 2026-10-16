import numpy as np

from exporter.preprocess import Preprocessing, letterbox, preprocess_array


def _rgb_image():
    # R=200, G=150, B=100 everywhere
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :, 0] = 200  # R
    image[:, :, 1] = 150  # G
    image[:, :, 2] = 100  # B
    return image


def test_preprocess_bgr_contract_flips_channels():
    prep = Preprocessing(
        input_h=4, input_w=4, mean=(0, 0, 0), std=(1, 1, 1),
        bgr_to_rgb=False, keep_ratio=False, pad_value=0,
    )
    tensor = preprocess_array(_rgb_image(), prep)  # CHW
    # BGR memory contract: channel 0 holds the image's blue value.
    assert np.allclose(tensor[0], 100.0)
    assert np.allclose(tensor[1], 150.0)
    assert np.allclose(tensor[2], 200.0)


def test_preprocess_rgb_contract_keeps_channels():
    prep = Preprocessing(
        input_h=4, input_w=4, mean=(0, 0, 0), std=(1, 1, 1),
        bgr_to_rgb=True, keep_ratio=False, pad_value=0,
    )
    tensor = preprocess_array(_rgb_image(), prep)
    assert np.allclose(tensor[0], 200.0)
    assert np.allclose(tensor[2], 100.0)


def test_preprocess_mean_std_applied():
    prep = Preprocessing(
        input_h=4, input_w=4, mean=(100, 150, 200), std=(1, 1, 1),
        bgr_to_rgb=False, keep_ratio=False, pad_value=0,
    )
    tensor = preprocess_array(_rgb_image(), prep)
    assert np.allclose(tensor, 0.0)


def test_letterbox_pads_with_pad_value():
    image = np.zeros((2, 4, 3), dtype=np.uint8)  # wide image into square target
    prep = Preprocessing(input_h=4, input_w=4, keep_ratio=True, pad_value=114)
    canvas = letterbox(image, prep)
    assert canvas.shape == (4, 4, 3)
    assert np.all(canvas[2:, :, :] == 114.0)
    assert np.all(canvas[:2, :, :] == 0.0)
