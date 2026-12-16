import cv2
import numpy as np

from sipose.preprocess import IN_H, IN_W, MEAN, STD, normalize, preprocess, resize_bilinear_u8


def test_identity_resize():
    img = np.random.default_rng(0).integers(0, 256, (IN_H, IN_W, 3), dtype=np.uint8)
    np.testing.assert_array_equal(resize_bilinear_u8(img), img)


def test_constant_image_stays_constant():
    img = np.full((986, 1400, 3), 77, np.uint8)
    assert (resize_bilinear_u8(img) == 77).all()


def test_close_to_opencv_bilinear():
    # Same half-pixel bilinear definition as cv2.INTER_LINEAR; OpenCV uses fixed point,
    # so allow 1 LSB.
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 256, (986, 1400, 3), dtype=np.uint8), (0, 0), 3)
    ours = resize_bilinear_u8(img).astype(int)
    ref = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR).astype(int)
    assert np.abs(ours - ref).max() <= 1


def test_normalize_layout_and_values():
    img = np.zeros((IN_H, IN_W, 3), np.uint8)
    img[..., 0] = 255
    x = normalize(img)
    assert x.shape == (3, IN_H, IN_W) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, 0, 0], (1 - MEAN[0]) / STD[0], rtol=1e-6)
    np.testing.assert_allclose(x[1, 5, 5], (0 - MEAN[1]) / STD[1], rtol=1e-6)
    assert preprocess(np.zeros((986, 1400, 3), np.uint8)).shape == (3, IN_H, IN_W)
