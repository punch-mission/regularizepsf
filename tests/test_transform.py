import numpy as np
import pytest

from regularizepsf.exceptions import InvalidCoordinateError
from regularizepsf.psf import ArrayPSF
from regularizepsf.transform import ArrayPSFTransform
from regularizepsf.util import IndexedCube, calculate_covering
from tests.helper import make_gaussian


@pytest.mark.parametrize("extension", ["fits", "h5"])
def test_transform_saves_and_loads(tmp_path, extension):
    """Can save and reload an ArrayPSF"""
    coordinates = [(0, 0), (1, 1), (2, 2)]
    gauss = make_gaussian(128, fwhm=3)
    values = np.stack([gauss for _ in coordinates])

    source = ArrayPSF(IndexedCube(coordinates, values))
    target = ArrayPSF(IndexedCube(coordinates, values))
    transform = ArrayPSFTransform.construct(source, target, 1.0, 0.1)

    path = tmp_path / f"transform.{extension}"

    transform.save(path)
    reloaded = ArrayPSFTransform.load(path)

    assert transform == reloaded

def test_transform_apply():
    """Test that applying an identity transform does not change the values."""
    size = 96
    gauss = make_gaussian(size, fwhm=1.5)
    dtype = np.float32

    covering = [tuple(t) for t in calculate_covering((2048, 2048), size, sample_rate=3)]
    values = np.zeros((len(covering), size, size), dtype=dtype)
    values[:] = gauss / np.sum(gauss)

    cube = IndexedCube(covering, values)
    source = ArrayPSF(cube, workers=None)

    t = ArrayPSFTransform.construct(source, source, 1.1, 0.01)

    image = np.zeros((2048, 2048), dtype=dtype)
    image[500:1000, 200:400] = 1

    out = t.apply(image)

    assert np.allclose(image, out, atol=1E-3)


def test_transform_apply_with_saturation():
    """Test that applying with a saturation threshold preserves values."""
    size = 96
    gauss = make_gaussian(size, fwhm=1.5)
    dtype = np.float32

    covering = [tuple(t) for t in calculate_covering((2048, 2048), size, sample_rate=3)]
    values = np.zeros((len(covering), size, size), dtype=dtype)
    values[:] = gauss / np.sum(gauss)

    cube = IndexedCube(covering, values)
    source = ArrayPSF(cube, workers=None)

    t = ArrayPSFTransform.construct(source, source, 1.1, 0.01)

    image = np.zeros((2048, 2048), dtype=dtype)
    image[500:1000, 200:400] = 1
    image[800, 800] = 100

    out = t.apply(image.copy(), saturation_threshold=10)

    assert np.allclose(image, out, atol=1E-3)
    assert out[800, 800] == 100

def test_transform_with_mismatch_coordinates_errors():
    source_coordinates = [(0, 0), (1, 1), (2, 2)]
    target_coordinates = [(0, 0), (1, 1), (0.5, 0.5)]
    source = ArrayPSF(IndexedCube(source_coordinates, np.zeros((len(source_coordinates), 128, 128))))
    target = ArrayPSF(IndexedCube(target_coordinates, np.zeros((len(target_coordinates), 128, 128))))
    with pytest.raises(InvalidCoordinateError):
        ArrayPSFTransform.construct(source, target, 3.0, 0.1)


def test_transform_save_load(tmp_path):
    path = tmp_path / "transform.h5"
    coordinates = [(0, 0), (1, 1), (2, 2)]
    gauss = make_gaussian(128, fwhm=3)
    values = np.stack([gauss for _ in coordinates])

    source = ArrayPSF(IndexedCube(coordinates, values))
    transform = ArrayPSFTransform.construct(source, source, 3.0, 0.1)

    transform.save(path)
    reloaded = ArrayPSFTransform.load(path)

    assert transform == reloaded


def test_transform_compare_to_array_fails():
    coordinates = [(0, 0), (1, 1), (2, 2)]
    gauss = make_gaussian(128, fwhm=3)
    values = np.stack([gauss for _ in coordinates])

    source = ArrayPSF(IndexedCube(coordinates, values))
    transform = ArrayPSFTransform.construct(source, source, 3.0, 0.1)

    with pytest.raises(TypeError):
        _ = transform == np.zeros((50, 50))


@pytest.mark.parametrize("sample_rate", [2, 3])
@pytest.mark.parametrize("size", [32, 33])
def test_identity_transform_preserves_flat_image_and_centroids(sample_rate, size):
    """Overlap-add must not leave a gain pattern, which would shift star centroids, for any covering."""
    shape = (256, 256)
    covering = [tuple(t) for t in calculate_covering(shape, size, sample_rate=sample_rate)]
    identity = ArrayPSFTransform(IndexedCube(covering, np.ones((len(covering), size, size), dtype=complex)))

    flat = identity.apply(np.ones(shape))
    assert np.allclose(flat, 1, atol=1E-6)

    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for center in (120.0, 126.3, 131.7):
        star = np.exp(-((yy - center) ** 2 + (xx - center) ** 2) / (2 * 2.0 ** 2))
        out = identity.apply(star)
        assert np.isclose(np.sum(out * yy) / np.sum(out), center, atol=1E-3)
        assert np.isclose(np.sum(out * xx) / np.sum(out), center, atol=1E-3)
