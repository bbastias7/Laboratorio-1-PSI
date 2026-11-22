from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from psi_lab.lab1 import datos


def test_periodic_photo_is_normalized_and_reused_offline(tmp_path, monkeypatch):
    pixels = np.array([[0, 128], [192, 255]], dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    content = buffer.getvalue()
    download = Mock(return_value=BytesIO(content))
    monkeypatch.setattr(datos, "urlopen", download)
    monkeypatch.setattr(datos, "PERIODIC_IMAGE_SHA256", sha256(content).hexdigest())

    for _ in range(2):
        np.testing.assert_allclose(datos.load_periodic_photo(tmp_path), pixels / 255)
    download.assert_called_once_with(datos.PERIODIC_IMAGE_URL, timeout=30)


def test_corrupt_download_is_never_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(datos, "urlopen", Mock(return_value=BytesIO(b"incomplete")))
    with pytest.raises(ValueError, match="checksum"):
        datos.load_periodic_photo(tmp_path)
    assert not (tmp_path / "period_input.jpg").exists()
