"""Image inputs for the periodic interference and spatial aliasing experiments."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from skimage.data import camera
from skimage.util import img_as_float


PERIODIC_IMAGE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.5.5/doc/tutorials/imgproc/"
    "periodic_noise_removing_filter/images/period_input.jpg"
)
PERIODIC_IMAGE_SHA256 = "cc702df3ae80b441f33aebe3a475509f18e8d92c6b8c9bf9b02cc9622b4dba10"


def load_sampling_photo():
    """Return the grayscale camera photograph for C5 as floats in [0, 1]."""
    return img_as_float(camera())


def load_periodic_photo(data_dir="data"):
    """Fetch and cache the OpenCV C4 photograph, then return grayscale values in [0, 1]."""
    destination = Path(data_dir) / "period_input.jpg"
    if destination.is_file():
        content = destination.read_bytes()
    else:
        with urlopen(PERIODIC_IMAGE_URL, timeout=30) as response:
            content = response.read()

    # La huella detecta una descarga incompleta o una sustitución de la fotografía.
    if sha256(content).hexdigest() != PERIODIC_IMAGE_SHA256:
        raise ValueError(f"Image checksum mismatch. Remove {destination} and retry.")
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            temporary_path = Path(temp.name)
            temp.write(content)
        try:
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    with Image.open(BytesIO(content)) as photo:
        return np.asarray(photo.convert("L"), dtype=float) / 255
