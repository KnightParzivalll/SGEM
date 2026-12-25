# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["tensorflow-cpu==2.15.1", "pillow==13.0.0"]
# ///
"""Оригинальная glyph-SNN. Перед распаковкой программа запуска проверяет ZIP-архив автора."""

import tempfile
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

cache = Path(".cache/experiments")
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)


def prep(x):
    im = Image.fromarray(np.uint8(x <= 35) * 255).resize((100, 100), Image.Resampling.NEAREST)
    return np.pad(np.asarray(im), ((2, 3), (2, 3)), constant_values=255)


with tempfile.TemporaryDirectory(dir=cache) as tmp:
    with zipfile.ZipFile(cache / "glyph.zip") as archive:
        archive.extractall(tmp)
    net = tf.keras.models.load_model(Path(tmp) / "siamese", compile=False)
    enc = net.get_layer("sequential")
    for name in ("test", "blind"):
        with np.load(cache / f"{name}.npz") as pairs:
            u, ids = np.unique(pairs["x"].reshape(-1, 24, 24), axis=0, return_inverse=True)
        images = np.stack([prep(x) for x in u]).astype("float32")[..., None]
        z = enc.predict(images, batch_size=32, verbose=0)
        i, j = ids.reshape(-1, 2).T
        scores = net.get_layer("dense_1")(abs(z[i] - z[j])).numpy().ravel()
        ref = net([images[i[:32]], images[j[:32]]], training=False).numpy().ravel()
        np.testing.assert_allclose(scores[:32], ref, atol=2e-5)
        np.save(cache / f"glyph-{name}.npy", scores)
