import numpy as np
from PIL import Image


def shades_of_gray(images: np.ndarray, p: int = 6, chunk: int = 512) -> np.ndarray:
    out = np.empty_like(images)
    for start in range(0, len(images), chunk):
        x = images[start:start + chunk].astype(np.float32)
        illum = np.power(np.mean(np.power(x, p), axis=(1, 2), keepdims=True), 1.0 / p)
        illum = illum / np.linalg.norm(illum, axis=-1, keepdims=True) * np.sqrt(3)
        out[start:start + chunk] = np.clip(x / np.maximum(illum, 1e-6), 0, 255).astype(np.uint8)
    return out


def resize_images(images: np.ndarray, size: int) -> np.ndarray:
    out = np.empty((len(images), size, size, 3), dtype=np.uint8)
    for i, im in enumerate(images):
        out[i] = np.asarray(Image.fromarray(im).resize((size, size), Image.LANCZOS))
    return out


VARIANTS = {
    "raw": lambda images: images,
    "shades_of_gray": shades_of_gray,
}
