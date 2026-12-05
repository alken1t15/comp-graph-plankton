import numpy as np
from PIL import Image, ImageOps


SIZE = 80


def prepare_image(raw: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    image = ImageOps.exif_transpose(raw).convert("L")
    sizes = (np.log1p(sorted(image.size)) / 5).astype(np.float32)
    resized = ImageOps.contain(image, (SIZE - 8, SIZE - 8), Image.Resampling.BILINEAR)
    width, height = resized.size
    top, left = (SIZE - height) // 2, (SIZE - width) // 2
    canvas = np.zeros((1, SIZE, SIZE), dtype=np.uint8)
    canvas[0, top:top+height, left:left+width] = 255 - np.asarray(resized)
    return canvas, sizes
