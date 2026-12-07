import numpy as np
from PIL import Image, ImageOps


SIZE = 80
VIEW_COUNTS = (4, 8, 16, 24, 32, 48, 64, 80)


def prepare_image(raw: Image.Image, side: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    image = ImageOps.exif_transpose(raw).convert("L")
    sizes = (np.log1p(sorted(image.size)) / 5).astype(np.float32)
    content_size = round(side * 0.9)
    resized = ImageOps.contain(image, (content_size, content_size), Image.Resampling.BILINEAR)
    width, height = resized.size
    top, left = (side - height) // 2, (side - width) // 2
    canvas = np.zeros((1, side, side), dtype=np.uint8)
    canvas[0, top:top+height, left:left+width] = 255 - np.asarray(resized)
    return canvas, sizes
