"""Image ingestion: safe decoding of PNG/JPEG uploads."""
from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import Settings
from src.utils.errors import CorruptDocumentError, FileValidationError


def load_image(data: bytes, settings: Settings) -> Image.Image:
    """Decode an upload into an RGB image, honouring the EXIF orientation set by phone cameras."""
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels  # guards against decompression bombs
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except Image.DecompressionBombError as exc:
        raise FileValidationError("The image has too many pixels to process safely.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptDocumentError("The image could not be decoded; it appears to be corrupt.") from exc
    image = ImageOps.exif_transpose(image)
    if image.width < 300 or image.height < 300:
        raise FileValidationError(
            f"The image is only {image.width}x{image.height}px, too small to read. "
            "Use a photo of at least 300x300 pixels (ideally 1500+ px on the long side).")
    if image.mode != "RGB":
        background = Image.new("RGB", image.size, (255, 255, 255))
        if "A" in image.getbands():
            background.paste(image, mask=image.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
    return image
