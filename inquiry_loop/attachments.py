"""Explicit user attachments, independent of agent tools and the web framework."""
from base64 import b64encode
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import sys

MAX_IMAGE_BYTES = 10 * 1024 ** 2
FORMATS = ('PNG', 'JPEG', 'WEBP', 'GIF')


class ImageTooLarge(ValueError):
    pass


@dataclass(frozen=True)
class Attachment:
    name: str
    format: str
    width: int
    height: int
    url: str = field(repr=False)

    def __str__(self):
        return f'{self.name!r} ({self.format}, {self.width} × {self.height})'


def _check_dimensions(image):
    if image.width * image.height > 25_000_000:
        raise ImageTooLarge('Choose an image up to 25 megapixels.')


def prepare_image(data, name, *, expected=None):
    """Normalize one frame to an oriented PNG and discard source metadata."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageTooLarge('Choose an image up to 10 MiB.')
    from PIL import Image, ImageOps

    try:
        with Image.open(BytesIO(data), formats=[expected] if expected else FORMATS) as source:
            _check_dimensions(source)
            source.thumbnail((2048, 2048))
            image = ImageOps.exif_transpose(source).convert('RGBA')
            image.info.clear()
            output = BytesIO()
            image.save(output, format='PNG')
            url = 'data:image/png;base64,' + b64encode(output.getvalue()).decode('ascii')
            return Attachment(name, source.format, image.width, image.height, url)
    except ImageTooLarge:
        raise
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('Unable to read the image. Choose a PNG, JPEG, WebP or GIF file.') from exc


def file_image(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f'Not a regular image file: {str(path)!r}')
    with path.open('rb') as stream:
        return prepare_image(stream.read(MAX_IMAGE_BYTES + 1), path.name)


def clipboard_image():
    if sys.platform != 'darwin':
        raise ValueError('/paste requires macOS. Use /attach PATH instead.')
    from PIL import Image, ImageGrab

    try:
        source = ImageGrab.grabclipboard()
        if not isinstance(source, Image.Image):
            raise ValueError('Copy an image to the clipboard first, or use /attach PATH.')
        with source:
            _check_dimensions(source)
            output = BytesIO()
            source.save(output, format='PNG')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Could not read the clipboard image. Use /attach PATH instead.') from exc
    return prepare_image(output.getvalue(), 'Clipboard')
