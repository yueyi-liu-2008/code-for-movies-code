"""Generate a clip's opening reference image via the Ark Seedream opening pipeline."""

from collections.abc import Sequence
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageOps

from .geometry import HEIGHT, WIDTH

IMAGE_MODEL = "doubao-seedream-5-0-pro-260628"
IMAGE_EFFORT = "2048x1152"
MAX_OPENING_REFERENCES = 5


class OpeningImageError(RuntimeError):
    """The opening image could not be generated or decoded."""


def _save_png(source, output):
    try:
        with Image.open(source) as image:
            if image.format != "PNG" or image.width < 256 or image.height < 256:
                raise OpeningImageError("Opening image must produce a PNG at least 256 pixels on each side.")
            frame = ImageOps.fit(
                ImageOps.exif_transpose(image).convert("RGB"),
                (WIDTH, HEIGHT),
                Image.Resampling.LANCZOS,
            )
    except (OSError, Image.DecompressionBombError) as error:
        raise OpeningImageError("Opening image produced an unreadable opening frame.") from error
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".png", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        frame.save(temporary_path, format="PNG")
        os.link(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)


class OpeningImages:
    """Facade routing opening frame generation to Ark Seedream 5.0 Pro."""

    source_name = "ark-seedream"

    def __init__(self, binary=None, timeout=240, *, api_key=None):
        self.binary = binary
        self.timeout = timeout
        self.api_key = api_key

    def _delegate(self):
        from .ark_opening import ArkOpeningImages

        return ArkOpeningImages(api_key=self.api_key, timeout=self.timeout)

    def generate(self, description: str, sources: Sequence[Path], output: Path) -> Path:
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        if not isinstance(description, str) or not description.strip():
            raise ValueError("The opening image needs a frame description.")
        resolved = [Path(source).resolve(strict=True) for source in sources]
        if len(resolved) > MAX_OPENING_REFERENCES or len(set(resolved)) != len(resolved):
            raise ValueError(f"Provide up to {MAX_OPENING_REFERENCES} distinct opening image references.")
        for source in resolved:
            if source.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not source.is_file():
                raise ValueError(f"Expected a JPEG or PNG reference: {source}")
        return self._delegate().generate(description, resolved, output)

    def resume(self, sources: Sequence[Path], output: Path) -> Path:
        return self._delegate().resume(sources, Path(output))
