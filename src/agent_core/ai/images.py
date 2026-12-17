"""Image header inspection, optional Pillow normalization and request limits.

This module never imports Pillow at import time. Text-only applications can
load the model catalog and run without the optional ``vision`` dependency;
image construction and the workspace ``read`` image branch raise
:class:`ImageDependencyError` with an installation hint when Pillow is absent.

All dimensions and MIME types are derived from the bytes themselves. Image
normalization decodes once in the calling worker thread, applies EXIF
orientation, strips metadata, limits the long edge, handles transparency and
re-encodes to PNG or JPEG within the per-image base64 payload cap.
"""

from __future__ import annotations

import base64
import io
import math
import struct
from dataclasses import dataclass
from typing import Any

MAX_SOURCE_BYTES = 16 * 1024 * 1024
"""Largest source image file read by the workspace image branch."""

MAX_DECODE_PIXELS = 24_000_000
"""Maximum source width times height checked before Pillow decodes pixels."""

MAX_IMAGE_DIMENSION = 2000
"""Maximum long edge of a normalized image."""

MAX_IMAGE_BASE64_BYTES = int(4.5 * 1024 * 1024)
"""Maximum base64 payload size for one image, in characters."""

MAX_IMAGES_PER_REQUEST = 8
"""Maximum number of image blocks in one chat request."""

MAX_REQUEST_BASE64_BYTES = 16 * 1024 * 1024
"""Maximum total base64 payload size for all images in one request."""

SUPPORTED_MIME_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"}
)
"""Source and normalized image MIME types accepted by the first version."""

_OUTPUT_MIME_TYPES = frozenset({"image/png", "image/jpeg"})
_FORMAT_TO_MIME = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
}
_MIME_TO_FORMAT = {value: key for key, value in _FORMAT_TO_MIME.items()}
_VISION_EXTRA_HINT = (
    "Install the optional 'vision' dependency group (uv sync --extra vision) "
    "to enable image processing."
)


class ImageDependencyError(ImportError):
    """Pillow is required to decode, resize or encode images."""


class ImageFormatError(ValueError):
    """Image bytes are malformed, animated, unsupported or over a limit."""


@dataclass(frozen=True)
class _SniffedImage:
    """Dimensions and MIME detected from image bytes without decoding pixels."""

    mime_type: str
    width: int
    height: int


@dataclass(frozen=True)
class PreparedImage:
    """Normalized image bytes plus metadata for tool notices.

    Attributes:
        data: Normalized PNG or JPEG bytes with metadata removed.
        mime_type: MIME type of ``data``.
        width: Pixel width of the normalized image.
        height: Pixel height of the normalized image.
        source_mime_type: MIME type detected from the source bytes.
        source_width: Unrotated source pixel width.
        source_height: Unrotated source pixel height.
        oriented_width: Pixel width after EXIF orientation, before resizing.
        oriented_height: Pixel height after EXIF orientation, before resizing.
        orientation_corrected: Whether EXIF orientation changed the image.
        resized: Whether the image was scaled to meet the dimension or
            payload limit.
        byte_limit_resized: Whether payload sizing, rather than the long-edge
            limit, required scaling.
    """

    data: bytes
    mime_type: str
    width: int
    height: int
    source_mime_type: str
    source_width: int
    source_height: int
    oriented_width: int
    oriented_height: int
    orientation_corrected: bool = False
    resized: bool = False
    byte_limit_resized: bool = False


def base64_encoded_size(byte_length: int) -> int:
    """Return the base64 character count for ``byte_length`` raw bytes."""
    if byte_length < 0:
        raise ValueError("byte_length must be non-negative")
    return ((byte_length + 2) // 3) * 4


def image_base64_size(image_data: bytes) -> int:
    """Return the base64 payload size of one image's bytes."""
    return base64_encoded_size(len(image_data))


def data_url(mime_type: str, image_data: bytes) -> str:
    """Build the OpenAI image data URL for one image.

    Only adapters call this at request construction time; the result must not
    be logged, stored in history or rendered by the CLI.
    """
    encoded = base64.b64encode(image_data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _valid_dimension(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ImageFormatError(f"{name} must be a positive integer")
    return value


def _sniff_png(data: bytes) -> _SniffedImage:
    if len(data) < 24 or data[12:16] != b"IHDR":
        raise ImageFormatError("PNG header is incomplete or corrupt")
    width, height = struct.unpack(">II", data[16:24])
    if width <= 0 or height <= 0:
        raise ImageFormatError("PNG dimensions are invalid")
    return _SniffedImage("image/png", width, height)


def _sniff_jpeg(data: bytes) -> _SniffedImage:
    index = 2
    size = len(data)
    while index + 1 < size:
        if data[index] != 0xFF:
            index += 1
            continue
        while index < size and data[index] == 0xFF:
            index += 1
        if index >= size:
            break
        marker = data[index]
        index += 1
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7):
            continue
        if marker in (0xD9, 0xDA):
            break
        if index + 2 > size:
            break
        segment_length = struct.unpack(">H", data[index : index + 2])[0]
        if segment_length < 2 or index + segment_length > size:
            break
        if marker in {
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        }:
            if segment_length < 7:
                break
            height, width = struct.unpack(">HH", data[index + 3 : index + 7])
            if width <= 0 or height <= 0:
                raise ImageFormatError("JPEG dimensions are invalid")
            return _SniffedImage("image/jpeg", width, height)
        index += segment_length
    raise ImageFormatError("JPEG data has no frame header")


def _sniff_gif(data: bytes) -> _SniffedImage:
    if len(data) < 10:
        raise ImageFormatError("GIF header is incomplete")
    width, height = struct.unpack("<HH", data[6:10])
    if width <= 0 or height <= 0:
        raise ImageFormatError("GIF dimensions are invalid")
    return _SniffedImage("image/gif", width, height)


def _sniff_webp(data: bytes) -> _SniffedImage:
    if len(data) < 16 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ImageFormatError("WebP header is incomplete")
    chunk = data[12:16]
    if chunk == b"VP8X":
        if len(data) < 30:
            raise ImageFormatError("WebP VP8X header is incomplete")
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return _SniffedImage("image/webp", width, height)
    if chunk == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            raise ImageFormatError("WebP VP8L header is invalid")
        bits = int.from_bytes(data[21:25], "little")
        width = 1 + (bits & 0x3FFF)
        height = 1 + ((bits >> 14) & 0x3FFF)
        return _SniffedImage("image/webp", width, height)
    if chunk == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            raise ImageFormatError("WebP VP8 header is invalid")
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        if width <= 0 or height <= 0:
            raise ImageFormatError("WebP dimensions are invalid")
        return _SniffedImage("image/webp", width, height)
    raise ImageFormatError("Unsupported WebP chunk layout")


def _sniff_bmp(data: bytes) -> _SniffedImage:
    if len(data) < 26:
        raise ImageFormatError("BMP header is incomplete")
    file_size, reserved, pixel_offset, dib_size = struct.unpack_from("<IIII", data, 2)
    if reserved or not 14 + dib_size <= pixel_offset < file_size:
        raise ImageFormatError("BMP file header is invalid")
    if dib_size == 12:
        width, height, planes, depth = struct.unpack_from("<HHHH", data, 18)
    elif dib_size in (40, 52, 56, 64, 108, 124):
        if len(data) < 30:
            raise ImageFormatError("BMP header is incomplete")
        width, height, planes, depth = struct.unpack_from("<iiHH", data, 18)
        height = abs(height)
    else:
        raise ImageFormatError("Unsupported BMP header")
    if planes != 1 or depth not in (1, 2, 4, 8, 16, 24, 32):
        raise ImageFormatError("BMP pixel format is invalid")
    if width <= 0 or height <= 0:
        raise ImageFormatError("BMP dimensions are invalid")
    return _SniffedImage("image/bmp", width, height)


def sniff_image(data: bytes) -> _SniffedImage:
    """Detect a supported image MIME type and dimensions from its bytes.

    The parser reads only bounded header fields and never decodes pixel data,
    so it is safe to call before taking the Pillow decoding path.

    Args:
        data: Bytes beginning with the image header.

    Returns:
        Detected MIME type and pixel dimensions.

    Raises:
        TypeError: If ``data`` is not bytes.
        ImageFormatError: If the bytes are not a supported image or their
            header is corrupt.
    """
    if not isinstance(data, bytes):
        raise TypeError("image data must be bytes")
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return _sniff_png(data)
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return _sniff_jpeg(data)
    if len(data) >= 6 and data[:6] in (b"GIF87a", b"GIF89a"):
        return _sniff_gif(data)
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _sniff_webp(data)
    if len(data) >= 2 and data[:2] == b"BM":
        return _sniff_bmp(data)
    raise ImageFormatError("Unsupported or unrecognized image format")


def looks_like_image(header: bytes) -> bool:
    """Return whether a bounded file header starts a supported image."""
    if not isinstance(header, bytes):
        raise TypeError("header must be bytes")
    if header.startswith(b"BM"):
        try:
            _sniff_bmp(header)
        except ImageFormatError:
            return False
        return True
    return (
        header.startswith(b"\x89PNG\r\n\x1a\n")
        or header.startswith(b"\xff\xd8\xff")
        or header.startswith((b"GIF87a", b"GIF89a"))
        or (
            len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WEBP"
        )
    )


def _import_pillow() -> tuple[Any, Any, Any]:
    """Import Pillow lazily and return the objects needed for normalization."""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImageDependencyError(_VISION_EXTRA_HINT) from exc
    return Image, ImageOps, UnidentifiedImageError


def image_processing_available() -> bool:
    """Return whether the optional Pillow dependency can be imported."""
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return False
    return True


def _has_alpha(image: Any) -> bool:
    """Return whether a decoded Pillow image carries transparency."""
    if image.mode in ("RGBA", "LA", "PA", "RGBa"):
        return True
    if image.mode == "P" and "transparency" in image.info:
        return True
    return "transparency" in image.info


def _encode_image(image: Any, mime_type: str, pillow_image: Any) -> bytes:
    """Encode a clean image to PNG or JPEG without carrying source metadata."""
    clean = pillow_image.new(image.mode, image.size)
    clean.paste(image)
    buffer = io.BytesIO()
    if mime_type == "image/png":
        clean.save(buffer, format="PNG", optimize=False)
    else:
        if clean.mode != "RGB":
            clean = clean.convert("RGB")
        clean.save(buffer, format="JPEG", quality=85, optimize=False)
    return buffer.getvalue()


def _resized(image: Any, width: int, height: int, pillow_image: Any) -> Any:
    if width < 1 or height < 1:
        raise ImageFormatError("Image cannot be resized to a positive size")
    return image.resize((width, height), resample=pillow_image.Resampling.LANCZOS)


def prepare_image(data: bytes) -> PreparedImage:
    """Decode, orient, bound and re-encode one image with Pillow.

    The function performs the work synchronously in the caller's thread; use
    :func:`asyncio.to_thread` from asynchronous tools.

    Args:
        data: Complete source image bytes.

    Returns:
        Normalized PNG or JPEG bytes and metadata.

    Raises:
        TypeError: If ``data`` is not bytes.
        ImageDependencyError: If Pillow is not installed.
        ImageFormatError: If the source is unsupported, corrupt, animated,
            has too many pixels, is too large, or cannot fit the payload cap.
    """
    if not isinstance(data, bytes):
        raise TypeError("image data must be bytes")
    if not data:
        raise ImageFormatError("Image data is empty")
    if len(data) > MAX_SOURCE_BYTES:
        raise ImageFormatError("Image source exceeds the 16 MiB limit")
    if not looks_like_image(data[:64]):
        raise ImageFormatError("Unsupported or unrecognized image format")
    Image, ImageOps, UnidentifiedImageError = _import_pillow()

    try:
        opened = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise ImageFormatError(
            "Image exceeds the 24,000,000-pixel limit before decoding"
        ) from exc
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise ImageFormatError(f"Invalid or corrupted image: {exc}") from exc
    try:
        source_format = opened.format
        source_mime = _FORMAT_TO_MIME.get(source_format or "")
        if source_mime is None:
            raise ImageFormatError(
                f"Unsupported image format {source_format or 'unknown'!r}"
            )
        source_width, source_height = opened.size
        if source_width <= 0 or source_height <= 0:
            raise ImageFormatError("Image dimensions are invalid")
        if source_width * source_height > MAX_DECODE_PIXELS:
            raise ImageFormatError(
                "Image exceeds the 24,000,000-pixel limit before decoding"
            )
        try:
            animated = bool(
                getattr(opened, "is_animated", False)
                or (getattr(opened, "n_frames", 1) or 1) > 1
            )
        except (OSError, ValueError) as exc:
            raise ImageFormatError(f"Invalid or corrupted image: {exc}") from exc
        if animated:
            raise ImageFormatError("Animated images are not supported")
        try:
            orientation = opened.getexif().get(0x0112, 1)
            opened.load()
            image = ImageOps.exif_transpose(opened)
        except Image.DecompressionBombError as exc:
            raise ImageFormatError(
                "Image exceeds the 24,000,000-pixel limit before decoding"
            ) from exc
        except (
            OSError,
            ValueError,
            SyntaxError,
        ) as exc:
            raise ImageFormatError(f"Invalid or corrupted image: {exc}") from exc

        if (
            getattr(image, "is_animated", False)
            or (getattr(image, "n_frames", 1) or 1) > 1
        ):
            raise ImageFormatError("Animated images are not supported")
        orientation_corrected = orientation not in (None, 1)
        has_alpha = _has_alpha(image)
        oriented_width, oriented_height = image.size
        # PNG stays PNG; JPEG stays JPEG when opaque. Other formats become
        # lossless PNG so transparency and exact colors are preserved.
        target_mime = (
            "image/jpeg"
            if source_mime == "image/jpeg" and not has_alpha
            else "image/png"
        )
        mode = "RGBA" if (target_mime == "image/png" and has_alpha) else "RGB"
        converted = image.convert(mode)
        width, height = converted.size
        resized = False
        byte_limit_resized = False
        if max(width, height) > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / max(width, height)
            width = max(1, int(width * scale))
            height = max(1, int(height * scale))
            converted = _resized(converted, width, height, Image)
            resized = True
        encoded = _encode_image(converted, target_mime, Image)
        # Shrink proportionally until the base64 payload fits the single-image
        # cap. The source dimensions were already bounded above.
        while image_base64_size(encoded) > MAX_IMAGE_BASE64_BYTES:
            current_payload = image_base64_size(encoded)
            if max(converted.size) <= 1:
                raise ImageFormatError(
                    "Image cannot fit the 4.5 MiB base64 payload limit"
                )
            ratio = math.sqrt(MAX_IMAGE_BASE64_BYTES / current_payload)
            scale = max(0.75, min(0.95, ratio))
            new_width = max(1, int(converted.width * scale))
            new_height = max(1, int(converted.height * scale))
            if (new_width, new_height) == converted.size:
                if converted.width > converted.height:
                    new_width = max(1, new_width - 1)
                else:
                    new_height = max(1, new_height - 1)
            converted = _resized(converted, new_width, new_height, Image)
            width, height = converted.size
            resized = True
            byte_limit_resized = True
            encoded = _encode_image(converted, target_mime, Image)
    finally:
        opened.close()

    prepared = PreparedImage(
        data=encoded,
        mime_type=target_mime,
        width=width,
        height=height,
        source_mime_type=source_mime,
        source_width=source_width,
        source_height=source_height,
        oriented_width=oriented_width,
        oriented_height=oriented_height,
        orientation_corrected=orientation_corrected,
        resized=resized,
        byte_limit_resized=byte_limit_resized,
    )
    return prepared
