"""Offline acceptance tests for the workspace read image branch."""

from __future__ import annotations

import asyncio
import io
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image

from agent_core.agent import AgentTool
from agent_core.ai import ImageContent, TextContent, iter_content_blocks
from agent_core.ai.images import (
    MAX_SOURCE_BYTES,
    ImageDependencyError,
)
from kvagent.tools import _images
from kvagent.tools.coding._workspace import WorkspacePathError
from kvagent.tools.coding.read import create_read_tool


def save_image(
    path: Path,
    *,
    fmt: str = "PNG",
    size: tuple[int, int] = (32, 24),
    color: tuple[int, ...] = (220, 30, 30),
    **kwargs: object,
) -> Path:
    mode = "RGBA" if len(color) == 4 else "RGB"
    Image.new(mode, size, color).save(path, format=fmt, **kwargs)
    return path


async def read(tool: AgentTool, arguments: dict[str, object]):
    return await tool.execute(arguments)


def assert_image_result(result: object) -> tuple[str, ImageContent]:
    assert isinstance(result, tuple)
    blocks = list(iter_content_blocks(result))
    assert isinstance(blocks[0], TextContent)
    assert isinstance(blocks[1], ImageContent)
    return blocks[0].text, blocks[1]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


async def test_image_is_detected_by_content_protocol_independent_of_extension(
    workspace: Path,
):
    raw = save_image(workspace / "fake.txt", size=(40, 30), color=(10, 20, 30, 128))
    tool = create_read_tool(workspace)
    result = await read(tool, {"path": "fake.txt", "offset": 999, "limit": 1})
    description, image = assert_image_result(result)
    assert description.startswith("Read image file [image/png]")
    assert "40x30" in description
    assert image.mime_type == "image/png"
    assert (image.width, image.height) == (40, 30)
    decoded = Image.open(io.BytesIO(image.data))
    assert decoded.getpixel((0, 0)) == (10, 20, 30, 128)
    assert raw.exists()


async def test_text_with_image_extension_and_empty_file_keep_text_semantics(
    workspace: Path,
):
    (workspace / "notes.png").write_text("plain text\n", encoding="utf-8")
    (workspace / "empty.png").write_bytes(b"")
    tool = create_read_tool(workspace)
    assert await read(tool, {"path": "notes.png"}) == "plain text\n"
    assert await read(tool, {"path": "empty.png"}) == "[File is empty.]"


@pytest.mark.parametrize("supports_images", [False, True])
async def test_text_starting_with_bm_keeps_pagination(
    workspace: Path, supports_images: bool
):
    (workspace / "notes.bmp").write_text(
        "BMI reference: " + "体重指数" * 8 + "\nfirst\nsecond\nlast",
        encoding="utf-8",
    )
    tool = create_read_tool(workspace, supports_images=supports_images)
    result = await read(tool, {"path": "notes.bmp", "offset": 2, "limit": 2})
    assert (
        result == "first\nsecond\n\n[1 more lines in file. Use offset=4 to continue.]"
    )


@pytest.mark.parametrize("fmt", ["WEBP", "GIF", "BMP"])
async def test_other_supported_formats_convert_to_png_or_jpeg(
    workspace: Path, fmt: str
):
    save_image(workspace / f"picture.{fmt.lower()}", fmt=fmt, size=(18, 12))
    tool = create_read_tool(workspace)
    description, image = assert_image_result(
        await read(tool, {"path": f"picture.{fmt.lower()}"})
    )
    assert image.mime_type in {"image/png", "image/jpeg"}
    assert (image.width, image.height) == (18, 12)
    assert f"Read image file [{image.mime_type}]" in description
    assert f"source image/{fmt.lower()}" in description
    assert "Converted from" in description
    assert "Metadata removed" in description


async def test_orientation_resize_and_alpha_are_reported(workspace: Path):
    wide = save_image(workspace / "wide.jpg", fmt="JPEG", size=(4000, 100))
    tool = create_read_tool(workspace)
    description, image = assert_image_result(await read(tool, {"path": wide.name}))
    assert (image.width, image.height) == (2000, 50)
    assert "Resized from 4000x100 to 2000x50" in description
    assert "2000-pixel longest-edge limit" in description

    source = Image.new("RGB", (2, 1), (255, 0, 0))
    source.putpixel((1, 0), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6
    source.save(workspace / "rotated.jpg", "JPEG", exif=exif)
    description, image = assert_image_result(await read(tool, {"path": "rotated.jpg"}))
    assert (image.width, image.height) == (1, 2)
    assert "Applied EXIF orientation" in description
    assert Image.open(io.BytesIO(image.data)).getexif().get(0x0112) is None


async def test_corrupt_animated_oversized_and_large_pixel_images_fail_clearly(
    workspace: Path,
):
    (workspace / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"broken")
    frames = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
    frames[0].save(
        workspace / "animated.gif",
        "GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    save_image(workspace / "huge.png", size=(5000, 5000), color=(0, 0, 0))
    with (workspace / "large.png").open("wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        handle.truncate(MAX_SOURCE_BYTES + 1)
    save_image(workspace / "unsupported.png", fmt="TIFF")
    tool = create_read_tool(workspace)

    with pytest.raises(ValueError, match="Invalid or corrupted"):
        await read(tool, {"path": "broken.png"})
    with pytest.raises(ValueError, match="Animated"):
        await read(tool, {"path": "animated.gif"})
    with pytest.raises(ValueError, match="24,000,000-pixel"):
        await read(tool, {"path": "huge.png"})
    with pytest.raises(ValueError, match="16 MiB"):
        await read(tool, {"path": "large.png"})
    with pytest.raises(ValueError, match="Unsupported image format"):
        await read(tool, {"path": "unsupported.png"})


async def test_workspace_boundaries_and_capability_gate(
    workspace: Path, tmp_path: Path
):
    image_path = save_image(workspace / "pic.png")
    (workspace / "secret.txt").write_text("inside", encoding="utf-8")
    outside = tmp_path / "outside.png"
    save_image(outside)
    (workspace / "link.png").symlink_to(outside)

    disabled = create_read_tool(workspace, supports_images=False)
    assert "image" not in disabled.definition.description.lower()
    assert await read(disabled, {"path": "secret.txt"}) == "inside"
    with pytest.raises(ValueError, match="Image input is disabled"):
        await read(disabled, {"path": image_path.name})
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await read(disabled, {"path": "../outside.png"})
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await read(disabled, {"path": "link.png"})

    enabled = create_read_tool(workspace)
    assert "image" in enabled.definition.description.lower()
    assert (
        "offset and limit apply only to text" in enabled.definition.description.lower()
    )
    with pytest.raises(ValueError, match="offset must be a positive integer"):
        await read(enabled, {"path": "pic.png", "offset": 0})
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        await read(enabled, {"path": "pic.png", "limit": 0})


async def test_missing_pillow_keeps_text_working_and_explains_image_error(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    (workspace / "notes.txt").write_text("still readable", encoding="utf-8")
    save_image(workspace / "pic.png")
    tool = create_read_tool(workspace)
    monkeypatch.setitem(sys.modules, "PIL", None)
    assert await read(tool, {"path": "notes.txt"}) == "still readable"
    with pytest.raises(ImageDependencyError, match="vision"):
        await read(tool, {"path": "pic.png"})
    # A tool built while the dependency is unavailable still serves text.
    rebuilt = create_read_tool(workspace)
    assert "image" not in rebuilt.definition.description.lower()
    assert await read(rebuilt, {"path": "notes.txt"}) == "still readable"


async def test_image_reader_chunks_and_cancels_before_decode(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
):
    # Valid PNG magic followed by enough bytes to require several chunks.
    path = workspace / "chunked.bin"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 4096)
    monkeypatch.setattr(_images, "CHUNK_SIZE", 64)

    class CancellingEvent(threading.Event):
        def __init__(self, checks: int) -> None:
            super().__init__()
            self.checks = 0
            self._cancel_after = checks

        def is_set(self) -> bool:
            self.checks += 1
            return self.checks >= self._cancel_after

    cancel = CancellingEvent(3)
    done = threading.Event()
    prepared = _images.read_image_file_sync(path, cancel, done)
    assert prepared is None
    assert done.is_set()

    # Async execute propagates cancellation and closes the task path.
    tool = create_read_tool(workspace)
    save_image(workspace / "large.png", size=(200, 200), color=(1, 2, 3))

    started = threading.Event()
    cancelled = threading.Event()

    def blocking_reader(path: Path, cancel_event: threading.Event):
        started.set()
        while not cancel_event.is_set():
            threading.Event().wait(0.005)
        cancelled.set()
        return None

    monkeypatch.setattr(
        "kvagent.tools.coding.read.read_image_file_sync", blocking_reader
    )
    task = asyncio.ensure_future(tool.execute({"path": "large.png"}))
    await asyncio.sleep(0.05)
    assert started.is_set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.wait(1)
