"""Offline CLI acceptance for multimodal read display and capability gates."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image

from agent_core.ai import AIClient, ModelCatalog, ModelRef
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from examples.minimal_agent import run_question


def catalog(*, supports_images: bool) -> dict[str, object]:
    return {
        "providers": {
            "faux": {
                "type": "faux",
                "models": {
                    "chat": {
                        "model": "faux-chat",
                        "api": "faux-chat",
                        "supports_images": supports_images,
                    }
                },
            }
        }
    }


def make_client(scripts: dict[str, list[FauxChatScript]], *, supports_images: bool):
    provider = FauxProvider(scripts=scripts)
    client = AIClient(
        ModelCatalog.from_dict(catalog(supports_images=supports_images)),
        providers={"faux": provider},
    )
    return client, provider


def save_png(path: Path, size=(32, 24)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", size, (200, 30, 30, 180)).save(buffer, "PNG", optimize=False)
    raw = buffer.getvalue()
    path.write_bytes(raw)
    return raw


@pytest.mark.parametrize("verbose", [False, True])
async def test_cli_renders_only_safe_image_summary(tmp_path: Path, verbose: bool):
    raw = save_png(tmp_path / "picture.dat")
    assert raw.startswith(b"\x89PNG")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-image",
                            "name": "read",
                            "arguments": {"path": "picture.dat"},
                        }
                    ]
                ),
                FauxChatScript(text="The picture is red."),
            ]
        },
        supports_images=True,
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "Describe the picture.",
        client=client,
        ref=ModelRef("faux", "chat"),
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        verbose=verbose,
    )
    assert code == 0
    assert stdout.getvalue() == "The picture is red.\n"
    err = stderr.getvalue()
    assert "[tool] read #1 path=picture.dat" in err
    assert "[tool ok] read #1 returned 1 image (image/png 32x24)" in err
    if verbose:
        assert "Read image file [image/png]" in err
        assert "[image: image/png, 32x24]" in err


async def test_cli_verbose_never_prints_image_bytes_or_data_url(tmp_path: Path):
    raw = save_png(tmp_path / "picture.png", size=(48, 32))
    # Build a tokenization-friendly base64 fragment that would appear if the
    # payload or a data URL were printed.
    encoded = base64.b64encode(raw).decode("ascii")
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-image",
                            "name": "read",
                            "arguments": {"path": "picture.png"},
                        }
                    ]
                ),
                FauxChatScript(text="Done."),
            ]
        },
        supports_images=True,
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "Look.",
        client=client,
        ref=ModelRef("faux", "chat"),
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        verbose=True,
    )
    assert code == 0
    combined = stdout.getvalue() + stderr.getvalue()
    assert "data:image" not in combined
    assert "base64" not in combined
    assert encoded[:40] not in combined
    assert "[image: image/png, 48x32]" in stderr.getvalue()


async def test_pure_text_model_gets_readable_image_error_and_continues(
    tmp_path: Path,
):
    save_png(tmp_path / "picture.png")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-image",
                            "name": "read",
                            "arguments": {"path": "picture.png"},
                        }
                    ]
                ),
                FauxChatScript(text="I cannot view the image, but I can continue."),
            ]
        },
        supports_images=False,
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "What is in the image?",
        client=client,
        ref=ModelRef("faux", "chat"),
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )
    assert code == 0
    assert stdout.getvalue() == "I cannot view the image, but I can continue.\n"
    assert "Tool 'read' failed: Image input is disabled" in stderr.getvalue()
    assert provider.calls[0]["context"].tools[0].description.lower().find("image") == -1
    tool_result = [
        message
        for message in provider.calls[1]["context"].messages
        if type(message).__name__ == "ToolResultMessage"
    ][0]
    assert tool_result.is_error is True
    assert isinstance(tool_result.content, str)
    assert "Image input is disabled" in tool_result.content
    assert provider.requests_by_kind["chat"] == 2


async def test_vision_model_without_pillow_backfills_dependency_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    save_png(tmp_path / "picture.png")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-image",
                            "name": "read",
                            "arguments": {"path": "picture.png"},
                        }
                    ]
                ),
                FauxChatScript(text="Still answering."),
            ]
        },
        supports_images=True,
    )
    monkeypatch.setitem(sys.modules, "PIL", None)
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "Look.",
        client=client,
        ref=ModelRef("faux", "chat"),
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )
    assert code == 0
    assert stdout.getvalue() == "Still answering.\n"
    assert "vision" in stderr.getvalue()
    assert "image" not in provider.calls[0]["context"].tools[0].description.lower()
    tool_result = [
        message
        for message in provider.calls[1]["context"].messages
        if type(message).__name__ == "ToolResultMessage"
    ][0]
    assert tool_result.is_error is True
    assert "vision" in tool_result.content
