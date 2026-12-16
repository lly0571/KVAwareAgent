"""MCP server configuration parsing and tool whitelists.

The configuration is explicit: applications load a YAML file and pass it to
:func:`kvagent.tools.mcp.client.open_mcp_tools`. Header credentials are kept
as :class:`~pydantic.SecretStr` so config objects, errors and diagnostics
never render them; environment expansion happens only when a client is
created. This module does not import the MCP SDK, so the default environment
stays runnable without the optional ``integrations`` extra.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

__all__ = [
    "MCPConfig",
    "MCPConfigError",
    "MCPServerConfig",
    "SDK_MISSING_MESSAGE",
    "expand_header_value",
    "load_mcp_config",
    "registered_tool_name",
]

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
"""Placeholder form ``${VAR}`` expanded from the process environment."""

SDK_MISSING_MESSAGE = (
    "MCP requires the optional 'integrations' extra. "
    "Install it with: uv sync --locked --extra integrations"
)
"""Shown when MCP is configured but the SDK is not installed."""

_MAX_NAME_LENGTH = 64
"""Upper bound for model-visible ``mcp__`` tool names."""

_NAME_CHARSET_RE = re.compile(r"[^A-Za-z0-9_-]+")
"""Characters kept in model-visible tool names; the rest becomes ``_``."""


def registered_tool_name(server: str, remote_name: str, used: set[str]) -> str:
    """Build the unique model-visible name for one remote tool.

    Args:
        server: Configured server name.
        remote_name: Original tool name reported by the server.
        used: Names already registered in this run; updated in place.

    Returns:
        ``mcp__<server>__<tool>`` with illegal characters replaced, capped
        at 64 characters. Truncated or colliding names gain a
        stable short digest derived from the server and original names, so
        the mapping stays deterministic across runs.
    """
    template = "mcp__{}__{}".format(
        _NAME_CHARSET_RE.sub("_", server), _NAME_CHARSET_RE.sub("_", remote_name)
    )
    candidate = template[:_MAX_NAME_LENGTH]
    if len(template) <= _MAX_NAME_LENGTH and candidate not in used:
        used.add(candidate)
        return candidate
    digest = hashlib.sha256(f"{server}\x00{remote_name}".encode()).hexdigest()[:8]
    # Another tool may already have this suffix as part of its literal name.
    counter = 0
    while True:
        suffix = f"-{digest}" if counter == 0 else f"-{digest}-{counter}"
        candidate = template[: _MAX_NAME_LENGTH - len(suffix)] + suffix
        if candidate not in used:
            break
        counter += 1
    used.add(candidate)
    return candidate


class MCPConfigError(ValueError):
    """A server configuration is invalid or references unknown tools."""


class MCPServerConfig(BaseModel):
    """One Streamable HTTP MCP server and its approved tools.

    Attributes:
        url: HTTP or HTTPS endpoint of the MCP service.
        headers: Static request headers. Values are secrets: ``${VAR}``
            placeholders are expanded only when a client is created.
        tools: Remote tool names the run may call, matched against the
            original server-side names. The single entry ``["*"]`` approves
            every tool the server reports. The whitelist grants the current
            run additional authority; built-in preset restrictions such as
            readonly only constrain built-in tools.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True, extra="forbid")

    url: str
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    tools: list[str]

    @field_validator("url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        """Require an HTTP or HTTPS endpoint and keep its exact spelling."""
        if not (value.startswith("http://") or value.startswith("https://")):
            raise ValueError("url must be an http:// or https:// address")
        return value

    @field_validator("headers")
    @classmethod
    def _check_headers(cls, value: dict[str, SecretStr]) -> dict[str, SecretStr]:
        """Validate header names and ``${VAR}`` placeholder spelling.

        Pydantic already wrapped the raw YAML strings into ``SecretStr``, so
        this only rejects malformed names and placeholders without touching
        the secret values.
        """
        headers: dict[str, SecretStr] = {}
        for name, secret in value.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("header names must be non-empty strings")
            raw = secret.get_secret_value()
            if "${" in raw and not _ENV_VAR_RE.search(raw):
                raise ValueError(
                    f"header {name!r} uses an invalid placeholder; "
                    "expected ${VARNAME}"
                )
            headers[name] = secret
        return headers

    @field_validator("tools")
    @classmethod
    def _check_tools(cls, value: list[str]) -> list[str]:
        """Require explicit, non-empty tool names and a lone ``"*"``."""
        if not value:
            raise ValueError("tools must list at least one name, or exactly ['*']")
        for name in value:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("tool names must be non-empty strings")
        if "*" in value and len(value) > 1:
            raise ValueError('the wildcard "*" must be the only entry in tools')
        return value

    @property
    def allows_all_tools(self) -> bool:
        """Whether the whitelist approves every reported tool."""
        return "*" in self.tools

    @property
    def header_names(self) -> tuple[str, ...]:
        """Configured header names; values are never exposed."""
        return tuple(self.headers)


class MCPConfig(BaseModel):
    """Explicit MCP server configuration loaded from one YAML file.

    Attributes:
        servers: Server configurations keyed by their configured name.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True, extra="forbid")

    servers: dict[str, MCPServerConfig] = Field(
        default_factory=dict, alias="mcpServers"
    )

    @model_validator(mode="after")
    def _check_server_names(self) -> MCPConfig:
        """Reject empty server names, which seed registered tool names."""
        for name in self.servers:
            if not name.strip():
                raise ValueError("server names must be non-empty strings")
        return self


def expand_header_value(name: str, value: SecretStr) -> str:
    """Expand ``${VAR}`` placeholders in one header value.

    Args:
        name: Header name, used in error messages only.
        value: Secret header value from the configuration.

    Returns:
        The expanded plaintext value, resolved at client creation time.

    Raises:
        MCPConfigError: If a referenced environment variable is unset. The
            error names the variable, never the header value.
    """
    text = value.get_secret_value()

    def replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        resolved = os.environ.get(variable)
        if resolved is None:
            raise MCPConfigError(
                f"header {name!r} references unset environment variable {variable!r}"
            )
        return resolved

    return _ENV_VAR_RE.sub(replace, text)


def load_mcp_config(path: Path) -> MCPConfig:
    """Load and validate the MCP server configuration from a YAML file.

    Args:
        path: YAML file with a top-level ``mcpServers`` mapping.

    Returns:
        The parsed configuration. Header values stay wrapped as secrets.

    Raises:
        MCPConfigError: If the file cannot be read, is not valid YAML, or
            does not match the configuration schema. Messages always point
            at ``path`` so the operator can fix the source.
    """
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise MCPConfigError(f"MCP config {path} is not valid UTF-8: {exc}") from exc
    except OSError as exc:
        raise MCPConfigError(f"Cannot read MCP config {path}: {exc}") from exc
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise MCPConfigError(f"MCP config {path} is not valid YAML: {exc}") from exc
    if document is None:
        raise MCPConfigError(f"MCP config {path} is empty; expected mcpServers")
    if not isinstance(document, dict):
        raise MCPConfigError(f"MCP config {path} must be a mapping")
    try:
        return MCPConfig.model_validate(document)
    except ValueError as exc:
        raise MCPConfigError(f"Invalid MCP config {path}: {exc}") from exc
