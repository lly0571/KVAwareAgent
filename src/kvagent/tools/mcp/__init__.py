"""MCP client integration for explicit server configurations.

The modules here are only imported by applications that opt in to MCP;
default environments never load the MCP SDK. :mod:`config` parses the
YAML configuration without the SDK, :mod:`client` opens connections and
adapts approved remote tools to the AgentTool protocol. Importing
:mod:`client` without the optional ``integrations`` extra fails with the
:data:`~kvagent.tools.mcp.config.SDK_MISSING_MESSAGE` hint.
"""

from kvagent.tools.mcp.config import (
    SDK_MISSING_MESSAGE,
    MCPConfig,
    MCPConfigError,
    MCPServerConfig,
    load_mcp_config,
    registered_tool_name,
)

__all__ = [
    "MCPConfig",
    "MCPConfigError",
    "MCPServerConfig",
    "SDK_MISSING_MESSAGE",
    "load_mcp_config",
    "registered_tool_name",
]
