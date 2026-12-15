"""Built-in Research and Coding tools.

Tool factories bind a workspace or retrieval backend and return an
:class:`~agent_core.agent.AgentTool`. The tool modules are imported lazily by
their own package entry points so experiments can include only the subset they
need.
"""
