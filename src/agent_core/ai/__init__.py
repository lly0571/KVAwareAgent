"""AI Layer: model catalog, provider factories and protocol adapters.

Public interface:
    * :class:`AIClient` for chat, embedding, rerank and decision calls.
    * :class:`ModelRef` to point at one configured model.
    * :mod:`~agent_core.ai.types`, :mod:`~agent_core.ai.events` and
      :mod:`~agent_core.ai.errors` for the data crossing the boundary.

Importing this package registers every built-in compat profile, API adapter
and provider type.
"""

from agent_core.ai import compat as _compat  # noqa: F401
from agent_core.ai.client import AIClient, BoundModel
from agent_core.ai.compat import deepseek as _deepseek  # noqa: F401  (registers profile)
from agent_core.ai.compat import openai as _openai  # noqa: F401  (registers profile)
from agent_core.ai.compat import qwen as _qwen  # noqa: F401  (registers profile)
from agent_core.ai.errors import (
    AIError,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    CapabilityError,
    ConfigError,
    ContextOverflowError,
    NotFoundError,
    ProtocolError,
    RateLimitError,
    ServerError,
    ServiceRefusalError,
    StreamInterruptedError,
)
from agent_core.ai.events import (
    StreamDone,
    StreamError,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextEnd,
    TextStart,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)
from agent_core.ai.models import (
    ChatModelConfig,
    DecisionModelConfig,
    EmbeddingModelConfig,
    ModelCatalog,
    ModelEntry,
    ModelRef,
    RerankModelConfig,
)
from agent_core.ai.types import (
    Answer,
    AssistantMessage,
    BoolAnswer,
    BoolQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    Context,
    DecisionResult,
    EmbeddingResult,
    RequestOptions,
    RerankResult,
    RetryPolicy,
    ScoreAnswer,
    ScoreQuestion,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)

__all__ = [
    "AIError",
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "AIClient",
    "Answer",
    "AssistantMessage",
    "AuthenticationError",
    "BoundModel",
    "BoolAnswer",
    "BoolQuestion",
    "CapabilityError",
    "ChatModelConfig",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "ConfigError",
    "ContextOverflowError",
    "Context",
    "DecisionModelConfig",
    "DecisionResult",
    "EmbeddingModelConfig",
    "EmbeddingResult",
    "ModelCatalog",
    "ModelEntry",
    "ModelRef",
    "NotFoundError",
    "ProtocolError",
    "RateLimitError",
    "RerankModelConfig",
    "RerankResult",
    "RequestOptions",
    "RetryPolicy",
    "ScoreAnswer",
    "ScoreQuestion",
    "ServerError",
    "ServiceRefusalError",
    "StreamDone",
    "StreamError",
    "StreamEvent",
    "StreamInterruptedError",
    "StreamStart",
    "TextDelta",
    "TextEnd",
    "TextStart",
    "ThinkingDelta",
    "ThinkingEnd",
    "ThinkingStart",
    "ToolCall",
    "ToolCallDelta",
    "ToolCallEnd",
    "ToolCallStart",
    "ToolDefinition",
    "ToolResultMessage",
    "Usage",
    "UserMessage",
]
