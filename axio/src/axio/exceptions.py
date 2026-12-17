"""Exception hierarchy for axio."""


class AxioError(Exception):
    """Base exception for all axio errors."""


class ToolError(AxioError):
    """Base for tool-related errors."""


class GuardError(ToolError):
    """Guard denied the tool call."""


class GuardCrash(GuardError):
    """A guard implementation crashed, as opposed to deliberately denying."""


class HandlerError(ToolError):
    """Expected tool failure, reported to the model."""


class HandlerCrash(HandlerError):
    """An unexpected exception escaped a tool handler."""


class StreamError(AxioError):
    """Error during stream collection."""


class ContextOverflowError(StreamError):
    """The provider rejected a request because it does not fit the model's context window."""


# Lower-cased fragments of the errors providers return for an oversized request.
_CONTEXT_OVERFLOW_MARKERS = (
    "exceed_context_size_error",  # llama.cpp error type
    "exceeds the available context size",  # llama.cpp message
    "context_length_exceeded",  # OpenAI error code
    "maximum context length",  # OpenAI and vLLM message
    "prompt is too long",  # Anthropic message
)


def is_context_overflow(error_text: str) -> bool:
    """Tell whether a provider error body or message reports an oversized request."""
    lowered = error_text.lower()
    return any(marker in lowered for marker in _CONTEXT_OVERFLOW_MARKERS)


class ProviderOutputLimitError(StreamError):
    """A provider response crossed a local output safety boundary."""

    def __init__(self, message: str, *, note: str) -> None:
        super().__init__(message)
        self.note = note
