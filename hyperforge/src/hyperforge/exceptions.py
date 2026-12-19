class AutheticationException(Exception):
    pass


class NoAvailableAgents(Exception):
    pass


class MaxRetries(Exception):
    pass


class ModelRetry(Exception):
    pass


class OpenAIChatCompletionsError(Exception):
    pass


class NotSupportedbyLLMException(Exception):
    pass


class CouldNotParse(Exception):
    def __init__(self, message: str | None = None, raw: str | None = None):
        self.message = message
        self.raw = raw


class ParseJsonSchemaException(Exception):
    pass


class RetrievalAgentError(Exception):
    """Base class for exceptions in Retrieval Agents."""


class NotFoundError(RetrievalAgentError):
    """Exception raised when a requested resource is not found."""


class DriverNotFoundError(NotFoundError):
    """Exception raised when the specified driver is not found."""


class ProtectedConfigurationError(RetrievalAgentError):
    """Exception raised when a protected workflow is modified."""


class ParseExportError(RetrievalAgentError):
    """Exception raised when there is an error parsing the export file."""


class ExportEncryptionError(RetrievalAgentError):
    """Exception raised when there is an error with encryption."""


class InvalidTargetAgentError(RetrievalAgentError):
    """Exception raised when the target agent is invalid for an operation."""


class ConflictError(RetrievalAgentError):
    """Exception raised when creating or updating a resource violates uniqueness."""
