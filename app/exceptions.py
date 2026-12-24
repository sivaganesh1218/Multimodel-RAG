class AppError(Exception):
    """Base class. Each subclass declares the HTTP status it maps to."""
    status_code: int = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidFileError(AppError):
    status_code = 400


class FileTooLargeError(AppError):
    status_code = 413


class DocumentNotFoundError(AppError):
    status_code = 404


class IngestionError(AppError):
    status_code = 500

class LLMError(AppError):
    """The upstream LLM provider failed (timeout, rate limit, etc.)."""
    status_code = 502   # 502 Bad Gateway = "an upstream service failed"