"""Centralized domain exceptions and sanitized HTTP error handlers."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.core.logging import get_backend_logger

logger = get_backend_logger("quizgen.backend.exceptions")


class QuizGenAPIError(Exception):
    """Base application exception mapped cleanly to HTTP responses without leaking internals."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "bad_request",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class InvalidUploadError(QuizGenAPIError):
    """Raised when an uploaded file fails extension, size, content, or extraction checks."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "invalid_upload") -> None:
        super().__init__(message=message, status_code=status_code, error_code=error_code)


class DocumentNotFoundError(QuizGenAPIError):
    """Raised when a referenced document ID does not exist or has expired."""

    def __init__(self, document_id: str) -> None:
        super().__init__(
            message=f"Document '{document_id}' was not found or has expired. Please upload again.",
            status_code=404,
            error_code="document_not_found",
        )


class ModelNotFoundError(QuizGenAPIError):
    """Raised when the requested model identifier is unknown."""

    def __init__(self, model_id: str) -> None:
        super().__init__(
            message=f"Model '{model_id}' is not registered.",
            status_code=404,
            error_code="model_not_found",
        )


class ModelUnavailableError(QuizGenAPIError):
    """Raised when a model checkpoint is missing or fails local loading."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=503,
            error_code="model_unavailable",
        )


class QuizNotFoundError(QuizGenAPIError):
    """Raised when a quiz ID does not exist or has expired."""

    def __init__(self, quiz_id: str) -> None:
        super().__init__(
            message=f"Quiz '{quiz_id}' was not found or has expired.",
            status_code=404,
            error_code="quiz_not_found",
        )


class QuizResultsNotReadyError(QuizGenAPIError):
    """Raised when results are requested before the quiz has been submitted."""

    def __init__(self, quiz_id: str) -> None:
        super().__init__(
            message=f"Quiz '{quiz_id}' has not been submitted yet.",
            status_code=409,
            error_code="quiz_not_submitted",
        )


class GenerationFailedError(QuizGenAPIError):
    """Raised when valid MCQs could not be generated from the provided content."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code="generation_failed",
        )


class GenerationTimeoutError(QuizGenAPIError):
    """Raised when generation exceeds the configured timeout budget."""

    def __init__(self, timeout_seconds: float) -> None:
        super().__init__(
            message=(
                f"Question generation exceeded the {int(timeout_seconds)}s timeout limit. "
                "Try reducing the question count or uploading a shorter excerpt."
            ),
            status_code=504,
            error_code="generation_timeout",
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Registers global FastAPI exception handlers returning sanitized JSON payloads."""

    @app.exception_handler(QuizGenAPIError)
    async def _handle_api_error(_request: Request, exc: QuizGenAPIError) -> JSONResponse:
        logger.warning("API error [%s %s]: %s", exc.status_code, exc.error_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        summary = "; ".join(
            f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg', 'invalid')}"
            for err in errors[:3]
        )
        return JSONResponse(
            status_code=422,
            content={
                "detail": f"Invalid request parameters: {summary}",
                "error_code": "validation_error",
            },
        )

    @app.exception_handler(HTTPException)
    async def _handle_http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc.detail), "error_code": "http_error"},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled server exception on %s %s: %s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An unexpected internal server error occurred.",
                "error_code": "internal_server_error",
            },
        )
