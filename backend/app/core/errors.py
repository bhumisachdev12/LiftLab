from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class LiftLabError(Exception):
    """Base structured domain error for all LiftLab modules."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        module: str = "platform",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.module = module
        self.details = details


class ValidationError(LiftLabError):
    def __init__(
        self,
        message: str,
        module: str = "validation",
        details: Optional[Any] = None,
        code: str = "VALIDATION_ERROR",
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=422,
            module=module,
            details=details,
        )


class NotFoundError(LiftLabError):
    def __init__(
        self,
        message: str,
        module: str = "platform",
        details: Optional[Any] = None,
        code: str = "NOT_FOUND",
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=404,
            module=module,
            details=details,
        )


class StudyDesignMismatchError(LiftLabError):
    """Raised when an observational dataset is passed to a causal/experimental engine."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(
            code="STUDY_DESIGN_MISMATCH",
            message=message,
            status_code=422,
            module="governance",
            details=details,
        )


class ArtifactTooLargeError(LiftLabError):
    def __init__(self, size_bytes: int, max_bytes: int) -> None:
        super().__init__(
            code="ARTIFACT_TOO_LARGE",
            message=f"Serialized model artifact ({size_bytes} bytes) exceeds limit ({max_bytes} bytes).",
            status_code=413,
            module="ml",
            details={"size_bytes": size_bytes, "max_bytes": max_bytes},
        )


class JobQueueError(LiftLabError):
    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(
            code="JOB_QUEUE_ERROR",
            message=message,
            status_code=500,
            module="worker",
            details=details,
        )


class LLMProviderError(LiftLabError):
    def __init__(
        self,
        message: str,
        code: str = "LLM_PROVIDER_ERROR",
        status_code: int = 502,
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=status_code,
            module="analyst",
            details=details,
        )


class RateLimitError(LiftLabError):
    def __init__(
        self,
        message: str,
        module: str = "security",
        details: Optional[Any] = None,
        code: str = "RATE_LIMIT_EXCEEDED",
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=429,
            module=module,
            details=details,
        )


class LLMRateLimitError(LiftLabError):
    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(
            code="LLM_RATE_LIMITED",
            message=message,
            status_code=429,
            module="analyst",
            details=details,
        )


class SessionAccessDeniedError(LiftLabError):
    def __init__(self, message: str, module: str = "security") -> None:
        super().__init__(
            code="SESSION_ACCESS_DENIED",
            message=message,
            status_code=403,
            module=module,
            details=None,
        )


def build_error_payload(
    code: str,
    message: str,
    module: str = "platform",
    details: Optional[Any] = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "module": module,
            "details": details,
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global structured JSON exception handlers; never expose raw stack traces."""

    @app.exception_handler(LiftLabError)
    async def handle_liftlab_error(_: Request, exc: LiftLabError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=exc.code,
                message=exc.message,
                module=exc.module,
                details=exc.details,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "validation_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=build_error_payload(
                code="REQUEST_VALIDATION_ERROR",
                message="Request payload or parameters failed validation.",
                module="api",
                details=sanitized_errors,
            ),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=f"HTTP_{exc.status_code}",
                message=str(exc.detail),
                module="api",
                details=None,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=build_error_payload(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                module="api",
                details=None,
            ),
        )
