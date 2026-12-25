"""
Exception Handlers for APGI API

Global exception handlers for consistent error responses across the API.
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Union

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError as PydanticValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.exceptions import APIError
from api.middleware.alerting import alert_manager
from api.middleware.logging import error_logger

logger = logging.getLogger(__name__)


def generate_request_id() -> str:
    """
    Generate a unique request ID for tracking.

    Returns:
        Unique request ID string
    """
    return f"req_{uuid.uuid4().hex[:12]}"


def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively sanitize objects to ensure they are JSON serializable.
    Converts non-serializable objects to their string representation.
    """
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    elif isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(i) for i in obj]
    elif isinstance(obj, datetime):
        return obj.isoformat() + "Z"
    else:
        try:
            return str(obj)
        except Exception:
            return "[UNSERIALIZABLE]"


async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
    """
    Handle custom APIError exceptions.

    Logs the error and returns a consistent JSON error response.

    Args:
        request: The FastAPI request object
        exc: The APIError exception

    Returns:
        JSONResponse with error details
    """
    # Get or generate request ID
    request_id = getattr(request.state, "request_id", generate_request_id())

    # Log error with structured logging
    error_logger.log_error(
        exc, request=request, error_code=exc.code, status_code=exc.status_code, details=exc.details
    )

    # Return error response
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict(request_id=request_id))


async def validation_error_handler(
    request: Request, exc: Union[RequestValidationError, PydanticValidationError]
) -> JSONResponse:
    """
    Handle Pydantic validation errors.

    Transforms Pydantic validation errors into consistent API error responses.

    Args:
        request: The FastAPI request object
        exc: The validation error exception

    Returns:
        JSONResponse with validation error details
    """
    # Get or generate request ID
    request_id = getattr(request.state, "request_id", generate_request_id())

    # Extract validation errors
    errors = []
    for error in exc.errors():
        # Better formatting for field locations (e.g., 'items[0].name' instead of 'items.0.name')
        loc = error["loc"]
        field_path = ""
        for i, part in enumerate(loc):
            if isinstance(part, int):
                field_path += f"[{part}]"
            else:
                if i > 0:
                    field_path += "."
                field_path += str(part)

        errors.append(
            {
                "field": field_path,
                "message": error["msg"],
                "type": error["type"],
            }
        )

    # Log validation error
    logger.warning(
        "Request validation failed",
        extra={
            "request_id": request_id,
            "path": request.url.path,
            "method": request.method,
            "validation_errors": errors,
        },
    )

    # Return validation error response
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "details": {"validation_errors": errors},
            }
        },
    )


async def circuit_breaker_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Handle circuit breaker exceptions and return appropriate status codes.
    """
    from apgi_framework.utils.circuit_breaker import CircuitBreakerOpenException

    if isinstance(exc, CircuitBreakerOpenException):
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        error_code = "SERVICE_UNAVAILABLE"
        message = "Circuit breaker is currently open. Service is temporarily unavailable."
    else:
        status_code = status.HTTP_504_GATEWAY_TIMEOUT
        error_code = "GATEWAY_TIMEOUT"
        message = "Request timed out at the circuit breaker layer."

    request_id = getattr(request.state, "request_id", generate_request_id())

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": error_code,
                "message": message,
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "details": {"original_error": str(exc)},
            }
        },
    )


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """
    Handle standard HTTP exceptions.

    Converts Starlette/FastAPI HTTPException to consistent error format.

    Args:
        request: The FastAPI request object
        exc: The HTTP exception

    Returns:
        JSONResponse with error details
    """
    # Get or generate request ID
    request_id = getattr(request.state, "request_id", generate_request_id())

    # Map status code to error code
    error_code_map = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        405: "METHOD_NOT_ALLOWED",
        409: "CONFLICT",
        422: "UNPROCESSABLE_ENTITY",
        429: "TOO_MANY_REQUESTS",
        500: "INTERNAL_SERVER_ERROR",
        502: "BAD_GATEWAY",
        503: "SERVICE_UNAVAILABLE",
        504: "GATEWAY_TIMEOUT",
    }

    error_code = error_code_map.get(exc.status_code, "HTTP_ERROR")

    # Log HTTP exception
    log_level = logging.ERROR if exc.status_code >= 500 else logging.WARNING
    logger.log(
        log_level,
        f"HTTP {exc.status_code}: {exc.detail}",
        extra={
            "request_id": request_id,
            "status_code": exc.status_code,
            "path": request.url.path,
            "method": request.method,
        },
    )

    # Return error response
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": error_code,
                "message": str(exc.detail),
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "details": {},
            }
        },
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Handle unexpected exceptions.

    Catches all unhandled exceptions and returns a 500 error response.
    Logs full stack trace for debugging.

    Args:
        request: The FastAPI request object
        exc: The unhandled exception

    Returns:
        JSONResponse with generic error message
    """
    # Get or generate request ID
    request_id = getattr(request.state, "request_id", generate_request_id())

    # Generate unique error ID for tracking
    error_id = f"err_{uuid.uuid4().hex[:12]}"

    # Log unexpected error with structured logging
    error_logger.log_error(exc, request=request, error_id=error_id)

    # Record error for alerting
    # Include request body and headers for better debugging (excluding sensitive data)
    metadata = {
        "request_id": request_id,
        "error_id": error_id,
        "path": request.url.path,
        "method": request.method,
    }

    # Add headers (excluding sensitive ones)
    safe_headers = {
        k: v
        for k, v in dict(request.headers).items()
        if k.lower() not in ["authorization", "cookie", "x-api-key"]
    }
    metadata["headers"] = safe_headers

    # Add request body for non-form/multipart requests (size limited)
    try:
        import asyncio

        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            # Try to use cached body if available
            body = getattr(request.state, "cached_body", None)
            if body is None:
                # Fallback to direct read with timeout if not cached
                body = await asyncio.wait_for(request.body(), timeout=5.0)

            if body is not None and len(body) < 1000:  # Only log small bodies
                try:
                    import json

                    body_data = json.loads(body.decode())
                    # Remove sensitive fields
                    sensitive_keys = ["password", "token", "secret", "key", "auth"]
                    for key in sensitive_keys:
                        if key in body_data:
                            body_data[key] = "[REDACTED]"
                    metadata["body"] = body_data
                except (json.JSONDecodeError, UnicodeDecodeError):
                    metadata["body"] = "[UNPARSEABLE]"
        elif "application/x-www-form-urlencoded" in content_type:
            form_data = await asyncio.wait_for(request.form(), timeout=5.0)
            metadata["form"] = {
                k: (
                    "[REDACTED]"
                    if any(s in k.lower() for s in ["password", "token", "secret"])
                    else v
                )
                for k, v in form_data.items()
            }
    except Exception as e:
        metadata["body_error"] = f"Failed to capture request body: {str(e)}"

    await alert_manager.record_error(
        error_type=type(exc).__name__,
        error_message=str(exc),
        metadata=sanitize_for_json(metadata),
    )

    # Return generic error response (don't expose internal details)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred. Please try again later.",
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "details": {"error_id": error_id},
            }
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    """
    Register all exception handlers with the FastAPI application.

    This should be called during application initialization to set up
    global exception handling.

    Args:
        app: The FastAPI application instance
    """
    # Custom API errors
    app.add_exception_handler(APIError, api_error_handler)  # type: ignore[arg-type]

    # Validation errors
    app.add_exception_handler(RequestValidationError, validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(PydanticValidationError, validation_error_handler)  # type: ignore[arg-type]

    # HTTP exceptions
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]

    # Circuit Breaker exceptions
    try:
        from apgi_framework.utils.circuit_breaker import (
            CircuitBreakerOpenException,
            CircuitBreakerTimeoutException,
        )

        app.add_exception_handler(CircuitBreakerOpenException, circuit_breaker_handler)
        app.add_exception_handler(CircuitBreakerTimeoutException, circuit_breaker_handler)
    except ImportError:
        logger.warning("Circuit breaker utilities not found. Handlers not registered.")

    # Catch-all for unexpected exceptions
    app.add_exception_handler(Exception, unhandled_exception_handler)

    logger.info("Exception handlers registered successfully")
