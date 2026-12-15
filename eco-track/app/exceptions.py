"""Custom exception classes and FastAPI exception handlers for Eco-Track."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when a prediction is requested before the model is loaded."""


class DriftCheckError(RuntimeError):
    """Raised when drift detection cannot complete."""


class InsufficientDataError(ValueError):
    """Raised when there are not enough records to run an operation."""


def register_exception_handlers(app: FastAPI) -> None:
    """Attach custom exception handlers to the FastAPI application."""

    @app.exception_handler(ModelNotReadyError)
    async def model_not_ready_handler(request: Request, exc: ModelNotReadyError) -> JSONResponse:
        logger.error("ModelNotReadyError: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Model is not ready. Please try again shortly."},
        )

    @app.exception_handler(DriftCheckError)
    async def drift_check_handler(request: Request, exc: DriftCheckError) -> JSONResponse:
        logger.error("DriftCheckError: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Drift check failed. Check server logs."},
        )

    @app.exception_handler(InsufficientDataError)
    async def insufficient_data_handler(
        request: Request, exc: InsufficientDataError
    ) -> JSONResponse:
        logger.warning("InsufficientDataError: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        logger.warning("ValueError: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )
