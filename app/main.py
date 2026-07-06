from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.logging_config import (
    API_CALL_LOGGER_NAME,
    SYSTEM_LOGGER_NAME,
    configure_logging,
)
from app.model_service import (
    ModelNotLoadedError,
    PredictionInputError,
    SentimentService,
)
from app.schemas import PredictRequest, PredictResponse


app = FastAPI(
    title="Vietnamese Car Sentiment API",
    description="Classify Vietnamese car comments as positive, negative, or neutral.",
    version="1.0.0",
)

configure_logging()
system_logger = logging.getLogger(SYSTEM_LOGGER_NAME)
api_call_logger = logging.getLogger(API_CALL_LOGGER_NAME)

templates = Jinja2Templates(directory="app/templates")
service = SentimentService()


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started_at = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        system_logger.exception(
            "Unhandled request error method=%s path=%s",
            request.method,
            request.url.path,
        )
        raise
    finally:
        duration_ms = (time.perf_counter() - started_at) * 1000
        client_host = request.client.host if request.client else "-"
        api_call_logger.info(
            "method=%s path=%s status_code=%s duration_ms=%.2f client=%s",
            request.method,
            request.url.path,
            status_code,
            duration_ms,
            client_host,
        )


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_loaded": service._model is not None,  # noqa: SLF001
        "model_path": str(service.model_path),
    }


@app.get("/", response_class=HTMLResponse)
def demo(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> dict:
    try:
        return service.predict(payload.text)
    except PredictionInputError as exc:
        system_logger.warning("Prediction input rejected: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        system_logger.error("Prediction unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
