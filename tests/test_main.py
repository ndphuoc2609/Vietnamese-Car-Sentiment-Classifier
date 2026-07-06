import asyncio
import logging

from fastapi import Response
from starlette.requests import Request

from app.logging_config import API_CALL_LOGGER_NAME, API_CALL_LOG_FILE, configure_logging
from app.main import demo, favicon, log_requests


def make_request(path: str = "/") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [],
            "query_string": b"",
            "server": ("testserver", 80),
            "scheme": "http",
            "client": ("testclient", 50000),
        }
    )


def test_demo_page_renders():
    response = demo(make_request())

    assert response.status_code == 200
    assert b"Vietnamese Car Sentiment Demo" in response.body


def test_favicon_returns_no_content():
    response = favicon()

    assert response.status_code == 204


def test_request_middleware_writes_api_call_log(tmp_path):
    configure_logging(tmp_path)

    async def call_next(_request: Request) -> Response:
        return Response(status_code=204)

    response = asyncio.run(log_requests(make_request("/favicon.ico"), call_next))

    for handler in logging.getLogger(API_CALL_LOGGER_NAME).handlers:
        handler.flush()

    assert response.status_code == 204
    assert "method=GET path=/favicon.ico status_code=204" in (
        tmp_path / API_CALL_LOG_FILE
    ).read_text(encoding="utf-8")
