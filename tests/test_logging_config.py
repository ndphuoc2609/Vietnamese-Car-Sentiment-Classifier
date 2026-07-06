import logging

from app.logging_config import (
    API_CALL_LOG_FILE,
    API_CALL_LOGGER_NAME,
    SYSTEM_LOG_FILE,
    SYSTEM_LOGGER_NAME,
    TRAIN_RESULT_LOG_FILE,
    TRAIN_RESULT_LOGGER_NAME,
    configure_logging,
)


def flush_logger(name: str) -> None:
    for handler in logging.getLogger(name).handlers:
        handler.flush()


def test_configure_logging_writes_separate_log_files(tmp_path):
    loggers = configure_logging(tmp_path)

    loggers["system"].info("system event")
    loggers["api_calls"].info("api event")
    loggers["train_results"].info("train event")

    for name in (
        SYSTEM_LOGGER_NAME,
        API_CALL_LOGGER_NAME,
        TRAIN_RESULT_LOGGER_NAME,
    ):
        flush_logger(name)

    assert "system event" in (tmp_path / SYSTEM_LOG_FILE).read_text(encoding="utf-8")
    assert "api event" in (tmp_path / API_CALL_LOG_FILE).read_text(encoding="utf-8")
    assert "train event" in (tmp_path / TRAIN_RESULT_LOG_FILE).read_text(
        encoding="utf-8"
    )
