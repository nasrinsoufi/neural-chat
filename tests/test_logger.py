from src.logger import logger


def test_logger_writes_info_message(caplog):
    message = "Test info message"

    with caplog.at_level("INFO", logger="neural_chat"):
        logger.info(message)

    assert message in caplog.text


def test_logger_writes_error_message(caplog):
    message = "Test error message"

    with caplog.at_level("ERROR", logger="neural_chat"):
        logger.error(message)

    assert message in caplog.text