import pytest
import httpx2
from unittest.mock import Mock

from google.genai import errors
from src.error_handler import get_friendly_error


@pytest.mark.parametrize(
    "status_code, expected",
    [
        (400, "Invalid request. Please check your input."),
        (401, "Authentication failed. Please check your API key."),
        (403, "Access denied. Check your API permissions."),
        (408, "The request timed out. Please try again."),
        (
            429,
            "API rate limit or quota exceeded. Please check your API quota.",
        ),
        (500, "Gemini server error. Please try again later."),
        (503, "Gemini service is temporarily unavailable."),
        (502, "A server error occurred. Please try again later."),
        (404, "Gemini API error (404)."),
    ],
)
def test_api_error_messages(status_code, expected):
    error = Mock(spec=errors.APIError)
    error.code = status_code

    result = get_friendly_error(error)

    assert result == expected


def test_timeout_error():
    error = httpx2.TimeoutException("Request timed out")

    assert get_friendly_error(error) == (
        "The request timed out. Please try again."
    )


def test_connection_error():
    error = httpx2.ConnectError("Connection failed")

    assert get_friendly_error(error) == (
        "Could not connect to Gemini. Check your internet connection."
    )


def test_remote_protocol_error():
    error = httpx2.RemoteProtocolError("Server disconnected")

    assert get_friendly_error(error) == (
        "The server closed the connection unexpectedly. "
        "Please check your network or VPN and try again."
    )


def test_generic_http_error():
    error = httpx2.HTTPError("Network error")

    assert get_friendly_error(error) == (
        "A network error occurred. Please try again."
    )


def test_unexpected_error():
    error = ValueError("Unexpected problem")

    assert get_friendly_error(error) == (
        "An unexpected error occurred."
    )