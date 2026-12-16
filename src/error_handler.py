from google.genai import errors
import httpx2


def get_friendly_error(error: Exception) -> str:
    """Convert API and network errors into user-friendly messages."""

    if isinstance(error, errors.APIError):
        status_code = error.code

        if status_code == 400:
            return "Invalid request. Please check your input."

        if status_code == 401:
            return "Authentication failed. Please check your API key."

        if status_code == 403:
            return "Access denied. Check your API permissions."

        if status_code == 408:
            return "The request timed out. Please try again."

        if status_code == 429:
            return (
                "API rate limit or quota exceeded. "
                "Please check your API quota."
            )

        if status_code == 500:
            return "Gemini server error. Please try again later."

        if status_code == 503:
            return "Gemini service is temporarily unavailable."

        if status_code >= 500:
            return "A server error occurred. Please try again later."

        return f"Gemini API error ({status_code})."

    if isinstance(error, httpx2.TimeoutException):
        return "The request timed out. Please try again."

    if isinstance(error, httpx2.ConnectError):
        return "Could not connect to Gemini. Check your internet connection."
    
    if isinstance(error, httpx2.RemoteProtocolError):
        return (
            "The server closed the connection unexpectedly. "
            "Please check your network or VPN and try again."
        )   

    if isinstance(error, httpx2.HTTPError):
        return "A network error occurred. Please try again."

    return "An unexpected error occurred."