import httpx
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse


def is_outage(error: Exception) -> bool:
    if isinstance(error, (httpx.TransportError, ResponseHandlingException)):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
    elif isinstance(error, UnexpectedResponse):
        status = error.status_code
    else:
        return False
    return status == 429 or status >= 500