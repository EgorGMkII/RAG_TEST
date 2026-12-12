"""HTTP request logging shared by both FastAPI services."""
import logging
from time import perf_counter

from fastapi import Request

logger = logging.getLogger("uvicorn.error")


async def log_request(request: Request, call_next):
    """Log response latency. Uvicorn reports tracebacks for unhandled errors."""
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        elapsed_ms = (perf_counter() - start) * 1000
        level = logging.ERROR if status >= 500 else logging.INFO
        logger.log(level, "%s %s status=%d duration=%.1fms",
                   request.method, request.url.path, status, elapsed_ms)
