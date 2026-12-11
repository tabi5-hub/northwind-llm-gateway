"""Errors in the OpenAI format: {"error": {"message", "type", "param", "code"}}.

Messages are written by the gateway. Raw upstream error bodies and request bodies are never
copied into them.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

FRIENDLY_UNAVAILABLE = ("Both models are very busy right now, so the gateway could not answer. "
                        "Please try again in a minute.")


class GatewayError(Exception):
    def __init__(self, status: int, message: str, *, type: str = "invalid_request_error",
                 code: str | None = None, param: str | None = None,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.param = status, message, type, code, param
        self.headers = headers or {}
        self.log_code = code  # what the request log and tracing record; may be more specific


    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "param": self.param,
                          "code": self.code}}


def error_response(error: GatewayError) -> JSONResponse:
    return JSONResponse(error.body(), status_code=error.status, headers=error.headers)


def _first_location(exc: RequestValidationError) -> str | None:
    errs = exc.errors()
    if not errs:
        return None
    loc = [str(p) for p in errs[0].get("loc", ()) if p != "body"]
    return ".".join(loc) or None


def install_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def _gateway(_: Request, exc: GatewayError):
        return error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        # Only the field path, never the submitted value: it may hold prompt text.
        param = _first_location(exc)
        where = f" at '{param}'" if param else ""
        return error_response(GatewayError(400, f"Invalid request body{where}.", param=param,
                                           code="invalid_body"))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        return error_response(GatewayError(500, "Internal gateway error.", type="server_error",
                                           code="internal_error"))
