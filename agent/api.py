"""WSGI adapter for a host-configured AgentService."""

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from http import HTTPStatus
from typing import TYPE_CHECKING

from .observability import LOG
from .sdk import VERSION, AgentService, ServiceError

if TYPE_CHECKING:
    from _typeshed.wsgi import StartResponse, WSGIEnvironment

_ERRORS = {
    "bad_request": 400,
    "unauthorized": 401,
    "forbidden": 403,
    "not_found": 404,
    "duplicate_request": 409,
    "quota_exceeded": 429,
    "storage_error": 503,
    "unavailable": 503,
}


class API:
    def __init__(self, service: AgentService) -> None:
        self.service = service

    def dispatch(self, env: "WSGIEnvironment") -> dict[str, object]:
        auth = env.get("HTTP_AUTHORIZATION", "")
        if not isinstance(auth, str) or not auth.startswith("Bearer ") or len(auth) > 4096:
            raise ServiceError("unauthorized")
        credential = auth[7:]
        if not credential:
            raise ServiceError("unauthorized")
        # Authenticate before routing or reading body to block pre-auth DoS and route oracle.
        self.service.verify(credential)
        route = (env.get("REQUEST_METHOD"), env.get("PATH_INFO"))
        if route == ("GET", "/v1/usage"):
            return {"version": VERSION, "usage": self.service.usage(credential)}
        if route != ("POST", "/v1/tasks"):
            raise ServiceError("not_found")
        content_type = env.get("CONTENT_TYPE")
        if (
            not isinstance(content_type, str)
            or content_type.partition(";")[0].strip().lower() != "application/json"
        ):
            raise ServiceError("bad_request")
        raw_length = env.get("CONTENT_LENGTH")
        if (
            not isinstance(raw_length, str)
            or not raw_length.isascii()
            or not raw_length.isdigit()
            or "HTTP_TRANSFER_ENCODING" in env
        ):
            raise ServiceError("bad_request")
        length = int(raw_length)
        if not 0 < length <= 262144:
            raise ServiceError("bad_request")
        data_bytes = env["wsgi.input"].read(length)
        if len(data_bytes) != length:
            raise ServiceError("bad_request")
        data = json.loads(data_bytes.decode("utf8"))
        if (
            not isinstance(data, dict)
            or set(data) != {"profile", "question", "request_id"}
            or any(
                not isinstance(v, str) or any(0xD800 <= ord(c) <= 0xDFFF for c in v)
                for v in data.values()
            )
        ):
            raise ServiceError("bad_request")
        return asdict(self.service.run(credential, **data))

    def __call__(self, env: "WSGIEnvironment", start_response: "StartResponse") -> Iterable[bytes]:
        code = HTTPStatus.OK
        try:
            body = self.dispatch(env)
        except ServiceError as exc:
            code = HTTPStatus(_ERRORS.get(str(exc), 503))
            body = {"error": str(exc)}
        except (ValueError, RecursionError):
            code = HTTPStatus.BAD_REQUEST
            body = {"error": "bad_request"}
        except (OSError, sqlite3.Error):
            LOG.error("service_io_error")
            code = HTTPStatus.SERVICE_UNAVAILABLE
            body = {"error": "unavailable"}
        encoded = json.dumps(body).encode()
        headers = [
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(encoded))),
            ("Cache-Control", "no-store"),
        ]
        if code == HTTPStatus.UNAUTHORIZED:
            headers.append(("WWW-Authenticate", "Bearer"))
        start_response(f"{code.value} {code.phrase}", headers)
        return [encoded]
