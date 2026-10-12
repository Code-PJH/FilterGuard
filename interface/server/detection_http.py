"""HTTP transport reusing public Python APIs and legacy analyzer routes."""

from http.server import ThreadingHTTPServer
from urllib.parse import urlparse
from filterguard.service import result_to_dict
from interface import source_calls
from interface.api.application import (
    DetectionApiApplication,
    error_envelope,
    safe_correlation_fields,
)
from interface.api.contracts import (
    ApiName,
    ApiUnavailableError,
    DetectionRequest,
    RequestValidationError,
)
from interface.api.services import DetectionApiDispatcher
from . import analyzer_http as legacy


def make_handler(analyzers, *, methods, policies=None):
    api_methods = {
        ApiName.EXPLICIT_RISK_SCREENING: "keyword",
        ApiName.NEURON_ACTIVATION_DETECTION: "activation_probe",
        ApiName.POLICY_CONDITIONED_DETECTION: "policy_hypernet",
    }
    api_routes = {f"/api/{name.value}": name for name in api_methods}
    keyword_app = DetectionApiApplication(
        DetectionApiDispatcher(keyword_analyzer=analyzers.get("keyword")),
    )

    class Handler(legacy.make_handler(analyzers)):
        def _detect_api(self, api_name):
            payload = {}
            try:
                try:
                    payload = legacy._read_json(self)
                except (ValueError, UnicodeError):
                    raise RequestValidationError(
                        "invalid_payload", "request must be a JSON object"
                    ) from None
                if "api_name" in payload:
                    raise RequestValidationError(
                        "unknown_fields", "api_name is selected by the URL"
                    )
                DetectionRequest.from_mapping({**payload, "api_name": api_name.value})
                method = api_methods[api_name]
                if method not in methods:
                    raise ApiUnavailableError("requested API is not configured")
                if method == "keyword":
                    result = keyword_app.explicit_risk_screening(payload)
                else:
                    result = source_calls.detect(
                        method,
                        payload["texts"],
                        task_id=payload["task_id"],
                        policies=payload.get("policies"),
                    )
            except RequestValidationError as exc:
                result = error_envelope(
                    exc.code,
                    str(exc),
                    api_name=api_name,
                    correlation=safe_correlation_fields(payload),
                )
            except ApiUnavailableError:
                result = error_envelope(
                    "api_unavailable",
                    "requested API is not configured",
                    api_name=api_name,
                    correlation=safe_correlation_fields(payload),
                )
            except Exception:
                result = error_envelope(
                    "service_error",
                    "service operation failed",
                    api_name=api_name,
                    correlation=safe_correlation_fields(payload),
                    retryable=True,
                )
            status = 200
            if result["status"] == "failed":
                code = result["error"]["code"]
                status = (
                    503
                    if code == "api_unavailable"
                    else 500 if code == "service_error" else 400
                )
            legacy._json_response(self, status, result)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in {"/health", "/healthz", "/v1/info"}:
                legacy._json_response(
                    self,
                    200,
                    {
                        "status": "ok" if path == "/health" else "ready",
                        "methods": sorted(methods),
                        "input_text_logged": False,
                    },
                )
            else:
                legacy._json_response(self, 404, {"error": "not found"})

        def do_POST(self):
            api_name = api_routes.get(urlparse(self.path).path)
            if api_name is not None:
                self._detect_api(api_name)
                return
            moderation = urlparse(self.path).path == "/v1/moderate"
            method = (
                "activation_probe"
                if moderation
                else legacy._method_from_path(self.path)
            )
            if method == "__not_found__":
                legacy._json_response(self, 404, {"error": "not found"})
                return
            try:
                payload = legacy._read_json(self)
                requested = (
                    method if moderation else str(payload.get("method") or method or "")
                )
                if not requested and len(methods) == 1:
                    requested = next(iter(methods))
                if requested not in methods:
                    raise ValueError("requested method is not loaded")
                texts = legacy._texts_from_payload(payload)
                if requested in source_calls.SOURCE_METHODS:
                    active = payload.get(
                        "policies", policies if requested == "policy_hypernet" else None
                    )
                    result = source_calls.detect(
                        requested,
                        texts,
                        task_id=payload.get("task_id", "http"),
                        policies=active,
                    )
                    if result["status"] != "success":
                        code = result.get("error", {}).get("code", "")
                        status = (
                            503
                            if code == "api_unavailable"
                            else 500 if code == "service_error" else 400
                        )
                        legacy._json_response(self, status, result)
                        return
                    data = result["data"]
                    if moderation:
                        result = {
                            "status": "success",
                            "method": data["metadata"]["method_id"],
                            "routing_input": "predicted_l1_activation_probe",
                            "batch_size": data["count"],
                            "results": [
                                {
                                    "index": row["index"],
                                    "label": int(row["unsafe"]),
                                    "unsafe": row["unsafe"],
                                    "predicted_l1_id": row["predicted_l1_id"],
                                    "harm_category_L1": row["harm_category_L1"],
                                }
                                for row in data["results"]
                            ],
                            "timing": data["timing"],
                            "input_text_logged": False,
                        }
                    else:
                        result = {
                            **result,
                            "method": requested,
                            "count": data["count"],
                            "results": data["results"],
                        }
                else:
                    if "policies" in payload:
                        raise ValueError("policies requires policy_hypernet")
                    predictions = analyzers[requested].predict(texts)
                    result = {
                        "method": requested,
                        "count": len(predictions),
                        "results": [
                            {"index": i, **result_to_dict(row)}
                            for i, row in enumerate(predictions)
                        ],
                    }
            except (ValueError, UnicodeDecodeError):
                legacy._json_response(self, 400, {"error": "bad_request"})
                return
            except Exception:
                legacy._json_response(self, 500, {"error": "service_error"})
                return
            legacy._json_response(self, 200, result)

    return Handler


def serve(*, analyzers, host, port, methods=None, policies=None):
    methods = list(analyzers) if methods is None else methods
    if not methods:
        raise ValueError("at least one method must be loaded")
    server = ThreadingHTTPServer(
        (host, port), make_handler(analyzers, methods=methods, policies=policies)
    )
    print(
        f"FilterGuard API listening on http://{host}:{port} methods={','.join(methods)}",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        for analyzer in analyzers.values():
            analyzer.close()


if __name__ == "__main__":
    import sys
    from interface.cli.filterguard import main

    raise SystemExit(main(["serve", *sys.argv[1:]]))
