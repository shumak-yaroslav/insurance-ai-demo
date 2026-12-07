"""Web app: JSON API + a single-page workbench for the seven use cases. Run: python run.py"""
from __future__ import annotations

import base64
import binascii
import io
import json
import secrets
import shutil
import threading
import traceback

from PIL import Image
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from . import certificate, config, intake, llm, pipeline, registry

STATIC = config.ROOT / "app" / "static"


def _json(data, status=200):
    return JSONResponse(data, status_code=status)


def _err(e: Exception, status=500):
    if status >= 500:
        traceback.print_exc()
    return _json({"error": str(e)}, status)


# Heavy work (OCR, model calls) runs in a worker thread, so the server keeps answering
# health checks; one job at a time keeps memory inside a small instance.
_HEAVY = threading.Lock()


def _locked(fn, *args, **kw):
    with _HEAVY:
        return fn(*args, **kw)


async def heavy(fn, *args, **kw):
    return await run_in_threadpool(_locked, fn, *args, **kw)


class PasswordGate(BaseHTTPMiddleware):
    """HTTP Basic auth for a public deployment: any user name, the password from DEMO_PASSWORD."""

    async def dispatch(self, request: Request, call_next):
        if not config.DEMO_PASSWORD or request.url.path == "/healthz":
            return await call_next(request)
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("basic "):
            try:
                _, _, pwd = base64.b64decode(auth[6:]).decode("utf-8").partition(":")
                if secrets.compare_digest(pwd.encode(), config.DEMO_PASSWORD.encode()):
                    return await call_next(request)
            except (binascii.Error, UnicodeDecodeError):
                pass
        return Response("Password required", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Insurance AI demo", charset="UTF-8"'})


async def healthz(_: Request):
    return _json({"ok": True})


async def index(_: Request):
    return FileResponse(STATIC / "index.html")


async def status(_: Request):
    return _json({"llm": llm.provider_info(), "ocr": intake.HAS_TESSERACT, "uploads": config.ALLOW_UPLOADS,
                  "analyzer_version": config.ANALYZER_VERSION, "policies": [pipeline.policy()["version"]]})


# ---------------------------------------------------------------- UC 01-02 applications
async def applications(_: Request):
    done = {c["id"]: c for c in registry.list_cases()}
    out = []
    for cid, folder in pipeline.case_dirs().items():
        app = json.loads((folder / "application.json").read_text(encoding="utf-8"))
        cert = registry.get_certificate(cid)
        out.append({"id": cid, "title": app["title"], "policyholder": app["form"]["policyholder_name"],
                    "uploaded": folder.parent == config.UPLOADS_DIR,
                    "outcome": done.get(cid, {}).get("outcome"), "runs": done.get(cid, {}).get("runs", 0),
                    "certificate": cert["number"] if cert else None})
    return _json({"applications": out})


async def run_application(req: Request):
    try:
        return _json(await heavy(pipeline.process_case, req.path_params["cid"],
                                 req.query_params.get("actor", "operator")))
    except KeyError as e:
        return _err(e, 404)
    except Exception as e:
        return _err(e)


async def get_application(req: Request):
    cid = req.path_params["cid"]
    folder = pipeline.case_dirs().get(cid)
    if folder is None:
        return _json({"error": "not found"}, 404)
    app = json.loads((folder / "application.json").read_text(encoding="utf-8"))
    c = registry.get_case(cid)
    ready = certificate.readiness(cid) if c else None
    return _json({"application": app, "case": c, "findings": registry.findings(cid),
                  "audit": registry.audit_log(cid, 60), "certificate": ready})


def _case_file(cid: str, name: str):
    folder = pipeline.case_dirs().get(cid)
    if folder is None:
        return None
    path = (folder / name).resolve()
    return path if path.parent == folder.resolve() and path.is_file() else None


def _preview_png(path, max_px=1400) -> bytes:
    if path.suffix.lower() in intake.IMAGE_TYPES:
        img = Image.open(path).convert("RGB")
    else:
        img = Image.open(io.BytesIO(intake.render_png(path, 0, 150))).convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


async def doc_file(req: Request):
    path = _case_file(req.path_params["cid"], req.path_params["name"])
    return FileResponse(path) if path else _json({"error": "not found"}, 404)


async def doc_preview(req: Request):
    path = _case_file(req.path_params["cid"], req.path_params["name"])
    if not path:
        return _json({"error": "not found"}, 404)
    try:
        return Response(await run_in_threadpool(_preview_png, path), media_type="image/png")
    except Exception as e:
        return _err(e, 422)


async def issue_certificate(req: Request):
    body = await req.json()
    try:
        cert = await heavy(certificate.issue, req.path_params["cid"], body.get("reviewer") or "operator",
                           body.get("comment", ""), "operator")
        return _json(cert)
    except certificate.CannotIssue as e:
        return _json({"error": str(e), "reasons": e.reasons}, 409)
    except KeyError as e:
        return _err(e, 404)


async def certificate_file(req: Request):
    name = req.path_params["name"]
    path = (config.GENERATED_DIR / name).resolve()
    if path.parent != config.GENERATED_DIR.resolve() or not path.is_file():
        return _json({"error": "not found"}, 404)
    return FileResponse(path, media_type="application/pdf")


# ---------------------------------------------------------------- new application (upload)
async def upload(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled in this public demo - use the sample applications"}, 403)
    try:
        return _json(pipeline.save_upload(req.query_params.get("filename", "upload"), await req.body()))
    except ValueError as e:
        return _err(e, 400)


async def staged_preview(req: Request):
    try:
        path = pipeline._staged(req.path_params["token"])
        return Response(await run_in_threadpool(_preview_png, path, 700), media_type="image/png")
    except FileNotFoundError:
        return _json({"error": "not found"}, 404)
    except Exception as e:
        return _err(e, 422)


async def prefill(req: Request):
    body = await req.json()
    try:
        return _json(await heavy(pipeline.prefill, body.get("files") or {}))
    except FileNotFoundError as e:
        return _err(e, 404)
    except Exception as e:
        return _err(e)


async def create_application(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled"}, 403)
    body = await req.json()
    try:
        out = await heavy(pipeline.create_application, body.get("files") or {}, body.get("form") or {},
                          body.get("policy_start") or "", body.get("reviewer") or "applicant")
        return _json({"case_id": out["application"]["case_id"], "decision": out["decision"]})
    except (ValueError, FileNotFoundError) as e:
        return _err(e, 400)
    except Exception as e:
        return _err(e)


# ---------------------------------------------------------------- shared
async def run_all(req: Request):
    actor = req.query_params.get("actor", "operator")
    out = {"applications": {}, "errors": []}
    for cid in pipeline.case_dirs():
        try:
            out["applications"][cid] = (await heavy(pipeline.process_case, cid, actor))["decision"]["outcome"]
        except Exception as e:
            out["errors"].append(f"application {cid}: {e}")
    return _json(out)


def _reset():
    registry.init(reset=True)
    for p in (config.GENERATED_DIR, config.UPLOADS_DIR):
        if p.exists():
            shutil.rmtree(p)


async def reset(_: Request):
    await heavy(_reset)
    return _json({"ok": True})


async def reg(_: Request):
    return _json({"summary": registry.queue_summary(), "findings": registry.findings(),
                  "rule_quality": registry.rule_quality()})


async def review(req: Request):
    body = await req.json()
    try:
        return _json(registry.review(int(req.path_params["fid"]), body.get("verdict", ""), body.get("comment", ""),
                                     body.get("reviewer") or "operator"))
    except (ValueError, KeyError) as e:
        return _err(e, 400)


async def audit(req: Request):
    return _json(registry.audit_log(req.query_params.get("case"), 300))


routes = [
    Route("/", index),
    Route("/healthz", healthz),
    Route("/api/status", status),
    Route("/api/run-all", run_all, methods=["POST"]),
    Route("/api/reset", reset, methods=["POST"]),
    Route("/api/applications", applications),
    Route("/api/applications/new", create_application, methods=["POST"]),
    Route("/api/applications/{cid}/run", run_application, methods=["POST"]),
    Route("/api/applications/{cid}/certificate", issue_certificate, methods=["POST"]),
    Route("/api/applications/{cid}", get_application),
    Route("/api/applications/{cid}/doc/{name}", doc_file),
    Route("/api/applications/{cid}/doc/{name}/preview.png", doc_preview),
    Route("/api/certificates/{name}", certificate_file),
    Route("/api/upload", upload, methods=["POST"]),
    Route("/api/staged/{token}/preview.png", staged_preview),
    Route("/api/prefill", prefill, methods=["POST"]),
    Route("/api/registry", reg),
    Route("/api/findings/{fid:int}/review", review, methods=["POST"]),
    Route("/api/audit", audit),
]

registry.init()
app = Starlette(routes=routes, middleware=[Middleware(PasswordGate)])
