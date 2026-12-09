"""Web app: JSON API + a single-page workbench for the seven use cases. Run: python run.py"""
from __future__ import annotations

import base64
import binascii
import io
import json
import re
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

from . import samplepack, certificate, config, intake, itsm, legal, llm, meetlog, photos, pipeline, registry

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
    return _json({"llm": llm.provider_info(), "ocr": intake.HAS_TESSERACT, "uploads": config.ALLOW_UPLOADS, "preload": config.PRELOAD_SAMPLES,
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


async def examples(_: Request):
    return _json({"examples": pipeline.examples()})


async def example_other(req: Request):
    """One-click examples for the other cases: the same files as the sample pack, loaded as if uploaded."""
    kind, name = req.path_params["kind"], req.path_params["name"]
    S = config.SAMPLES_DIR
    try:
        if kind == "photo":
            claims = {c["claim_id"][-4:]: c for c in json.loads((S / "photos/inbox/claims.json").read_text(encoding="utf-8"))}
            c = claims[name]
            f = c["photos"][0]
            return _json(photos.save_upload(f, (S / "photos/inbox" / f).read_bytes(), c["plate"]))
        if kind == "damage":    # four vehicles from the archive, one claim each
            arch = json.loads((S / "photos/archive/claims.json").read_text(encoding="utf-8"))
            made = []
            for c in arch[:4]:
                cid = ""
                for f in c["photos"]:
                    cid = photos.save_upload(f, (S / "photos/archive" / f).read_bytes(), c["plate"], cid)["claim_id"]
                made.append(cid)
            return _json({"claims": made})
        if kind == "meeting":
            f = {"steering": "document-ai-pilot-steering.vtt", "backlog": "claims-backlog-weekly.vtt"}[name]
            return _json(meetlog.save_upload(f, (S / "meetings" / f).read_bytes()))
        if kind == "legal":
            f = {"decision-47": "draft-decision-47.txt", "rule-cm-03": "draft-rule-cm-03.txt"}[name]
            return _json(legal.save_draft((S / "acts/drafts" / f).read_text(encoding="utf-8")))
        if kind == "tickets":
            return _json(await run_in_threadpool(itsm.save_tickets, "example.csv", samplepack.tickets_csv_short().encode("utf-8")))
        if kind == "thread":
            raw = samplepack.thread_text().split("\n", 1)
            return _json(itsm.save_thread(raw[1], raw[0]))
    except (KeyError, FileNotFoundError) as e:
        return _err(e, 404)
    except ValueError as e:
        return _err(e, 400)
    return _json({"error": "unknown example"}, 404)


async def example_stage(req: Request):
    try:
        return _json(await run_in_threadpool(pipeline.stage_example, req.path_params["cid"]))
    except KeyError as e:
        return _err(e, 404)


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


# ---------------------------------------------------------------- UC 06 MeetLog
async def meetings(_: Request):
    return _json({"meetings": meetlog.list_meetings()})


async def meeting(req: Request):
    try:
        return _json(meetlog.get(req.path_params["mid"]))
    except KeyError as e:
        return _err(e, 404)


async def meeting_upload(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled in this public demo - use the sample meetings"}, 403)
    try:
        return _json(meetlog.save_upload(req.query_params.get("filename", "transcript.vtt"), await req.body()))
    except ValueError as e:
        return _err(e, 400)


async def meeting_draft(req: Request):
    try:
        return _json(await heavy(meetlog.draft, req.path_params["mid"], req.query_params.get("actor", "meeting.owner")))
    except KeyError as e:
        return _err(e, 404)
    except Exception as e:
        return _err(e)


async def meeting_approve(req: Request):
    body = await req.json()
    try:
        return _json(meetlog.approve(req.path_params["mid"], body.get("protocol") or {}, body.get("comment", ""),
                                     body.get("reviewer") or "meeting.owner"))
    except KeyError as e:
        return _err(e, 404)
    except ValueError as e:
        return _err(e, 400)


async def meeting_export(req: Request):
    mid, fmt = req.path_params["mid"], req.path_params["fmt"]
    try:
        stem = re.sub(r"[^A-Za-z0-9-]+", "-", mid.split(":", 1)[-1].rsplit(".", 1)[0])
        if fmt == "pdf":
            return Response(meetlog.export_pdf(mid), media_type="application/pdf",
                            headers={"content-disposition": f'inline; filename="{stem}-protocol.pdf"'})
        if fmt == "md":
            return Response(meetlog.export_markdown(mid), media_type="text/markdown; charset=utf-8",
                            headers={"content-disposition": f'attachment; filename="{stem}-protocol.md"'})
        if fmt == "csv":
            return Response(meetlog.export_actions_csv(mid), media_type="text/csv; charset=utf-8",
                            headers={"content-disposition": f'attachment; filename="{stem}-actions.csv"'})
        return _json({"error": "unknown format"}, 404)
    except KeyError as e:
        return _err(e, 404)
    except PermissionError as e:
        return _err(e, 409)


# ---------------------------------------------------------------- UC 03 · 04 incident photos
async def photos_report(_: Request):
    return _json(await run_in_threadpool(photos.report))


async def photos_batch(req: Request):
    return _json(photos.start_batch(req.query_params.get("actor", "claims.analyst")))


async def photos_inbox(_: Request):
    return _json({"claims": photos.inbox(), "archive": len(photos._archive_photos())})


async def photos_check(req: Request):
    try:
        return _json(await heavy(photos.check_claim, req.path_params["cid"], req.query_params.get("actor", "claims.expert")))
    except KeyError as e:
        return _err(e, 404)
    except Exception as e:
        return _err(e)


async def photos_claim(req: Request):
    try:
        return _json(photos.get_check(req.path_params["cid"]))
    except KeyError as e:
        return _err(e, 404)


async def photos_pair(req: Request):
    try:
        png = await run_in_threadpool(photos.pair_image, req.query_params["photo"], req.query_params["archive"])
        return Response(png, media_type="image/png")
    except KeyError as e:
        return _err(e, 404)


async def photos_file(req: Request):
    try:
        path = photos.resolve(req.path_params["rel"])
    except KeyError as e:
        return _err(e, 404)
    w = req.query_params.get("w")
    if w:
        def thumb():
            im = Image.open(path).convert("RGB")
            im.thumbnail((int(w), int(w)))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
            return buf.getvalue()
        return Response(await run_in_threadpool(thumb), media_type="image/jpeg",
                        headers={"cache-control": "max-age=3600"})
    return FileResponse(path)


async def photos_upload(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled in this public demo - use the sample claims"}, 403)
    try:
        return _json(photos.save_upload(req.query_params.get("filename", "photo.jpg"), await req.body(),
                                        req.query_params.get("plate", ""), req.query_params.get("claim", "")))
    except ValueError as e:
        return _err(e, 400)


async def photos_archive_add(req: Request):
    try:
        return _json(await run_in_threadpool(photos.add_to_archive, req.path_params["cid"],
                                             req.query_params.get("actor", "claims.expert")))
    except KeyError as e:
        return _err(e, 404)
    except ValueError as e:
        return _err(e, 400)


# ---------------------------------------------------------------- UC 07 legal acts
async def legal_drafts(_: Request):
    return _json({"drafts": legal.list_drafts(), "acts": len(legal.corpus())})


async def legal_paste(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled in this public demo - use the sample drafts"}, 403)
    try:
        return _json(legal.save_draft((await req.json()).get("text", "")))
    except ValueError as e:
        return _err(e, 400)


async def legal_corpus(_: Request):
    return _json({"acts": [{**a, "name": legal.act_name(a)} for a in legal.corpus()]})


async def legal_get(req: Request):
    try:
        return _json(legal.get(req.path_params["did"]))
    except KeyError as e:
        return _err(e, 404)


async def legal_analyse(req: Request):
    try:
        return _json(await heavy(legal.analyse, req.path_params["did"], req.query_params.get("actor", "legal.counsel")))
    except KeyError as e:
        return _err(e, 404)
    except Exception as e:
        return _err(e)


async def legal_export(req: Request):
    did = req.path_params["did"]
    try:
        return Response(legal.export_markdown(did), media_type="text/markdown; charset=utf-8",
                        headers={"content-disposition": f'attachment; filename="{did}-revised.md"'})
    except KeyError as e:
        return _err(e, 404)
    except PermissionError as e:
        return _err(e, 409)


# ---------------------------------------------------------------- UC 05 ITSM
async def itsm_chat(req: Request):
    body = await req.json()
    try:
        return _json(await heavy(itsm.chat, body.get("session"), body.get("text", ""), body.get("actor") or "insurer.staff"))
    except ValueError as e:
        return _err(e, 400)
    except Exception as e:
        return _err(e)


async def itsm_feedback(req: Request):
    try:
        return _json(itsm.feedback(req.path_params["sid"], bool((await req.json()).get("resolved"))))
    except ValueError as e:
        return _err(e, 400)


async def itsm_stats(_: Request):
    return _json(itsm.chat_stats())


async def itsm_replay(req: Request):
    return _json(itsm.start_replay(req.query_params.get("actor", "service.manager")))


async def itsm_report(_: Request):
    return _json(await run_in_threadpool(itsm.report))


async def itsm_forma4(req: Request):
    try:
        data, name = itsm.forma4_zip(req.path_params["name"])
    except KeyError as e:
        return _err(e, 404)
    except Exception:
        return _json({"error": "the archived file is damaged"}, 409)
    return Response(data, media_type="application/zip", headers={"content-disposition": f'attachment; filename="{name}"'})


async def itsm_summary(req: Request):
    try:
        return _json(await heavy(itsm.summarise, req.path_params["tid"]))
    except KeyError as e:
        return _err(e, 404)
    except Exception as e:
        return _err(e)


async def itsm_tickets_upload(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled in this public demo"}, 403)
    try:
        return _json(await run_in_threadpool(itsm.save_tickets, req.query_params.get("filename", "tickets.csv"), await req.body()))
    except ValueError as e:
        return _err(e, 400)


async def itsm_tickets_builtin(_: Request):
    return _json(await run_in_threadpool(itsm.use_builtin))


async def itsm_threads(_: Request):
    built = [{"id": t["id"], "subject": t["subject"], "messages": len(t["thread"]), "source": "built-in"}
             for t in itsm.tickets() if t.get("thread")]
    pasted = [{"id": t["id"], "subject": t["subject"], "messages": len(t["thread"]), "source": "pasted"}
              for t in itsm.threads()]
    return _json({"threads": built + pasted})


async def itsm_thread_paste(req: Request):
    if not config.ALLOW_UPLOADS:
        return _json({"error": "uploads are disabled in this public demo"}, 403)
    body = await req.json()
    try:
        return _json(itsm.save_thread(body.get("text", ""), body.get("subject", "")))
    except ValueError as e:
        return _err(e, 400)


async def sample_pack(_: Request):
    return Response(await run_in_threadpool(samplepack.build), media_type="application/zip",
                    headers={"content-disposition": 'attachment; filename="insurance-ai-demo-samples.zip"'})


async def itsm_recurring(_: Request):
    return _json({"clusters": await run_in_threadpool(itsm.recurring)})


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
    meetlog.init()
    photos.init()
    legal.init()
    itsm.init()
    itsm.JOB.update(running=False, done=0, total=0, error=None, started=None, finished=None)
    photos.JOB.update(running=False, done=0, total=0, started=None, finished=None, error=None)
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
    Route("/api/examples", examples),
    Route("/api/examples/{kind}/{name}", example_other, methods=["POST"]),
    Route("/api/examples/{cid}", example_stage, methods=["POST"]),
    Route("/api/meetings", meetings),
    Route("/api/meetings/upload", meeting_upload, methods=["POST"]),
    Route("/api/meetings/{mid}/draft", meeting_draft, methods=["POST"]),
    Route("/api/meetings/{mid}/approve", meeting_approve, methods=["POST"]),
    Route("/api/meetings/{mid}/export.{fmt}", meeting_export),
    Route("/api/meetings/{mid}", meeting),
    Route("/api/photos/report", photos_report),
    Route("/api/photos/batch", photos_batch, methods=["POST"]),
    Route("/api/photos/inbox", photos_inbox),
    Route("/api/photos/upload", photos_upload, methods=["POST"]),
    Route("/api/photos/pair.png", photos_pair),
    Route("/api/photos/file/{rel:path}", photos_file),
    Route("/api/photos/claims/{cid}/check", photos_check, methods=["POST"]),
    Route("/api/photos/claims/{cid}/archive", photos_archive_add, methods=["POST"]),
    Route("/api/photos/claims/{cid}", photos_claim),
    Route("/api/legal/drafts", legal_drafts),
    Route("/api/legal/drafts", legal_paste, methods=["POST"]),
    Route("/api/legal/corpus", legal_corpus),
    Route("/api/legal/{did}/analyse", legal_analyse, methods=["POST"]),
    Route("/api/legal/{did}/export.md", legal_export),
    Route("/api/legal/{did}", legal_get),
    Route("/api/itsm/chat", itsm_chat, methods=["POST"]),
    Route("/api/itsm/chat/{sid}/feedback", itsm_feedback, methods=["POST"]),
    Route("/api/itsm/stats", itsm_stats),
    Route("/api/itsm/replay", itsm_replay, methods=["POST"]),
    Route("/api/itsm/tickets", itsm_tickets_upload, methods=["POST"]),
    Route("/api/itsm/tickets/builtin", itsm_tickets_builtin, methods=["POST"]),
    Route("/api/itsm/agent/threads", itsm_threads),
    Route("/api/itsm/agent/threads", itsm_thread_paste, methods=["POST"]),
    Route("/api/samples.zip", sample_pack),
    Route("/api/itsm/report", itsm_report),
    Route("/api/itsm/forma4/{name}.zip", itsm_forma4),
    Route("/api/itsm/agent/summary/{tid}", itsm_summary),
    Route("/api/itsm/agent/recurring", itsm_recurring),
    Route("/api/registry", reg),
    Route("/api/findings/{fid:int}/review", review, methods=["POST"]),
    Route("/api/audit", audit),
]

registry.init()
meetlog.init()
photos.init()
legal.init()
itsm.init()
app = Starlette(routes=routes, middleware=[Middleware(PasswordGate)])
