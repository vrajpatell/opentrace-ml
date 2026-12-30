"""Stateless FastAPI host. Discard request workers after one bounded computation."""

import asyncio
import hmac
import multiprocessing as mp
import os
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .contract import Card, Case, envelope

STATIC = Path(__file__).parent / "dist"
LIMIT = 524288
SLOTS = BoundedSemaphore(2)
PRIVATE = os.getenv("LASTMILE_PRIVATE") == "1"
TOKEN = os.getenv("LASTMILE_ACCESS_TOKEN", "")
if PRIVATE and (len(TOKEN) < 32 or os.getenv("SPACE_ID")):
    raise RuntimeError("Private mode needs a separate controlled host and a strong access token.")
mp.set_forkserver_preload(["apps.lastmile.adapter"])
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def failure(message, code):
    return JSONResponse(
        envelope({}, {"source": "dashboard"}, status="error", warnings=[message]), status_code=code
    )


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return failure("Check dataset, coordinates, units and options.", 422)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "geolocation=()",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'none'",
        }
    )
    return response


def worker(pipe, case, upload):
    try:
        from .adapter import dashboard
        from .traces import analyze, parse_upload

        if upload:
            raw, fmt, card = upload
            trace = analyze(parse_upload(raw, fmt), card)
            response = envelope(
                {"trace": trace},
                {"source": "private upload", "synthetic": False},
                warnings=["No approved road graph for private uploads. Matching is unavailable."],
            )
        else:
            response = dashboard(case)
        pipe.send((200, response))
    except Exception:  # noqa: BLE001 - never expose private payloads or engine errors
        pipe.send((422 if upload else 503, None))
    finally:
        pipe.close()


def execute(case=None, upload=None, timeout=10):
    if not SLOTS.acquire(blocking=False):
        return failure("Both CPU workers are busy. Retry shortly.", 429)
    ctx = mp.get_context(os.getenv("LASTMILE_WORKER", "forkserver"))
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(child, case, upload))
    try:
        process.start()
        child.close()
        if not parent.poll(timeout):
            return failure("Processing limit reached.", 504)
        code, body = parent.recv()
        if code != 200:
            return failure(
                "Invalid or unsupported trip."
                if upload
                else "Engine unavailable. Check configuration.",
                code,
            )
        return JSONResponse(body)
    except (EOFError, OSError, ValueError):
        return failure("Unable to process this case.", 503)
    finally:
        child.close()
        parent.close()
        if process.pid:
            process.join(0.1)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        SLOTS.release()


async def read_bounded(request, limit):
    buf = bytearray()
    try:
        async with asyncio.timeout(12):
            async for chunk in request.stream():
                if len(buf) + len(chunk) > limit:
                    raise HTTPException(413, "Request too large")
                buf.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "Upload timed out") from None
    return buf


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/readyz")
def ready():
    from .adapter import REPORT, fieldkit_enabled

    if not REPORT.is_file() or not (STATIC / "index.html").is_file():
        raise HTTPException(503, "Missing application assets")
    if fieldkit_enabled():
        try:
            from .real_map import warm

            warm()
        except (ImportError, LookupError, OSError, ValueError):
            raise HTTPException(503, "Missing map data") from None
    return {"status": "ready"}


@app.get("/api/config")
def config():
    from .adapter import ADDRESSES, fieldkit_enabled

    settings = {
        "private": PRIVATE,
        "addresses": ADDRESSES,
        "engine": os.getenv("LASTMILE_BACKEND", "lastmile"),
        "site": None,
    }
    if fieldkit_enabled():
        try:
            from . import real_map
        except ImportError:
            return settings
        settings.update(site=real_map.SITE, addresses=real_map.ADDRESSES)
    return settings


@app.get("/api/basemap")
def basemap():
    """Open map data for the background. It is the same for everyone and holds no request."""
    from .adapter import fieldkit_enabled

    if not fieldkit_enabled():
        raise HTTPException(404, "No basemap for this backend")
    try:
        from .real_map import basemap as build

        return JSONResponse(build())
    except (ImportError, LookupError, OSError, ValueError):
        raise HTTPException(503, "Missing map data") from None


@app.post("/api/case")
async def run(request: Request):
    try:
        case = Case.model_validate_json(await read_bounded(request, 8192))
    except ValidationError:
        return failure("Invalid operation, dataset or inputs.", 422)
    return await run_in_threadpool(execute, case)


@app.post("/api/upload/{fmt}")
async def upload(fmt: str, request: Request):
    if not PRIVATE:
        raise HTTPException(403, "Uploads disabled")
    if not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), ("Bearer " + TOKEN).encode()
    ):
        raise HTTPException(401, "Access denied")
    if request.headers.get("x-trip-consent") != "distance_audit" or fmt not in (
        "csv",
        "geojson",
        "gpx",
    ):
        raise HTTPException(400, "Consent and supported format required")
    try:
        card = Card.model_validate_json(request.headers.get("x-rate-card", "{}"))
    except ValidationError:
        return failure("Invalid rate card.", 422)
    buf = await read_bounded(request, LIMIT)
    try:
        return await run_in_threadpool(execute, None, (buf, fmt, card))
    finally:
        buf[:] = bytes(len(buf))


app.mount("/", StaticFiles(directory=STATIC, html=True, check_dir=False), name="ui")
