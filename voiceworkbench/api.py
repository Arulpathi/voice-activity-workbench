"""Bounded private/local API; no user audio persistence or external inference."""

import asyncio
import math
from fastapi import FastAPI, Header, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from .audio import MAX_BYTES
from .service import GATE, export, run_analysis

app = FastAPI(title="Voice Activity Workbench API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/v1/analysis")
async def analysis(
    request: Request,
    authorized: str | None = Header(default=None, alias="X-Recording-Authorized"),
    separated: bool = Query(default=False),
    threshold: float = Query(default=0.5, ge=0.3, le=0.85),
):
    if authorized != "true":
        raise HTTPException(403, "Confirm recording authorization.")
    if not math.isfinite(threshold):
        raise HTTPException(422, "Invalid threshold.")
    if request.headers.get("content-type", "").split(";")[0].strip().lower() not in (
        "audio/wav",
        "audio/x-wav",
    ):
        raise HTTPException(
            415, "Send 16-bit PCM WAV bytes with Content-Type: audio/wav."
        )
    length = request.headers.get("content-length")
    if length:
        try:
            count = int(length)
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length.") from None
        if count < 1 or count > MAX_BYTES:
            raise HTTPException(413, "WAV exceeds allowed size.")
    if not GATE.acquire(blocking=False):
        raise HTTPException(429, "Inference worker busy.", headers={"Retry-After": "2"})
    try:
        buf = bytearray()
        try:
            async with asyncio.timeout(15):
                async for chunk in request.stream():
                    if len(buf) + len(chunk) > MAX_BYTES:
                        raise HTTPException(413, "WAV exceeds allowed size.")
                    buf.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, "Upload timed out.") from None
        try:
            result = await run_in_threadpool(
                run_analysis,
                bytes(buf),
                separated=separated,
                threshold=threshold,
                acquired=True,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except (RuntimeError, OSError):
            raise HTTPException(503, "Model unavailable.") from None
        return export(result)
    finally:
        GATE.release()
