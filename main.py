"""
FastAPI backend for Survey Form Builder.

Endpoints:
  POST /upload         — accepts .xlsx, returns full workbook schema JSON (cached)
  POST /upload-stream  — same but streams SSE progress events
  GET  /health         — liveness check
"""

import asyncio
import json
import logging
import os
import tempfile
import threading
import warnings
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pipeline import process_excel_file

warnings.filterwarnings("ignore", message="Cannot parse header or footer")

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Survey Form Builder API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


def _save_upload(file: UploadFile) -> str:
    suffix = Path(file.filename or "upload.xlsx").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        return tmp.name


async def _read_upload_to_path(file: UploadFile, tmp_path: str) -> None:
    content = await file.read()
    with open(tmp_path, "wb") as f:
        f.write(content)


@app.post("/upload")
async def upload_excel(file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Only .xlsx files are supported.")

    tmp_path = _save_upload(file)
    try:
        await _read_upload_to_path(file, tmp_path)
        return process_excel_file(tmp_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        os.unlink(tmp_path)


@app.post("/upload-stream")
async def upload_stream(file: UploadFile = File(...)):
    """Stream sheet-by-sheet progress via Server-Sent Events."""
    if not file.filename or not file.filename.endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Only .xlsx files are supported.")

    tmp_path = _save_upload(file)
    await _read_upload_to_path(file, tmp_path)

    async def event_stream():
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_progress(evt: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, evt)

        def run_pipeline() -> None:
            try:
                result = process_excel_file(tmp_path, on_progress=on_progress)
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "complete", "result": result}
                )
            except Exception as e:
                logger.exception("Pipeline failed")
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "error", "message": str(e)}
                )
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        threading.Thread(target=run_pipeline, daemon=True).start()

        while True:
            evt = await queue.get()
            yield f"data: {json.dumps(evt)}\n\n"
            if evt.get("type") in ("complete", "error"):
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
