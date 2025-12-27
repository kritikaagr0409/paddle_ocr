import os
import uuid
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

from extract_tables_paddle import (
    parse_attendance_paddle,
    parse_scores_paddle
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="OCR Table Extraction API")


@app.post("/extract/attendance")
async def extract_attendance_api(file: UploadFile = File(...)):
    ext = file.filename.split(".")[-1]
    file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}.{ext}")

    with open(file_path, "wb") as f:
        f.write(await file.read())

    try:
        data = parse_attendance_paddle(file_path)
        return JSONResponse(content=data)
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )
    finally:
        os.remove(file_path)


@app.post("/extract/scores")
async def extract_scores_api(file: UploadFile = File(...)):
    ext = file.filename.split(".")[-1]
    file_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}.{ext}")

    with open(file_path, "wb") as f:
        f.write(await file.read())

    try:
        data = parse_scores_paddle(file_path)
        return JSONResponse(content=data)
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )
    finally:
        os.remove(file_path)
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def root():
    return {
        "status": "OK",
        "message": "OCR API is running",
        "docs": "http://127.0.0.1:8000/docs"
    }
