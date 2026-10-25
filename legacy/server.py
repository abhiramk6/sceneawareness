import os
import time
import base64
import io
from pathlib import Path
from typing import List, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from PIL import Image

# Import your existing pipeline
# Ensure main.py is in the same directory or python path
try:
    from main3 import process
except ImportError:
    print("Warning: 'main.py' not found. Mocking process function for testing.")


    def process(image_path, question, model_name):
        return f"Mock response. Image: {image_path}, Q: {question}"

app = FastAPI()

# Setup paths
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Templates
templates = Jinja2Templates(directory=BASE_DIR)


class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]]
    image_filename: str
    model: str = "gemini-2.5-flash"


class UploadResponse(BaseModel):
    filename: str
    url: str


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serves the HTML page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_image(data: Dict[str, str]):
    """
    Receives a base64 encoded image (from webcam or upload),
    saves it to disk, and returns the filename.
    """
    try:
        image_data = data.get("image")
        if not image_data:
            raise HTTPException(status_code=400, detail="No image data provided")

        # Remove header if present (e.g., "data:image/png;base64,...")
        if "," in image_data:
            image_data = image_data.split(",")[1]

        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))

        # Save to disk
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"scene_{ts}.png"
        save_path = UPLOAD_DIR / filename
        image.save(save_path, format="PNG")

        return {"filename": filename, "path": str(save_path)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    Handles the chat logic.
    1. Reconstructs context from history.
    2. Calls the existing process() function.
    """
    if not request.image_filename:
        return {"answer": "Please capture or upload an image first."}

    image_path = UPLOAD_DIR / request.image_filename
    if not image_path.exists():
        return {"answer": "Error: Image file not found on server."}

    # Build context similar to the Gradio app
    context_lines = []
    for msg in request.history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            context_lines.append(f"User: {content}")
        elif role == "assistant":
            context_lines.append(f"Assistant: {content}")

    context_text = "\n".join(context_lines)

    full_prompt = (
        "You are assisting the user about the same scene across multiple turns. "
        "Use the conversation so far as context, but always describe what you see.\n\n"
        "Conversation so far:\n"
        f"{context_text}\n\n"
        f"User's new question: {request.message}"
    )

    try:
        # Call the actual pipeline
        answer = process(
            image_path=str(image_path),
            question=full_prompt,
            model_name=request.model
        )
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Error processing request: {str(e)}"}


if __name__ == "__main__":
    import uvicorn

    # Check keys
    if "GEMINI_API_KEY" not in os.environ:
        print("⚠️  WARNING: GEMINI_API_KEY is not set.")

    uvicorn.run(app, host="127.0.0.1", port=8000)