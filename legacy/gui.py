#!/usr/bin/env python3
"""
gui.py

Simple GUI for:
  - Uploading an image or taking a live photo (webcam)
  - Asking multi-turn questions about the scene (chat style)
  - Getting an answer from the existing pipeline (SAM + depth + Gemini)

Run:
  GEMINI_API_KEY=your_key_here python gui.py
"""

import os
import time
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import gradio as gr
from PIL import Image

# Import your existing pipeline
from main import process  # process(image_path: str, question: str, model_name: str = "gemini-2.5-flash") -> str


BASE_DIR = Path(__file__).resolve().parent


def check_api_key() -> Optional[str]:
    """
    Basic check for the Gemini API key. Returns an error message if missing,
    otherwise None.
    """
    if "GEMINI_API_KEY" not in os.environ and "GOOGLE_API_KEY" not in os.environ:
        return (
            "❌ GEMINI_API_KEY / GOOGLE_API_KEY not set.\n\n"
            "Set one of these environment variables before running the app."
        )
    return None


def save_image_to_cwd(image: Image.Image) -> str:
    """
    Save the image into the current directory (next to gui.py)
    and return the saved path.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"scene_{ts}.png"
    save_path = BASE_DIR / filename
    image.save(save_path, format="PNG")
    print(f"[GUI] Saved input image to: {save_path}")
    return str(save_path)


def handle_new_image(image: Image.Image) -> Optional[str]:
    """
    Called when the user uploads/captures a new image.
    Saves it to the current directory and returns its path
    (to be stored in gr.State).
    """
    if image is None:
        return None
    return save_image_to_cwd(image)


def chat_scene_qa(
    message: str,
    history: List[Dict[str, Any]],
    image_path: Optional[str],
    model_name: str,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Gradio chat callback.

    Inputs:
      - message: latest user message (string)
      - history: list of messages, each like {"role": "user"/"assistant", "content": str}
      - image_path: path to the current scene image (saved in CWD)
      - model_name: Gemini model name

    Returns:
      - updated history (messages format)
      - empty string (to clear the message textbox)
    """
    if history is None:
        history = []

    # Normalize history just in case
    norm_history: List[Dict[str, Any]] = []
    for msg in history:
        # If old tuple format somehow sneaks in, convert it
        if isinstance(msg, (list, tuple)) and len(msg) == 2:
            user, bot = msg
            norm_history.append({"role": "user", "content": str(user)})
            norm_history.append({"role": "assistant", "content": str(bot)})
        elif isinstance(msg, dict):
            if "role" in msg and "content" in msg:
                norm_history.append(
                    {"role": str(msg["role"]), "content": str(msg["content"])}
                )
    history = norm_history

    # Check API key
    key_error = check_api_key()
    if key_error:
        # Add user message + error response to history
        if message:
            history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": key_error})
        return history, ""

    # Ensure we have an image
    if not image_path:
        if message:
            history.append({"role": "user", "content": message})
        history.append(
            {
                "role": "assistant",
                "content": "Please upload or capture an image first (left panel).",
            }
        )
        return history, ""

    message = (message or "").strip()
    if not message:
        history.append(
            {
                "role": "assistant",
                "content": "Please type a question.",
            }
        )
        return history, ""

    # Build conversation context for multi-turn reasoning
    context_lines: List[str] = []
    for m in history:
        role = m.get("role", "")
        content = m.get("content", "")
        if not content:
            continue
        if role == "user":
            context_lines.append(f"User: {content}")
        elif role == "assistant":
            context_lines.append(f"Assistant: {content}")

    context_text = "\n".join(context_lines)

    full_question = (
        "You are assisting the user about the same scene across multiple turns. "
        "Use the conversation so far as context, but always describe what you see.\n\n"
        "Conversation so far:\n"
        f"{context_text}\n\n"
        f"User's new question: {message}"
    )

    # Add the new user message
    history.append({"role": "user", "content": message})

    try:
        answer = process(
            image_path=image_path,
            question=full_question,
            model_name=model_name,
        )
    except Exception as e:
        answer = f"Error while processing the image: `{e}`"

    # Add assistant answer
    history.append({"role": "assistant", "content": answer})

    return history, ""  # clear the input box


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="3D Scene Q&A (SAM + Depth + Gemini)") as demo:
        gr.Markdown(
            """
# 🧠 3D Scene Q&A Assistant

1. Upload an image **or** use your **webcam** (left panel).
2. Ask questions in the chat (right panel), e.g.:
   - *"Is there any obstacle in front of the person?"*
   - *"Is the path ahead clear?"*
3. You can ask **follow-up questions** about the same scene.

Under the hood:
- SAM segmentation (HuggingFace, CPU)
- Depth estimation (`Intel/dpt-large`, CPU)
- Gemini (multimodal scene reasoning)
            """
        )

        # State to remember the last image path so user can chat multiple times
        image_path_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="Image (Upload or Webcam)",
                    sources=["webcam", "upload"],  # webcam first; upload also available
                    type="pil",
                    image_mode="RGB",
                )
                model_input = gr.Dropdown(
                    label="Gemini Model",
                    choices=["gemini-2.5-flash", "gemini-2.5-pro"],
                    value="gemini-2.5-flash",
                )
                gr.Markdown(
                    "If webcam doesn't appear, make sure your browser has permission "
                    "to use the camera and try opening this UI in Chrome."
                )

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Scene Chat",
                    height=400,
                )
                msg_box = gr.Textbox(
                    label="Your question",
                    placeholder="Ask something about the scene...",
                    lines=3,
                )
                with gr.Row():
                    submit_btn = gr.Button("Ask", variant="primary")
                    clear_btn = gr.Button("Clear Chat")

        # When a new image is provided, save to CWD and update the state
        image_input.change(
            fn=handle_new_image,
            inputs=image_input,
            outputs=image_path_state,
        )

        # Ask button -> chat handler
        submit_btn.click(
            fn=chat_scene_qa,
            inputs=[msg_box, chatbot, image_path_state, model_input],
            outputs=[chatbot, msg_box],
        )

        # Clear the chat (but keep the last image so user can keep asking)
        clear_btn.click(
            fn=lambda: ([], ""),
            inputs=None,
            outputs=[chatbot, msg_box],
        )

    return demo


if __name__ == "__main__":
    err = check_api_key()
    if err:
        print(err)

    demo = build_interface()
    demo.launch(server_name="127.0.0.1", server_port=7860)
    # or simply: demo.launch()

