"""Simple Gradio Web UI to upload handwritten photos and test the fine-tuned TrOCR model."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from preprocessing import fix_orientation_and_skew, load_page, normalize_light, split_lines

DEFAULT_LOCAL_MODEL = Path("./best_model")
FALLBACK_MODEL = "microsoft/trocr-base-handwritten"
MAX_NEW_TOKENS = 96

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_model_source() -> tuple[str, str]:
    """Use MODEL_DIR env var or ./best_model if present, else fallback to pretrained TrOCR."""
    env_dir = os.environ.get("MODEL_DIR", "").strip()
    if env_dir:
        return env_dir, f"Loaded model from `MODEL_DIR`: `{env_dir}` ({DEVICE.upper()})"
    if (DEFAULT_LOCAL_MODEL / "config.json").exists():
        return (
            str(DEFAULT_LOCAL_MODEL),
            f"Loaded fine-tuned checkpoint from `./best_model` ({DEVICE.upper()})",
        )
    return (
        FALLBACK_MODEL,
        f"`./best_model` not found — running pretrained `{FALLBACK_MODEL}` ({DEVICE.upper()}). "
        "Download `best_model/` from Google Drive (`MyDrive/htr_project/best_model`) to use your fine-tuned weights.",
    )


MODEL_SOURCE, MODEL_STATUS = resolve_model_source()
processor = TrOCRProcessor.from_pretrained(MODEL_SOURCE)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_SOURCE).to(DEVICE).eval()


@torch.inference_mode()
def read_lines(imgs: list[np.ndarray], beams: int = 4, batch_size: int = 16) -> list[str]:
    if not imgs:
        return []
    outputs: list[str] = []
    for i in range(0, len(imgs), batch_size):
        batch = [Image.fromarray(arr).convert("RGB") for arr in imgs[i : i + batch_size]]
        pixel_values = processor(images=batch, return_tensors="pt").pixel_values.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            generated_ids = model.generate(
                pixel_values, max_new_tokens=MAX_NEW_TOKENS, num_beams=int(beams)
            )
        outputs.extend(processor.batch_decode(generated_ids, skip_special_tokens=True))
    return outputs


def run_ocr(image: Image.Image | None, mode: str, beams: int, min_chars: int):
    if image is None:
        return "Please upload an image first.", None, ""

    if mode == "Single Line":
        gray = load_page(image, max_side=1600)
        preds = read_lines([gray], beams=beams, batch_size=1)
        text = preds[0].strip() if preds else ""
        return text, Image.fromarray(gray), "Processed 1 line (Single Line mode)."

    # Full Page mode
    gray = load_page(image)
    cleaned = fix_orientation_and_skew(normalize_light(gray))
    line_imgs = split_lines(cleaned)
    if not line_imgs:
        return (
            "No text lines detected. Try switching to 'Single Line' mode or uploading a clearer photo.",
            Image.fromarray(cleaned),
            "0 lines detected.",
        )

    raw_preds = read_lines(line_imgs, beams=beams)
    kept = [t.strip() for t in raw_preds if len(t.strip()) >= int(min_chars)]
    transcript = "\n".join(kept)
    summary = f"Detected {len(line_imgs)} line(s), kept {len(kept)} line(s) (min_chars={int(min_chars)}, beams={int(beams)})."
    return transcript, Image.fromarray(cleaned), summary


with gr.Blocks(title="Handwriting TrOCR — OCR Tester") as demo:
    gr.Markdown(
        f"""
        # Handwriting TrOCR — OCR Tester
        Upload a photo of handwritten English paragraphs or math equations and get the transcribed text.

        **Model Status:** {MODEL_STATUS}
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="Upload Handwritten Photo (JPG / PNG / HEIC)",
                height=380,
            )
            mode_radio = gr.Radio(
                choices=["Full Page", "Single Line"],
                value="Full Page",
                label="Input Mode",
            )
            with gr.Row():
                beams_slider = gr.Slider(
                    minimum=1, maximum=4, value=4, step=1, label="Beam Search Width"
                )
                min_chars_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=4,
                    step=1,
                    label="Min Characters per Line (noise filter)",
                )
            run_btn = gr.Button("Transcribe Image", variant="primary")

        with gr.Column(scale=1):
            text_output = gr.Textbox(
                label="Recognized Text",
                lines=16,
                placeholder="Model transcription will appear here...",
            )
            status_output = gr.Markdown("")
            cleaned_preview = gr.Image(
                type="pil",
                label="Cleaned & Deskewed Page Preview",
                height=260,
            )

    run_btn.click(
        fn=run_ocr,
        inputs=[image_input, mode_radio, beams_slider, min_chars_slider],
        outputs=[text_output, cleaned_preview, status_output],
    )

if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(share=share)
