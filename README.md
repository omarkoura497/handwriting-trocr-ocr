# English Handwriting OCR (TrOCR Fine-Tuning + Web UI)

[![Launch OCR UI in Colab](https://img.shields.io/badge/Launch%20OCR%20UI-Google%20Colab-orange?logo=googlecolab)](https://colab.research.google.com/github/omarkoura497/handwriting-trocr-ocr/blob/main/Launch_OCR_UI.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarkoura497/handwriting-trocr-ocr/blob/main/Handwriting_TrOCR_Colab.ipynb)

End-to-end handwritten text recognition (HTR) pipeline fine-tuning **`microsoft/trocr-base-handwritten`** on student handwritten **Neural Networks paragraphs** and **math equations**, complete with an interactive **Gradio Web UI** to upload photos and test the model.

---

## Results (Writer-Disjoint Test Set — 423 Lines)

| Subset | Test Lines | Baseline CER | Fine-Tuned CER | Baseline WER | Fine-Tuned WER |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All** | 423 | `15.27%` | **`3.52%`** | `51.12%` | **`5.45%`** |
| **Paragraphs** | 335 | `11.15%` | **`3.68%`** | `39.54%` | **`5.99%`** |
| **Math Equations** | 88 | `47.78%` | **`2.27%`** | `125.00%` | **`1.96%`** |

![Training Curves](results/training_curves.png)

---

## Repository Structure

```text
handwriting-trocr-ocr/
├── Handwriting_TrOCR_Colab.ipynb   # Full Colab pipeline (preprocess -> align -> train -> eval -> Gradio UI)
├── app.py                          # Standalone Gradio Web UI for uploading photos & running OCR
├── preprocessing.py                # Page light normalization, deskewing, ruled-line removal & line splitting
├── requirements.txt                # Python dependencies
└── results/
    ├── training_curves.png         # Loss, CER, and WER curves over 8 epochs
    ├── augmentation_examples.png   # Sample training augmentations
    ├── results.csv                 # Baseline vs. fine-tuned test metrics
    └── training_history.csv        # Per-epoch validation metrics
```

---

## Quick Start: Test the Model with the Web UI

### Option 1 — Run the UI Directly on Google Colab (Easiest, Free GPU)
1. Click the **Open in Colab** badge above (or open `Handwriting_TrOCR_Colab.ipynb` from your Drive).
2. Run **Cell 1** (mount Google Drive), **Cell 2** (preprocessing helpers), and the **Gradio Web UI cell** at the bottom of the notebook.
3. Click the generated `https://xxxx.gradio.live` link to upload handwritten photos and see the model's response immediately!

### Option 2 — Run Locally on Your Computer
```bash
git clone https://github.com/omarkoura497/handwriting-trocr-ocr.git
cd handwriting-trocr-ocr
pip install -r requirements.txt
```

Download your trained `best_model/` folder from Google Drive (`MyDrive/htr_project/best_model`) into the repository root (the `1.2 GB` weights file exceeds GitHub's 100 MB limit, so it is not committed to git), then launch the UI:

```bash
python app.py
```

*(If `./best_model` is not present, `app.py` automatically falls back to pretrained `microsoft/trocr-base-handwritten`, or you can pass a custom path via `MODEL_DIR=/path/to/best_model python app.py`.)*

---

## Pipeline Overview
1. **Preprocessing (`preprocessing.py`):** Fixes EXIF rotation, removes uneven shadows (`normalize_light`), strips ruled notebook lines (`ink_mask`), auto-rotates/deskews pages (`fix_orientation_and_skew`), and segments text lines (`split_lines`).
2. **Dataset Alignment:** Matches segmented lines against the official course paragraph and math reference texts using monotone dynamic-programming alignment, with a writer-disjoint 80/10/10 train/val/test split (167 writers, 4,075 aligned lines).
3. **Fine-Tuning:** Fine-tunes `microsoft/trocr-base-handwritten` in FP16 for 8 epochs with line-level data augmentation (`lr=3e-5`, batch size 8, linear warmup/decay).
4. **Interactive UI (`app.py`):** Upload JPG/PNG/HEIC photos in **Full Page** or **Single Line** mode, adjust beam search width and short-line noise filtering, and inspect both the cleaned page preview and recognized text.
