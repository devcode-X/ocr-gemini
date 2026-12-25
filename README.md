# 👁️ ocr-gemini

The OCR interface sends only the first page of an approved PDF to Gemini. The limit is 10 MiB. Avoid confidential invoices and review the extracted fields before use.

> **See what others miss** — A document OCR pipeline that harnesses Google Gemini Vision to extract text and structure from images with LLM-grade accuracy.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Gemini_Vision_API-8E75B2?style=for-the-badge&logo=google&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)

---

## 📖 Overview

**ocr-gemini** is a Python-based OCR (Optical Character Recognition) pipeline that uses the **Google Gemini Vision API** to extract text from images and scanned documents. By routing images through Gemini's multimodal LLM, it goes far beyond traditional OCR engines — understanding context, preserving layout semantics, and handling handwritten, degraded, or multi-language documents with remarkable accuracy.

---

## ✨ Key Features

- 🧠 **LLM-powered OCR** — Uses Gemini Vision for context-aware, high-accuracy text extraction (not just pixel-level pattern matching)
- 🖼️ **Multi-format input** — Supports PNG, JPG, PDF pages, and scanned document images
- 📐 **Structure-aware extraction** — Preserves tables, headings, and multi-column layouts in output
- 🌍 **Multilingual support** — Inherits Gemini's broad language understanding capabilities
- ⚡ **Batch processing** — Process entire directories of documents in one run
- 💾 **Flexible output** — Extracted text saved as `.txt` or structured `.json`

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Vision AI | Google Gemini Vision API (`google-generativeai`) |
| Image Processing | Pillow (PIL) |
| PDF Handling | `pdf2image` / `PyMuPDF` |
| Output Formats | Plain text, JSON |

---

## 🚀 Quick Start

### Prerequisites

- **Python** 3.10+
- A **Google AI Studio** API key with Gemini access → [Get one here](https://aistudio.google.com/app/apikey)

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/devcode-X/ocr-gemini.git
cd ocr-gemini

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configure API Key

```bash
# Create a .env file in the project root
echo "GEMINI_API_KEY=your_api_key_here" > .env
```

### Run the OCR Pipeline

```bash
# Extract text from a single image
python ocr.py --input docs/sample.png

# Batch process a directory
python ocr.py --input docs/ --output results/

# Output as structured JSON
python ocr.py --input docs/sample.png --format json
```

---

## 📁 Folder Structure

```
ocr-gemini/
├── ocr.py                  # Main entry point
├── pipeline/
│   ├── loader.py           # Image/PDF loading and preprocessing
│   ├── gemini_client.py    # Gemini Vision API wrapper
│   └── exporter.py         # Output formatting (txt / json)
├── docs/                   # Sample input documents
├── results/                # Extracted text output (git-ignored)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🧪 Example Output

**Input:** A scanned invoice image

**Output (`results/invoice.json`):**
```json
{
  "source": "invoice.png",
  "extracted_text": "Invoice #1042\nDate: Oct 12, 2025\nTotal: $4,200.00",
  "confidence": "high"
}
```

---

## 👤 Author

**Devansh Awasthi** · [@devcode-X](https://github.com/devcode-X)
