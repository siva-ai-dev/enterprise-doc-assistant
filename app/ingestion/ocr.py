"""OCR helpers for scanned PDFs and images (Tesseract + Poppler)."""
from pathlib import Path

import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageOps

from app.config import get_settings


def _preprocess(img: Image.Image) -> Image.Image:
    """Light cleanup that noticeably improves Tesseract accuracy on scans."""
    img = ImageOps.exif_transpose(img)
    img = ImageOps.grayscale(img)
    img = ImageOps.autocontrast(img)
    # Upscale small images; Tesseract works best around 300 DPI.
    if min(img.size) < 1000:
        img = img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
    return img


def ocr_image(img: Image.Image) -> str:
    s = get_settings()
    return pytesseract.image_to_string(_preprocess(img), lang=s.ocr_lang)


def ocr_image_file(path: Path) -> str:
    with Image.open(path) as img:
        frames = []
        # Multi-page TIFFs have several frames.
        for i in range(getattr(img, "n_frames", 1)):
            img.seek(i)
            frames.append(ocr_image(img.copy()))
    return "\n\n".join(frames)


def ocr_pdf_page(path: Path, page_number: int) -> str:
    """OCR a single 1-based PDF page."""
    s = get_settings()
    images = convert_from_path(
        str(path), dpi=s.ocr_dpi, first_page=page_number, last_page=page_number
    )
    return "\n".join(ocr_image(img) for img in images)
