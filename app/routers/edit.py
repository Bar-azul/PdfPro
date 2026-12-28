"""
Edit router — /api/edit/*
Watermark, digital signature, password protection, redaction.
"""

import asyncio
import time
from pathlib import Path

from fastapi import APIRouter, Depends, Request, File, Form, UploadFile

from ..middleware.rate_limit import limiter
from ..models.schemas import FileResult, RedactResult
from .auth import get_optional_user
from ..services.pdf_service import PDFService
from ..services.storage_service import StorageService
from ..utils.file_utils import PDF_ONLY, IMAGE_TYPES, make_file_response, validate_upload

router = APIRouter()


def _is_pro(user): return user is not None and user.get("plan") in ("pro", "enterprise")


def _hex_to_rgb(hex_color: str) -> tuple:
    """Convert '#RRGGBB' to (r, g, b) floats 0-1."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (r / 255, g / 255, b / 255)


# ── Watermark ──────────────────────────────────────────────────────────────────

@router.post("/watermark", response_model=FileResult, summary="Add text or image watermark")
@limiter.limit("20/hour")
async def add_watermark(
    request: Request,
    file: UploadFile = File(..., description="PDF file"),
    type: str = Form(default="text", description="'text' or 'image'"),
    text: str | None = Form(default=None, description="Watermark text (for type=text)"),
    opacity: float = Form(default=0.3),
    font_size: int = Form(default=48),
    color: str = Form(default="#CCCCCC", description="Hex color, e.g. '#CCCCCC'"),
    rotation: int = Form(default=-45),
    pages: str | None = Form(default=None, description="Comma-separated page numbers. Empty = all."),
    watermark_image: UploadFile | None = File(default=None, description="Image file (for type=image)"),
    user: dict | None = Depends(get_optional_user),
):
    """Add a text or image watermark to a PDF."""
    t0 = time.time()
    page_list = [int(p) for p in pages.split(",") if p.strip().isdigit()] if pages else None

    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user))
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")

    if type == "image" and watermark_image:
        wm_data = await validate_upload(watermark_image, allowed_mimes=IMAGE_TYPES)
        wm_meta = await StorageService.save_upload(wm_data, watermark_image.filename or "wm.png")
        result_path = await asyncio.to_thread(
            PDFService.add_image_watermark,
            upload_meta["path"], wm_meta["path"], opacity, "center", page_list,
        )
    else:
        if not text:
            from fastapi import HTTPException
            raise HTTPException(400, detail="Enter the watermark text")
        rgb = _hex_to_rgb(color)
        result_path = await asyncio.to_thread(
            PDFService.add_text_watermark,
            upload_meta["path"], text, opacity, font_size, rgb, rotation, "center", page_list,
        )

    out_name = f"{Path(file.filename or 'watermarked').stem}_watermarked.pdf"
    output_meta = await StorageService.save_output(result_path, out_name)
    return make_file_response(
        output_meta["file_id"], out_name, output_meta["download_url"],
        output_meta["size"], t0,
    )


# ── Digital Signature ──────────────────────────────────────────────────────────

_MAX_PLACEMENTS = 50


def _parse_placements(raw: str) -> list[dict]:
    """Validate the JSON list of signature boxes sent by the page preview."""
    import json
    from fastapi import HTTPException
    try:
        items = json.loads(raw)
        assert isinstance(items, list) and 1 <= len(items) <= _MAX_PLACEMENTS
        out = []
        for it in items:
            b = {"page": int(it["page"])}
            for k in ("x", "y", "w", "h"):
                b[k] = float(it[k])
            assert b["page"] >= 1 and 0 <= b["x"] <= 1 and 0 <= b["y"] <= 1
            assert 0.03 <= b["w"] <= 0.9 and 0.01 <= b["h"] <= 0.5
            out.append(b)
        return out
    except (ValueError, KeyError, TypeError, AssertionError):
        raise HTTPException(400, detail="Invalid signature placements")


def _draw_signature(pg, img_bytes: bytes | None, text: str, add_date: bool,
                    x: float, y: float, w: float | None, h: float | None) -> None:
    """
    One signature on one page. x/y (and w/h when given) are fractions of the page as
    the user sees it in the preview; the default box is 25% of the page wide and 50pt
    (drawn) or 40pt (typed) tall. The typed name and the date scale with the box.
    """
    import fitz
    r = pg.rect  # visual size
    sig_w = r.width * (w if w else 0.25)
    sig_h = r.height * h if h else (50 if img_bytes else 40)
    scale = sig_h / (50 if img_bytes else 40)
    # keep the whole box (and the date line) inside the page
    sig_x = min(max(r.width * x, 10), max(10, r.width - sig_w - 10))
    sig_y = min(max(r.height * y, 10), max(10, r.height - sig_h - 20 * scale))
    to_pdf = pg.derotation_matrix
    turn = pg.rotation  # content must turn with the page to look upright

    def place(rect: "fitz.Rect") -> "fitz.Rect":
        return (rect * to_pdf).normalize()

    rect = fitz.Rect(sig_x, sig_y, sig_x + sig_w, sig_y + sig_h)
    if img_bytes:
        # Drawn signature: placed as-is, no frame, like ink on paper
        try:
            pg.insert_image(place(rect), stream=img_bytes, keep_proportion=True,
                            overlay=True, rotate=turn)
        except Exception:
            raise ValueError("bad_image")
    else:
        pg.draw_rect(place(rect), color=(0, 0, 0.6), width=0.5)
        # insert_htmlbox handles Hebrew/Arabic fonts and RTL order
        # (insert_text's built-in font has no Hebrew glyphs and renders dots).
        import html as _html
        pg.insert_htmlbox(
            place(fitz.Rect(sig_x + 4, sig_y + 2, sig_x + sig_w - 4, sig_y + sig_h - 2)),
            f'<div dir="auto" style="font-size:{18 * scale:.1f}px;color:#0000b3;text-align:center">'
            f'{_html.escape(text, quote=False)}</div>',
            rotate=turn,
        )
    if add_date:
        from datetime import datetime
        pg.insert_text(
            fitz.Point(sig_x + 6 * scale, sig_y + sig_h + 12 * scale) * to_pdf,
            datetime.now().strftime("%d/%m/%Y"),
            fontsize=8 * scale,
            color=(0.4, 0.4, 0.4),
            rotate=turn,
        )


@router.post("/sign", response_model=FileResult, summary="Add a digital signature")
@limiter.limit("20/hour")
async def sign_pdf(
    request: Request,
    file: UploadFile = File(...),
    signature_text: str | None = Form(default=None, description="Name to render as a typed signature"),
    signature_image: UploadFile | None = File(default=None, description="Drawn signature (PNG, transparent background)"),
    x: float = Form(default=0.6, description="Horizontal position of the box's left edge (0.0–1.0)"),
    y: float = Form(default=0.85, description="Vertical position of the box's top edge (0.0–1.0)"),
    page: int = Form(default=-1, description="Page number (1-based). -1 = last page."),
    add_date: bool = Form(default=True, description="Print today's date under the signature"),
    placements: str | None = Form(
        default=None,
        description='Several signatures: JSON list of {"page": 1-based, "x", "y", "w", "h"} as fractions '
                    "of the page (top-left corner, width, height). Overrides page/x/y.",
    ),
    user: dict | None = Depends(get_optional_user),
):
    """Add a visible signature to a PDF page: a drawn signature image, or a typed name."""
    import fitz
    from fastapi import HTTPException
    t0 = time.time()

    text = (signature_text or "").strip()
    if signature_image is None and not text:
        raise HTTPException(400, detail="Provide signature_image or signature_text")
    boxes = _parse_placements(placements) if placements else None

    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user))
    img_bytes = None
    if signature_image is not None:
        img_bytes = await validate_upload(signature_image, allowed_mimes={"image/png", "image/jpeg"}, max_mb=2)
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")

    def _sign(pdf_path: Path) -> Path:
        from ..services.pdf_service import _temp_pdf
        with fitz.open(pdf_path) as doc:
            if boxes is None:
                # one signature: default size, page/x/y from the selects
                page_idx = (doc.page_count - 1) if page == -1 else (page - 1)
                todo = [(max(0, min(page_idx, doc.page_count - 1)), x, y, None, None)]
            else:
                todo = [(min(b["page"], doc.page_count) - 1, b["x"], b["y"], b["w"], b["h"]) for b in boxes]
            for page_idx, bx, by, bw, bh in todo:
                _draw_signature(doc[page_idx], img_bytes, text, add_date, bx, by, bw, bh)
            out = _temp_pdf("signed")
            doc.save(out, deflate=True)
        return out

    try:
        result_path = await asyncio.to_thread(_sign, upload_meta["path"])
    except ValueError:
        raise HTTPException(400, detail="The signature image could not be read")
    out_name = f"{Path(file.filename or 'signed').stem}_signed.pdf"
    output_meta = await StorageService.save_output(result_path, out_name)
    return make_file_response(
        output_meta["file_id"], out_name, output_meta["download_url"],
        output_meta["size"], t0,
    )


# ── Fill & sign ────────────────────────────────────────────────────────────────

# Hebrew in a sans face (MuPDF's own Hebrew fallback is a serif); Latin falls back to sans
_FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
_FILL_CSS = ("@font-face {font-family: heb; src: url(FillSans.ttf);} "
             "div {font-family: heb, sans-serif;}")


def _htmlbox(pg, rect, html: str, rotate: int) -> None:
    import fitz
    try:
        arch = fitz.Archive(str(_FONT_DIR))
        pg.insert_htmlbox(rect, html, css=_FILL_CSS, archive=arch, rotate=rotate)
    except Exception:
        pg.insert_htmlbox(rect, html, rotate=rotate)

_MAX_FILL_ITEMS = 300
_FILL_TYPES = {"text", "check", "cross", "sig"}
_TRUE = {"true", "on", "yes", "1"}


def _parse_fill(items_raw: str, fields_raw: str) -> tuple[list[dict], dict]:
    """Validate what the fill editor sends: boxes placed on pages, and values for the
    form fields the file already has."""
    import json
    from fastapi import HTTPException
    try:
        items = json.loads(items_raw or "[]")
        fields = json.loads(fields_raw or "{}")
        assert isinstance(items, list) and len(items) <= _MAX_FILL_ITEMS
        assert isinstance(fields, dict) and len(fields) <= 1000
        out = []
        for it in items:
            t = str(it["type"])
            assert t in _FILL_TYPES
            b = {"type": t, "page": int(it["page"])}
            for k in ("x", "y", "w", "h"):
                b[k] = float(it[k])
            assert b["page"] >= 1 and 0 <= b["x"] <= 1 and 0 <= b["y"] <= 1
            assert 0.003 <= b["w"] <= 1 and 0.003 <= b["h"] <= 0.6
            if t == "text":
                b["text"] = str(it.get("text", ""))[:2000]
                b["size"] = min(max(float(it.get("size", 11)), 4), 150)
                if not b["text"].strip():
                    continue
            out.append(b)
        clean = {}
        for k, v in fields.items():
            if isinstance(v, bool):
                clean[str(k)] = v
            else:
                clean[str(k)] = str(v)[:2000]
        return out, clean
    except (ValueError, KeyError, TypeError, AssertionError):
        raise HTTPException(400, detail="Invalid fill data")


def _fill_fields(doc, fields: dict) -> int:
    """Put values into the form's own fields. Checkboxes and radio buttons keep their
    native state. Text and choice fields are written onto the page and the field is
    removed: MuPDF draws field values with a font that has no Hebrew glyphs, so a
    Hebrew value would come out blank."""
    import fitz
    import html as _html
    done = 0
    for pg in doc:
        for w in list(pg.widgets() or []):
            name = w.field_name
            if name not in fields:
                continue
            v = fields[name]
            t = w.field_type
            if t == fitz.PDF_WIDGET_TYPE_CHECKBOX:
                on = v is True or str(v).lower() in _TRUE
                w.field_value = w.on_state() if on else "Off"
                w.update(); done += 1
            elif t == fitz.PDF_WIDGET_TYPE_RADIOBUTTON:
                on = str(v) == str(w.on_state())
                if on:
                    w.field_value = True
                    w.update(); done += 1
            elif t in (fitz.PDF_WIDGET_TYPE_TEXT, fitz.PDF_WIDGET_TYPE_COMBOBOX, fitz.PDF_WIDGET_TYPE_LISTBOX):
                text = str(v).strip()
                if not text:
                    continue
                r = fitz.Rect(w.rect)
                fs = w.text_fontsize or 0
                if not fs or fs > r.height:
                    fs = max(6.0, min(11.0, r.height * 0.7))
                multi = bool(w.field_flags & 4096)  # multiline text field
                top = r.y0 + 1 if multi else r.y0 + max(0.0, (r.height - fs * 1.25) / 2)
                box = fitz.Rect(r.x0 + 2, top, r.x1 - 2, max(r.y1, top + fs * 1.3))
                pg.delete_widget(w)
                _htmlbox(pg, box,
                         f'<div dir="auto" style="font-size:{fs:.1f}px;line-height:1.2;color:#111">'
                         f'{_html.escape(text, quote=False)}</div>', pg.rotation)
                done += 1
    return done


def _draw_fill_item(pg, it: dict, img_bytes: bytes | None) -> None:
    """One box from the editor; x/y/w/h are fractions of the page as the user sees it."""
    import fitz
    import html as _html
    r = pg.rect
    to_pdf = pg.derotation_matrix
    turn = pg.rotation
    x0, y0 = r.width * it["x"], r.height * it["y"]
    x1, y1 = x0 + r.width * it["w"], y0 + r.height * it["h"]
    rect = fitz.Rect(x0, y0, x1, y1)

    def place(rc):
        return (rc * to_pdf).normalize()

    if it["type"] == "text":
        # the text starts where the user put it (right edge for Hebrew, left for English);
        # extra room goes on the far side, so a slightly wider font never moves the start
        import re
        strong = re.search(r"[A-Za-z\u00C0-\u024F\u0590-\u05FF\u0600-\u06FF]", it["text"])
        rtl = bool(strong and strong.group(0) >= "\u0590")
        extra = r.width * 0.15
        pad = it["size"] * 0.15  # the editor's input has 0.15em padding
        box = (fitz.Rect(x0 - extra, y0, x1 - pad, y1 + it["size"]) if rtl
               else fitz.Rect(x0 + pad, y0, x1 + extra, y1 + it["size"]))
        # alignment comes from dir alone: MuPDF flips an explicit text-align:right in RTL
        _htmlbox(pg, place(box),
                 f'<div dir="{"rtl" if rtl else "ltr"}" style="font-size:{it["size"]:.1f}px;line-height:1.25;'
                 f'color:#111;white-space:pre">'
                 f'{_html.escape(it["text"], quote=False)}</div>', turn)
    elif it["type"] in ("check", "cross"):
        s = min(rect.width, rect.height)
        cx, cy = rect.x0 + rect.width / 2, rect.y0 + rect.height / 2
        lw = max(0.8, s * 0.12)
        if it["type"] == "check":
            pts = [fitz.Point(cx - s * 0.38, cy + s * 0.02), fitz.Point(cx - s * 0.1, cy + s * 0.3),
                   fitz.Point(cx + s * 0.4, cy - s * 0.32)]
            pg.draw_polyline([p * to_pdf for p in pts], color=(0.05, 0.05, 0.05), width=lw,
                             closePath=False, lineCap=1, lineJoin=1)
        else:
            d = s * 0.34
            for a, b in (((cx - d, cy - d), (cx + d, cy + d)), ((cx - d, cy + d), (cx + d, cy - d))):
                pg.draw_line(fitz.Point(*a) * to_pdf, fitz.Point(*b) * to_pdf, color=(0.05, 0.05, 0.05),
                             width=lw, lineCap=1)
    elif it["type"] == "sig":
        if not img_bytes:
            raise ValueError("no_signature")
        try:
            pg.insert_image(place(rect), stream=img_bytes, keep_proportion=True, overlay=True, rotate=turn)
        except Exception:
            raise ValueError("bad_image")


@router.post("/fill", response_model=FileResult, summary="Fill in and sign a PDF form")
@limiter.limit("20/hour")
async def fill_pdf(
    request: Request,
    file: UploadFile = File(...),
    items: str = Form(
        default="[]",
        description='JSON list of boxes: {"type": "text"|"check"|"cross"|"sig", "page": 1-based, '
                    '"x", "y", "w", "h" as fractions of the page, "text" and "size" (pt) for text}',
    ),
    fields: str = Form(default="{}", description="JSON object: form field name -> value (true/false for checkboxes)"),
    signature_image: UploadFile | None = File(default=None, description="Signature PNG, used by sig boxes"),
    user: dict | None = Depends(get_optional_user),
):
    """Type text anywhere, tick boxes, add a signature, and fill the form's own fields."""
    import fitz
    from ..utils.errors import ApiError
    t0 = time.time()
    boxes, values = _parse_fill(items, fields)
    filled_values = {k: v for k, v in values.items() if v is True or v is False or str(v).strip()}
    if not boxes and not filled_values:
        raise ApiError(400, "fill_empty", "Nothing was filled in. Type in the form or add text, then try again.")

    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user))
    img_bytes = None
    if signature_image is not None:
        img_bytes = await validate_upload(signature_image, allowed_mimes={"image/png", "image/jpeg"}, max_mb=2)
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")

    def _fill(pdf_path: Path) -> Path:
        from ..services.pdf_service import _temp_pdf
        with fitz.open(pdf_path) as doc:
            if filled_values:
                _fill_fields(doc, filled_values)
            for b in boxes:
                _draw_fill_item(doc[min(b["page"], doc.page_count) - 1], b, img_bytes)
            out = _temp_pdf("filled")
            doc.save(out, deflate=True, garbage=1)
        return out

    try:
        result_path = await asyncio.to_thread(_fill, upload_meta["path"])
    except ValueError as e:
        if str(e) == "no_signature":
            raise ApiError(400, "fill_no_signature", "Add your signature before placing it on the page.")
        raise ApiError(400, "bad_image", "The signature image could not be read.")
    out_name = f"{Path(file.filename or 'filled').stem}_filled.pdf"
    output_meta = await StorageService.save_output(result_path, out_name)
    return make_file_response(
        output_meta["file_id"], out_name, output_meta["download_url"],
        output_meta["size"], t0,
    )


@router.post("/detect-fields", summary="Find the places to fill in on a flat PDF form")
@limiter.limit("40/hour")
async def detect_fields(
    request: Request,
    file: UploadFile = File(...),
    user: dict | None = Depends(get_optional_user),
):
    """For forms with no real fields: empty table cells, fill-in lines and tick boxes,
    found from the drawing. The file is read once and deleted; nothing is kept."""
    from ..services.form_detect import detect
    t0 = time.time()
    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user))
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")
    try:
        pages = await asyncio.to_thread(detect, upload_meta["path"])
    finally:
        try:
            Path(upload_meta["path"]).unlink(missing_ok=True)
        except Exception:
            pass
    return {"pages": pages, "processing_ms": int((time.time() - t0) * 1000)}


# ── Password Protection ────────────────────────────────────────────────────────

@router.post("/protect", response_model=FileResult, summary="Password-protect a PDF")
@limiter.limit("20/hour")
async def protect_pdf(
    request: Request,
    file: UploadFile = File(...),
    password: str = Form(..., min_length=4, description="Password to set"),
    owner_password: str | None = Form(default=None),
    allow_print: bool = Form(default=True),
    allow_copy: bool = Form(default=False),
    allow_edit: bool = Form(default=False),
    user: dict | None = Depends(get_optional_user),
):
    """Encrypt a PDF with AES-256 password protection."""
    t0 = time.time()
    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user))
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")
    result_path = await asyncio.to_thread(
        PDFService.protect,
        upload_meta["path"], password, owner_password, allow_print, allow_copy, allow_edit,
    )
    out_name = f"{Path(file.filename or 'protected').stem}_protected.pdf"
    output_meta = await StorageService.save_output(result_path, out_name)
    return make_file_response(
        output_meta["file_id"], out_name, output_meta["download_url"],
        output_meta["size"], t0,
    )


@router.post("/unlock", response_model=FileResult, summary="Remove PDF password")
@limiter.limit("20/hour")
async def unlock_pdf(
    request: Request,
    file: UploadFile = File(...),
    password: str = Form(..., description="Current password"),
    user: dict | None = Depends(get_optional_user),
):
    """Remove password protection from a PDF (requires the correct password)."""
    t0 = time.time()
    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user), allow_encrypted=True)
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")
    try:
        result_path = await asyncio.to_thread(PDFService.unlock, upload_meta["path"], password)
    except ValueError:
        from ..utils.errors import ApiError
        raise ApiError(403, "wrong_password", "Wrong password. Check it and try again.")
    out_name = f"{Path(file.filename or 'unlocked').stem}_unlocked.pdf"
    output_meta = await StorageService.save_output(result_path, out_name)
    return make_file_response(
        output_meta["file_id"], out_name, output_meta["download_url"],
        output_meta["size"], t0,
    )


# ── Redact ─────────────────────────────────────────────────────────────────────

@router.post("/redact", response_model=RedactResult, summary="Black out sensitive text")
@limiter.limit("20/hour")
async def redact_pdf(
    request: Request,
    file: UploadFile = File(...),
    texts: str = Form(..., description="Comma-separated list of text strings to redact"),
    case_sensitive: bool = Form(default=False),
    pages: str | None = Form(default=None),
    user: dict | None = Depends(get_optional_user),
):
    """Permanently black out all occurrences of the specified text strings."""
    t0 = time.time()
    text_list = [t.strip() for t in texts.split(",") if t.strip()]
    page_list = [int(p) for p in pages.split(",") if p.strip().isdigit()] if pages else None

    data = await validate_upload(file, allowed_mimes=PDF_ONLY, is_pro=_is_pro(user))
    upload_meta = await StorageService.save_upload(data, file.filename or "upload.pdf")
    result_path, count = await asyncio.to_thread(
        PDFService.redact, upload_meta["path"], text_list, case_sensitive, page_list,
    )
    out_name = f"{Path(file.filename or 'redacted').stem}_redacted.pdf"
    output_meta = await StorageService.save_output(result_path, out_name)
    return {**make_file_response(
        output_meta["file_id"], out_name, output_meta["download_url"],
        output_meta["size"], t0,
    ), "redacted_count": count}
