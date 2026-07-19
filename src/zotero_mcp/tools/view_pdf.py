"""Tools for viewing PDF pages as images.

Every other PDF tool returns extracted text, which silently drops figures,
plots, and anything else that is not a character. These tools rasterize pages
instead, so a vision-capable client can look at them.

Result size, not page count, is the binding constraint. MCP clients cap a
single tool result at 1 MB and a letter page at 150 DPI costs roughly 500 KB
once base64-encoded, so only about two pages fit per call. Rather than failing
an over-large request, ``zotero_view_pdf_pages`` lowers the resolution to fit,
and if that is not enough renders what it can and reports the rest.
"""

import re

from fastmcp import Context
from fastmcp.utilities.types import Image

from zotero_mcp._app import mcp
from zotero_mcp.tools.read_pdf import _cleanup_path, _get_pdf_path

# Page-count ceiling. Far fewer pages usually fit the size budget; this only
# stops a caller from asking to rasterize an entire book.
MAX_PAGES_PER_CALL = 30

DPI_MIN = 50
DPI_MAX = 300
DEFAULT_DPI = 150
FIGURE_DPI = 300

# Below this a page is too coarse to read a figure, so drop pages instead.
DPI_FLOOR = 72

LONG_EDGE_CAP_PX = 2048
JPEG_QUALITY = 75

# Clients cap tool results at 1 MB; reserve room for the text header and the
# JSON-RPC framing around the images.
RESULT_BUDGET_BYTES = 900_000

_FIT_ATTEMPTS = 5

PYMUPDF_HINT = (
    "PyMuPDF is required for PDF page rendering. "
    "Install it with: pip install zotero-mcp-server[pdf]"
)


def _parse_page_spec(spec: str, total_pages: int) -> list[int]:
    """Parse a 1-indexed page spec like "3", "2-5", or "1,3,7-9".

    Returns a deduplicated list preserving first-mention order. Raises
    ValueError on syntax errors, reversed ranges, or out-of-range pages.
    """
    if not spec or not spec.strip():
        raise ValueError("Empty page spec — expected e.g. '3', '2-5', or '1,3,7-9'.")
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo_s, _, hi_s = part.partition("-")
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                raise ValueError(f"Invalid range {part!r} in page spec {spec!r}.") from None
            if lo > hi:
                raise ValueError(f"Reversed range {part!r}: start must be <= end.")
            candidates = range(lo, hi + 1)
        else:
            try:
                candidates = [int(part)]
            except ValueError:
                raise ValueError(
                    f"Invalid page number {part!r} in page spec {spec!r}."
                ) from None
        for page in candidates:
            if page < 1 or page > total_pages:
                raise ValueError(
                    f"Page {page} out of range: PDF has {total_pages} pages "
                    f"(1-{total_pages})."
                )
            if page not in pages:
                pages.append(page)
    return pages


def _encoded_size(data: bytes) -> int:
    """Byte cost of ``data`` once base64-encoded into the MCP result."""
    return (len(data) + 2) // 3 * 4


def _render_page(page, dpi: int, clip_box=None, image_format: str = "auto"):
    """Rasterize one PyMuPDF page, optionally cropped, to (data, fmt).

    Which codec wins depends on page content: PNG can be half the size of JPEG
    on sparse pages of flat colour, while JPEG wins on dense pages of
    antialiased text and photographs. Because the size budget is the binding
    constraint, "auto" encodes both and keeps whichever is smaller.

    clip_box is a normalized (x, y, width, height) tuple with the origin at the
    page's top-left, matching zotero_get_page_layout and
    zotero_create_area_annotation.
    """
    import fitz

    rect = page.rect
    clip = None
    if clip_box is not None:
        x, y, width, height = clip_box
        clip = fitz.Rect(
            x * rect.width,
            y * rect.height,
            (x + width) * rect.width,
            (y + height) * rect.height,
        )
    target = clip if clip is not None else rect

    zoom = dpi / 72.0
    long_edge = max(target.width, target.height)
    if long_edge * zoom > LONG_EDGE_CAP_PX:
        zoom = LONG_EDGE_CAP_PX / long_edge
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)

    if image_format == "png":
        return pix.tobytes("png"), "png"
    jpeg = pix.tobytes("jpg", jpg_quality=JPEG_QUALITY)
    if image_format == "jpeg":
        return jpeg, "jpeg"
    png = pix.tobytes("png")
    return (png, "png") if len(png) < len(jpeg) else (jpeg, "jpeg")


def _validate_region(x, y, width, height):
    """Return a normalized (x, y, width, height) tuple, or None if unset."""
    provided = [value for value in (x, y, width, height) if value is not None]
    if not provided:
        return None
    if len(provided) != 4:
        raise ValueError(
            "Region needs all four of x, y, width, and height (normalized 0-1), "
            "or none of them to render the whole page."
        )
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1 and 0 < height <= 1):
        raise ValueError(
            f"Invalid region x={x}, y={y}, width={width}, height={height}: "
            "all values are normalized to 0-1, with x/y the top-left corner."
        )
    if x + width > 1.0001 or y + height > 1.0001:
        raise ValueError(
            f"Region extends past the page: x+width={x + width:.3f}, "
            f"y+height={y + height:.3f} (both must be <= 1)."
        )
    return (x, y, min(width, 1 - x), min(height, 1 - y))


def render_within_budget(
    pdf_path,
    page_numbers,
    dpi: int = DEFAULT_DPI,
    budget: int | None = None,
    image_format: str = "auto",
):
    """Render as many of ``page_numbers`` as fit in ``budget`` base64 bytes.

    Lowers DPI (to DPI_FLOOR) to fit the whole request before giving up on any
    page, since a complete run of coarser pages beats an arbitrary prefix of
    sharp ones. Each attempt rescales by sqrt(budget / actual) but verifies
    against real output, because encoded size depends on page content and the
    long-edge cap can override the requested DPI outright.

    Returns (rendered, dpi_used, omitted), where rendered is a list of
    (page_number, data, fmt).
    """
    import fitz

    if budget is None:
        budget = RESULT_BUDGET_BYTES
    dpi = max(DPI_MIN, min(DPI_MAX, int(dpi)))

    doc = fitz.open(pdf_path)
    try:
        total = len(doc)
        for number in page_numbers:
            if number < 1 or number > total:
                raise ValueError(
                    f"Page {number} out of range: PDF has {total} pages (1-{total})."
                )

        chosen_dpi = dpi
        rendered: list[tuple[int, bytes, str]] = []
        for _ in range(_FIT_ATTEMPTS):
            rendered = []
            for number in page_numbers:
                data, fmt = _render_page(doc[number - 1], chosen_dpi, None, image_format)
                rendered.append((number, data, fmt))
            used = sum(_encoded_size(data) for _, data, _ in rendered)
            if used <= budget or chosen_dpi <= DPI_FLOOR:
                break
            # Aim slightly under budget so the next attempt is not a near miss.
            shrunk = int(chosen_dpi * (budget * 0.95 / used) ** 0.5)
            chosen_dpi = max(DPI_FLOOR, min(shrunk, chosen_dpi - 1))

        # Still over budget at the floor: keep a readable prefix rather than
        # failing the call, and report the rest so the caller can ask again.
        kept: list[tuple[int, bytes, str]] = []
        omitted: list[int] = []
        used = 0
        for number, data, fmt in rendered:
            cost = _encoded_size(data)
            if omitted or (kept and used + cost > budget):
                omitted.append(number)
                continue
            kept.append((number, data, fmt))
            used += cost
        return kept, chosen_dpi, omitted
    finally:
        doc.close()


_CAPTION = re.compile(
    r"^\s*(Figure|Fig\.?|Table|Scheme)\s*(S?\d+[A-Za-z]?)\b[.:]?\s*(.{0,120})",
    re.IGNORECASE | re.MULTILINE,
)

# "Figure S6" / "Table S2" almost always refer to supplementary material held
# in a separate file, so a hit is a mid-sentence cross-reference that wrapped
# onto its own line, not a caption for anything in this PDF.
_SUPPLEMENTARY = re.compile(r"^S\d", re.IGNORECASE)


def find_figure_captions(pdf_path) -> list[dict]:
    """Locate figure/table captions by scanning the PDF text layer."""
    import fitz

    found: list[dict] = []
    seen: set[str] = set()
    doc = fitz.open(pdf_path)
    try:
        for index in range(len(doc)):
            page = doc[index]
            text = page.get_text()
            has_images = bool(page.get_images(full=False))
            for kind, number, tail in _CAPTION.findall(text):
                if _SUPPLEMENTARY.match(number):
                    continue
                label = f"{kind.rstrip('.').title()} {number}"
                label = label.replace("Fig ", "Figure ").replace("Fig. ", "Figure ")
                if label in seen:
                    continue
                seen.add(label)
                # Captions often begin mid-punctuation because the label and
                # the text are separate spans in the PDF layout.
                caption = " ".join(tail.split()).lstrip(".:;) ").strip()
                found.append(
                    {
                        "label": label,
                        "page": index + 1,
                        "caption": caption,
                        "page_has_images": has_images,
                    }
                )
        return found
    finally:
        doc.close()


def _locate_pdf(item_key: str, ctx: Context):
    """Resolve an item key to (pdf_path, title), or an error string.

    Each failure mode gets its own wording: a caller that only learns
    "something went wrong" cannot tell whether to start Zotero, pick a
    different item, or install a dependency.
    """
    if not item_key or not item_key.strip():
        return "Error: item_key cannot be empty."
    try:
        result = _get_pdf_path(item_key.strip(), ctx)
    except Exception as e:
        message = str(e)
        lowered = message.lower()
        if any(
            signal in lowered
            for signal in ("refused", "connection", "max retries", "timed out", "unreachable")
        ):
            return (
                "Zotero is not responding. The Zotero desktop app must be "
                f"running with its local API enabled. ({message})"
            )
        if "404" in message or "not found" in lowered:
            return (
                f"No Zotero item with key {item_key}. Find the correct key with "
                f"zotero_search_items. ({message})"
            )
        if "403" in message or "forbidden" in lowered or "permission" in lowered:
            return f"Zotero denied access to item {item_key}. ({message})"
        return f"Could not locate the PDF for item {item_key}: {message}"
    if result is None:
        return (
            f"Item {item_key} has no PDF attachment. It may be a metadata-only "
            "entry, or its attachment may be a snapshot or EPUB rather than a "
            "PDF. Check with zotero_get_item_children."
        )
    return result


@mcp.tool(
    name="zotero_find_figures",
    description=(
        "List the figures and tables in a Zotero item's PDF and WHICH PAGE each "
        "one is on, by scanning the text layer for captions. Cheap — returns "
        "text only, no images. Call this FIRST when the user asks about figures, "
        "then pass the pages it reports to zotero_view_pdf_pages, instead of "
        "guessing page numbers or rendering the whole paper. "
        "item_key: 8-character Zotero item key of the parent item. "
        "Supplementary references (Figure S1, Table S2) are skipped because "
        "they live in a separate file. Scanned PDFs without OCR have no text "
        "layer and will return nothing — render pages directly instead. "
        "Requires PyMuPDF: pip install zotero-mcp-server[pdf]. "
        "Example: zotero_find_figures(item_key='RTKZQI8E')."
    ),
    output_schema=None,
)
def find_figures(item_key: str, *, ctx: Context) -> list:
    """List figure/table captions and the pages they appear on."""
    located = _locate_pdf(item_key, ctx)
    if isinstance(located, str):
        return [located]
    pdf_path, title = located

    try:
        ctx.info(f"Scanning {item_key} for figure captions")
        figures = find_figure_captions(pdf_path)
    except ImportError:
        return [PYMUPDF_HINT]
    except Exception as e:
        ctx.error(f"Error scanning for figure captions: {e}")
        return [f"Could not scan {title} for figure captions: {e}"]
    finally:
        _cleanup_path(pdf_path)

    if not figures:
        return [
            f"# {title}\n\nNo figure or table captions found in the text layer. "
            "The PDF may be a scan without OCR, or use unusual caption wording — "
            "render pages with zotero_view_pdf_pages to look."
        ]

    lines = [f"# Figures and tables in {title}", ""]
    for entry in figures:
        caption = f" — {entry['caption']}" if entry["caption"] else ""
        lines.append(f"- **{entry['label']}** (page {entry['page']}){caption}")
    pages = ",".join(str(p) for p in sorted({entry["page"] for entry in figures}))
    lines.append("")
    lines.append(
        f"View them with: zotero_view_pdf_pages(item_key='{item_key}', pages='{pages}')"
    )
    return ["\n".join(lines)]


@mcp.tool(
    name="zotero_view_pdf_pages",
    description=(
        "Render page(s) of a Zotero item's PDF as IMAGES so you can see "
        "figures, tables, equations, and layout — unlike "
        "zotero_get_item_fulltext and zotero_read_pdf_pages, which return text "
        "only and silently drop figures. "
        "item_key: 8-character Zotero item key of the parent item (the tool "
        "finds the PDF attachment itself). "
        "pages: 1-indexed spec like '3', '2-5', or '1,3,7-9'. "
        "IMPORTANT: a tool result is capped at 1 MB, which fits only about two "
        "pages at readable quality. Asking for more does not fail — the "
        "resolution is lowered to fit, and any pages that still do not fit are "
        "reported so you can request them next — but a whole paper cannot "
        "arrive in one call. Use zotero_find_figures first to learn which pages "
        "hold the figures, then request just those. "
        "Requires PyMuPDF: pip install zotero-mcp-server[pdf]. "
        "Example: zotero_view_pdf_pages(item_key='RTKZQI8E', pages='10,11')."
    ),
    # Image content blocks cannot be serialized into structuredContent, and the
    # MCP SDK rejects any call whose tool declares an output schema without it.
    output_schema=None,
)
def view_pdf_pages(
    item_key: str,
    pages: str,
    dpi: int = DEFAULT_DPI,
    *,
    ctx: Context,
) -> list:
    """Render a page range of a PDF attachment as images."""
    located = _locate_pdf(item_key, ctx)
    if isinstance(located, str):
        return [located]
    pdf_path, title = located

    try:
        import fitz

        ctx.info(f"Rendering pages {pages} of item {item_key}")
        with fitz.open(pdf_path) as doc:
            total_pages = len(doc)
        page_numbers = _parse_page_spec(pages, total_pages)
        if len(page_numbers) > MAX_PAGES_PER_CALL:
            return [
                f"Requested {len(page_numbers)} pages, but the limit is "
                f"{MAX_PAGES_PER_CALL} per call. Far fewer fit in one result "
                f"anyway (this PDF has {total_pages} pages) — use "
                "zotero_find_figures to pick the pages worth rendering."
            ]
        rendered, dpi_used, omitted = render_within_budget(pdf_path, page_numbers, dpi=dpi)
    except ImportError:
        return [PYMUPDF_HINT]
    except ValueError as e:
        return [str(e)]
    except Exception as e:
        ctx.error(f"Error rendering PDF pages: {e}")
        return [f"Could not render pages of {title}: {e}"]
    finally:
        _cleanup_path(pdf_path)

    shown = ", ".join(str(n) for n, _, _ in rendered)
    header = [
        f"# {title}",
        f"**Item Key:** {item_key} | **Total pages:** {total_pages} | "
        f"**Showing:** {shown}",
    ]
    if dpi_used < dpi:
        header.append(
            f"Resolution reduced to {dpi_used} DPI so these pages would fit the "
            "1 MB result limit. Request fewer pages for sharper images."
        )
    if omitted:
        spec = ",".join(str(n) for n in omitted)
        header.append(
            f"Pages {spec} did not fit and were NOT rendered. Get them with: "
            f"zotero_view_pdf_pages(item_key='{item_key}', pages='{spec}')"
        )

    content: list = ["\n".join(header)]
    for number, data, fmt in rendered:
        content.append(f"Page {number}:")
        content.append(Image(data=data, format=fmt))
    return content


@mcp.tool(
    name="zotero_view_figure",
    description=(
        "Zoom into ONE page of a Zotero item's PDF at high DPI, optionally "
        "cropped to a region — the magnifier companion to "
        "zotero_view_pdf_pages, for when a figure is too small or dense to read "
        "in a full-page rendering. "
        "item_key: 8-character Zotero item key of the parent item. "
        "page: 1-indexed page number. "
        "x, y, width, height: optional crop in normalized 0-1 coordinates with "
        "(x, y) the top-left corner — the same convention as "
        "zotero_get_page_layout and zotero_create_area_annotation, so a "
        "detected region's bounding box can be passed straight through. Give "
        "all four or none; omit them to render the whole page at high DPI. "
        "Requires PyMuPDF: pip install zotero-mcp-server[pdf]. "
        "Example: zotero_view_figure(item_key='RTKZQI8E', page=5, x=0.1, "
        "y=0.55, width=0.8, height=0.4)."
    ),
    output_schema=None,
)
def view_figure(
    item_key: str,
    page: int,
    x: float | None = None,
    y: float | None = None,
    width: float | None = None,
    height: float | None = None,
    dpi: int = FIGURE_DPI,
    *,
    ctx: Context,
) -> list:
    """Render one page, or a region of it, at high resolution."""
    located = _locate_pdf(item_key, ctx)
    if isinstance(located, str):
        return [located]
    pdf_path, title = located

    try:
        import fitz

        clip_box = _validate_region(x, y, width, height)
        dpi = max(DPI_MIN, min(DPI_MAX, int(dpi)))
        ctx.info(f"Rendering page {page} of item {item_key}")
        doc = fitz.open(pdf_path)
        try:
            total_pages = len(doc)
            if page < 1 or page > total_pages:
                return [
                    f"Page {page} out of range: PDF has {total_pages} pages "
                    f"(1-{total_pages})."
                ]
            data, fmt = _render_page(doc[page - 1], dpi, clip_box)
        finally:
            doc.close()
    except ImportError:
        return [PYMUPDF_HINT]
    except ValueError as e:
        return [str(e)]
    except Exception as e:
        ctx.error(f"Error rendering figure: {e}")
        return [f"Could not render page {page} of {title}: {e}"]
    finally:
        _cleanup_path(pdf_path)

    scope = "full page" if clip_box is None else f"region {clip_box}"
    return [
        f"# {title} — page {page} ({scope}, up to {dpi} DPI)",
        Image(data=data, format=fmt),
    ]
