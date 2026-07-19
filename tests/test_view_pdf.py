"""Tests for the PDF page viewing tools (zotero_view_pdf_pages,
zotero_view_figure, zotero_find_figures).

Covers the pure helpers, the size-budget fitting logic, and the MCP tool
layer. PDFs are built with real PyMuPDF so the encoders and the byte budget
are exercised for real.
"""

import io
import itertools

import pytest
from conftest import DummyContext

from zotero_mcp import server
from zotero_mcp.tools.view_pdf import (
    DPI_FLOOR,
    _encoded_size,
    _parse_page_spec,
    _validate_region,
    find_figure_captions,
    render_within_budget,
)

fitz = pytest.importorskip("fitz", reason="PyMuPDF is an optional [pdf] extra")
PIL = pytest.importorskip("PIL", reason="Pillow is needed to measure output images")


# ---------------------------------------------------------------------------
# Synthetic PDF builders (real PyMuPDF)
# ---------------------------------------------------------------------------


def _make_pdf(path, pages=3, captions=None):
    captions = captions or {}
    doc = fitz.open()
    for index in range(pages):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 100), f"Body text of page {index + 1}.")
        page.draw_rect(fitz.Rect(100, 200, 500, 560), fill=(0.15, 0.4, 0.75))
        if index + 1 in captions:
            page.insert_text((72, 620), captions[index + 1])
    doc.save(str(path))
    doc.close()
    return str(path)


def _image_size(data):
    from PIL import Image as PILImage

    with PILImage.open(io.BytesIO(data)) as img:
        return img.size


@pytest.fixture
def pdf_path(tmp_path):
    return _make_pdf(tmp_path / "sample.pdf", pages=6)


@pytest.fixture
def dummy_ctx():
    return DummyContext()


@pytest.fixture
def patched_pdf(monkeypatch, tmp_path):
    """Point the tools at a freshly written PDF, one per resolution.

    The tools call _cleanup_path, which deletes the parent directory of any PDF
    living under the system temp dir — that is how downloaded WebDAV and cloud
    attachments get reclaimed — and pytest's tmp_path is under temp. Handing out
    a new file per call keeps multi-call tests working, and matches production,
    where every call re-resolves the attachment.
    """
    counter = itertools.count()

    def _resolve(_key, _ctx):
        call_dir = tmp_path / f"call{next(counter)}"
        call_dir.mkdir()
        return _make_pdf(call_dir / "sample.pdf", pages=6), "Test Paper"

    monkeypatch.setattr("zotero_mcp.tools.view_pdf._get_pdf_path", _resolve)
    return _resolve


def _images(result):
    return [block for block in result if not isinstance(block, str)]


def _text(result):
    return "\n".join(block for block in result if isinstance(block, str))


# ---------------------------------------------------------------------------
# Page spec parsing
# ---------------------------------------------------------------------------


class TestParsePageSpec:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("3", [3]),
            ("2-5", [2, 3, 4, 5]),
            (" 1, 3 ,7-9 ", [1, 3, 7, 8, 9]),
            ("3,1-4", [3, 1, 2, 4]),
        ],
    )
    def test_valid_specs(self, spec, expected):
        assert _parse_page_spec(spec, 10) == expected

    @pytest.mark.parametrize("spec", ["11", "0", "5-2", "abc", "   ", ""])
    def test_invalid_specs_raise(self, spec):
        with pytest.raises(ValueError):
            _parse_page_spec(spec, 10)

    def test_out_of_range_message_names_the_page_count(self):
        with pytest.raises(ValueError, match="10 pages"):
            _parse_page_spec("11", 10)


# ---------------------------------------------------------------------------
# Region validation
# ---------------------------------------------------------------------------


class TestValidateRegion:
    def test_all_none_means_full_page(self):
        assert _validate_region(None, None, None, None) is None

    def test_valid_region_passes_through(self):
        assert _validate_region(0.1, 0.2, 0.5, 0.6) == (0.1, 0.2, 0.5, 0.6)

    def test_partial_region_raises(self):
        with pytest.raises(ValueError, match="all four"):
            _validate_region(0.1, 0.2, None, None)

    def test_region_past_the_page_edge_raises(self):
        with pytest.raises(ValueError, match="past the page"):
            _validate_region(0.8, 0.1, 0.5, 0.2)

    def test_zero_size_region_raises(self):
        with pytest.raises(ValueError):
            _validate_region(0.1, 0.1, 0.0, 0.5)


# ---------------------------------------------------------------------------
# Size budget
# ---------------------------------------------------------------------------


class TestRenderWithinBudget:
    PAGES = [1, 2, 3, 4, 5, 6]

    def _cost_at(self, pdf_path, dpi):
        rendered, _, _ = render_within_budget(
            pdf_path, self.PAGES, dpi=dpi, budget=10_000_000
        )
        return sum(_encoded_size(data) for _, data, _ in rendered)

    def test_generous_budget_keeps_dpi_and_all_pages(self, pdf_path):
        rendered, dpi_used, omitted = render_within_budget(
            pdf_path, [1, 2], dpi=150, budget=10_000_000
        )
        assert [n for n, _, _ in rendered] == [1, 2]
        assert dpi_used == 150
        assert omitted == []

    def test_shrinks_resolution_before_dropping_pages(self, pdf_path):
        # Derive the budget from what this PDF actually costs, so the test
        # asserts the policy rather than a magic number.
        budget = int(self._cost_at(pdf_path, DPI_FLOOR) * 1.3)
        assert budget < self._cost_at(pdf_path, 200), "budget must force a shrink"

        rendered, dpi_used, omitted = render_within_budget(
            pdf_path, self.PAGES, dpi=200, budget=budget
        )

        assert omitted == []
        assert len(rendered) == len(self.PAGES)
        assert dpi_used < 200

    def test_result_stays_within_budget(self, pdf_path):
        budget = int(self._cost_at(pdf_path, DPI_FLOOR) * 1.3)
        rendered, _, _ = render_within_budget(
            pdf_path, self.PAGES, dpi=200, budget=budget
        )
        assert sum(_encoded_size(data) for _, data, _ in rendered) <= budget

    def test_impossible_budget_keeps_a_prefix_and_reports_the_rest(self, pdf_path):
        rendered, dpi_used, omitted = render_within_budget(
            pdf_path, self.PAGES, dpi=150, budget=3_000
        )
        assert len(rendered) >= 1, "always return something to look at"
        assert dpi_used == DPI_FLOOR, "shrink all the way before dropping pages"
        assert [n for n, _, _ in rendered] + omitted == self.PAGES

    def test_out_of_range_page_raises(self, pdf_path):
        with pytest.raises(ValueError):
            render_within_budget(pdf_path, [1, 99999])

    def test_auto_encoding_picks_the_smaller_codec(self, pdf_path):
        auto, _, _ = render_within_budget(pdf_path, [1], budget=10_000_000)
        png, _, _ = render_within_budget(
            pdf_path, [1], budget=10_000_000, image_format="png"
        )
        jpeg, _, _ = render_within_budget(
            pdf_path, [1], budget=10_000_000, image_format="jpeg"
        )
        assert len(auto[0][1]) == min(len(png[0][1]), len(jpeg[0][1]))


# ---------------------------------------------------------------------------
# Caption scanning
# ---------------------------------------------------------------------------


class TestFindFigureCaptions:
    def test_finds_labels_with_pages(self, tmp_path):
        pdf = _make_pdf(
            tmp_path / "captions.pdf",
            pages=5,
            captions={
                2: "Figure 1. A blue rectangle of note.",
                4: "Table 2: Counts by condition.",
            },
        )
        found = {entry["label"]: entry["page"] for entry in find_figure_captions(pdf)}
        assert found["Figure 1"] == 2
        assert found["Table 2"] == 4

    def test_captures_caption_text(self, tmp_path):
        pdf = _make_pdf(
            tmp_path / "captions.pdf", pages=2, captions={1: "Figure 1. A blue box."}
        )
        entry = find_figure_captions(pdf)[0]
        assert "blue box" in entry["caption"]

    def test_skips_supplementary_cross_references(self, tmp_path):
        # A wrapped in-text mention like "(Supplementary Fig. S6)" can land at
        # the start of a line; those figures live in a separate file.
        pdf = _make_pdf(
            tmp_path / "refs.pdf",
            pages=2,
            captions={1: "Figure S6). Only in E. coli the number of Us", 2: "Table S2)."},
        )
        assert find_figure_captions(pdf) == []

    def test_pdf_without_captions_returns_empty(self, pdf_path):
        assert find_figure_captions(pdf_path) == []


# ---------------------------------------------------------------------------
# Tool layer
# ---------------------------------------------------------------------------


class TestViewPdfPages:
    def test_returns_one_image_per_page(self, patched_pdf, dummy_ctx):
        result = server.view_pdf_pages(item_key="ITEM01", pages="1,3", ctx=dummy_ctx)
        assert len(_images(result)) == 2
        assert "**Item Key:** ITEM01" in _text(result)

    def test_deduplicates_repeated_pages(self, patched_pdf, dummy_ctx):
        result = server.view_pdf_pages(item_key="ITEM01", pages="1,1", ctx=dummy_ctx)
        assert len(_images(result)) == 1

    def test_reports_reduced_resolution(self, monkeypatch, patched_pdf, dummy_ctx):
        monkeypatch.setattr("zotero_mcp.tools.view_pdf.RESULT_BUDGET_BYTES", 60_000)
        result = server.view_pdf_pages(
            item_key="ITEM01", pages="1-6", dpi=300, ctx=dummy_ctx
        )
        assert "Resolution reduced" in _text(result)
        assert _images(result), "still returns something to look at"

    def test_reports_omitted_pages_with_the_follow_up_call(
        self, monkeypatch, patched_pdf, dummy_ctx
    ):
        monkeypatch.setattr("zotero_mcp.tools.view_pdf.RESULT_BUDGET_BYTES", 9_000)
        result = server.view_pdf_pages(item_key="ITEM01", pages="1-6", ctx=dummy_ctx)
        text = _text(result)
        assert _images(result), "never return nothing at all"
        assert "did not fit" in text
        assert "zotero_view_pdf_pages(item_key='ITEM01'" in text

    def test_empty_item_key(self, dummy_ctx):
        result = server.view_pdf_pages(item_key="", pages="1", ctx=dummy_ctx)
        assert "item_key cannot be empty" in _text(result)

    def test_out_of_range_page(self, patched_pdf, dummy_ctx):
        result = server.view_pdf_pages(item_key="ITEM01", pages="99", ctx=dummy_ctx)
        assert "out of range" in _text(result)

    def test_too_many_pages_is_refused(self, patched_pdf, dummy_ctx):
        result = server.view_pdf_pages(item_key="ITEM01", pages="1-6", ctx=dummy_ctx)
        assert _images(result), "six pages is under the cap"

    def test_no_pdf_attachment(self, monkeypatch, dummy_ctx):
        monkeypatch.setattr(
            "zotero_mcp.tools.view_pdf._get_pdf_path", lambda _k, _c: None
        )
        result = server.view_pdf_pages(item_key="ITEM01", pages="1", ctx=dummy_ctx)
        assert "no PDF attachment" in _text(result)

    def test_zotero_offline_is_named_as_such(self, monkeypatch, dummy_ctx):
        def _boom(_k, _c):
            raise ConnectionError("Max retries exceeded (Connection refused)")

        monkeypatch.setattr("zotero_mcp.tools.view_pdf._get_pdf_path", _boom)
        result = server.view_pdf_pages(item_key="ITEM01", pages="1", ctx=dummy_ctx)
        assert "Zotero is not responding" in _text(result)

    def test_unknown_item_is_named_as_such(self, monkeypatch, dummy_ctx):
        def _boom(_k, _c):
            raise Exception("404 Not Found")

        monkeypatch.setattr("zotero_mcp.tools.view_pdf._get_pdf_path", _boom)
        result = server.view_pdf_pages(item_key="ITEM01", pages="1", ctx=dummy_ctx)
        assert "No Zotero item with key" in _text(result)


class TestViewFigure:
    def test_full_page_render(self, patched_pdf, dummy_ctx):
        result = server.view_figure(item_key="ITEM01", page=1, ctx=dummy_ctx)
        assert len(_images(result)) == 1
        assert "full page" in _text(result)

    def test_region_crop_is_smaller_than_full_page(self, patched_pdf, dummy_ctx):
        full = server.view_figure(item_key="ITEM01", page=1, dpi=150, ctx=dummy_ctx)
        crop = server.view_figure(
            item_key="ITEM01",
            page=1,
            x=0.1,
            y=0.1,
            width=0.4,
            height=0.3,
            dpi=150,
            ctx=dummy_ctx,
        )
        assert _image_size(_images(crop)[0].data) < _image_size(_images(full)[0].data)

    def test_partial_region_is_rejected(self, patched_pdf, dummy_ctx):
        result = server.view_figure(
            item_key="ITEM01", page=1, x=0.1, y=0.1, ctx=dummy_ctx
        )
        assert "all four" in _text(result)

    def test_out_of_range_page(self, patched_pdf, dummy_ctx):
        result = server.view_figure(item_key="ITEM01", page=99, ctx=dummy_ctx)
        assert "out of range" in _text(result)


class TestFindFigures:
    def test_lists_labels_with_pages_and_next_call(self, monkeypatch, tmp_path, dummy_ctx):
        pdf = _make_pdf(
            tmp_path / "captions.pdf",
            pages=6,
            captions={3: "Figure 1. A blue rectangle.", 6: "Table 2: Counts."},
        )
        monkeypatch.setattr(
            "zotero_mcp.tools.view_pdf._get_pdf_path", lambda _k, _c: (pdf, "Test Paper")
        )
        text = _text(server.find_figures(item_key="ITEM01", ctx=dummy_ctx))
        assert "Figure 1" in text and "page 3" in text
        assert "Table 2" in text and "page 6" in text
        assert "pages='3,6'" in text

    def test_returns_no_images(self, patched_pdf, dummy_ctx):
        result = server.find_figures(item_key="ITEM01", ctx=dummy_ctx)
        assert _images(result) == []

    def test_pdf_without_captions_says_so(self, patched_pdf, dummy_ctx):
        text = _text(server.find_figures(item_key="ITEM01", ctx=dummy_ctx))
        assert "No figure or table captions found" in text
