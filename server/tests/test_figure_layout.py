"""Figure text protection without network calls, model assets or the Rust engine."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import pymupdf
except ImportError:
    np = pymupdf = None

from utils import figure_fonts, figure_layout, hook_report
from utils.config import Config
from utils.execute import _FALLBACK_MARKERS
from utils.figure_layout import FLAG, FigureLayoutModel, author_lines, page_level_lines, plan_page
from utils.table_runtime import prepare_table_runtime_command

NAMES = {0: "title", 1: "plain text", 2: "abandon", 3: "figure", 4: "figure_caption", 5: "table"}
FIGURE = (100, 100, 500, 300)


def result(*boxes):
    return SimpleNamespace(names=NAMES, boxes=[
        SimpleNamespace(cls=next(k for k, v in NAMES.items() if v == label), xyxy=xyxy, conf=1.0)
        for label, xyxy in boxes])


def block(*lines):
    return {"lines": [{"bbox": bounds, "spans": [{"text": text}]} for text, bounds in lines]}


def plan(blocks, *boxes):
    return plan_page(blocks, result(("figure", FIGURE), *boxes))


class PlanTests(unittest.TestCase):
    def test_label_kept_while_caption_and_body_translate(self):
        label = (120, 120, 180, 130)
        out = plan([block(("Action Expert", label)), block(("Figure 1: Overview.", (100, 305, 500, 315))),
                    block(("Body text.", (100, 340, 500, 350)))],
                   ("figure_caption", (100, 304, 500, 316)), ("plain text", (100, 338, 500, 352)))
        self.assertEqual((out.figures, out.captions, out.protected, out.uncertain), (1, 1, [label], 0))

    def test_caption_overlapping_figure_is_translated(self):
        line = (100, 285, 500, 295)
        self.assertEqual(plan([block(("An overview", line))], ("figure_caption", line)).protected, [])
        # Also when the detector missed it, including its continuation lines.
        missed = block(("Fig. 3: Overview", line), ("continued here", (100, 288, 300, 298)))
        self.assertEqual(plan([missed]).protected, [])

    def test_text_that_only_mentions_a_figure_word_is_a_label(self):
        for text in ("Figure eight path", "Table", "Table lamp", "Algorithm"):
            self.assertEqual(len(plan([block((text, (120, 120, 180, 130)))]).protected), 1, text)

    def test_nested_text_region_is_a_label_but_large_one_is_uncertain(self):
        line = (120, 120, 180, 130)
        self.assertEqual(plan([block(("noise", line))], ("plain text", (118, 118, 200, 140))).protected, [line])
        out = plan([block(("prose", line))], ("plain text", (105, 105, 495, 295)))
        self.assertEqual((out.protected, out.uncertain), ([], 1))

    def test_table_stays_with_table_policy(self):
        out = plan([block(("cell", (120, 120, 180, 130)))], ("table", (110, 110, 300, 200)))
        self.assertEqual((out.protected, out.uncertain), ([], 0))

    def test_label_cut_by_figure_edge(self):
        edge = (250, 94, 320, 106)
        self.assertEqual(plan([block(("Pre-training", edge))], ("abandon", (250, 95, 320, 105))).protected, [edge])
        # The same geometry claimed as prose stays with the translator.
        out = plan([block(("Pre-training", edge))], ("plain text", (250, 60, 320, 106)))
        self.assertEqual((out.protected, out.uncertain), ([], 1))
        # A full-width line crossing the border is not a label.
        self.assertEqual(plan([block(("long body line", (100, 92, 500, 106)))]).protected, [])

    def test_descriptive_subcaption_translates_unless_it_cannot_be_erased(self):
        lines = (("(a) In-distribution objects,", (120, 250, 200, 258)), ("items in drawer", (120, 260, 170, 268)))
        blocks = [block(*lines)]
        out = plan_page(blocks, result(("figure", FIGURE)), lambda: None)
        self.assertEqual((out.protected, out.subcaptions), ([], 2))
        # Text nested in a form XObject would stay visible below a translation.
        nested = plan_page(blocks, result(("figure", FIGURE)), lambda: set())
        self.assertEqual((len(nested.protected), nested.subcaptions), (2, 0))
        self.assertEqual(plan([block(("(a) Peg variations", (120, 250, 200, 258)))]).subcaptions, 1)
        for label in ("(a)", "(b) Fmax", "(a) Frm0 (b) I0 (c) Frm (d) dI (e) mean", "(c) dI", "Action Expert for robot policy"):
            self.assertEqual(len(plan([block((label, (120, 250, 200, 258)))]).protected), 1, label)

    def test_author_list_kept_without_touching_other_front_matter(self):
        head, names = ("Physical Intelligence", (250, 100, 350, 110)), (120, 112, 480, 120)
        more = (120, 122, 480, 130)
        front = [block(head, ("Kevin Black, Noah Brown, Allen Z. Ren, Jost Tobias Springenberg,", names),
                       ("Lachy Groom, Adrian Li-Bell, and Laura van der Meer1*", more)),
                 block(("Abstract—Robots must work.", (100, 200, 500, 210)))]
        region = ("plain text", (110, 98, 490, 132))
        self.assertEqual(sorted(author_lines(front, result(region))), sorted([head[1], names, more]))
        for text in ("Keywords: Robot Learning, Computer Vision, Tactile Sensing",
                     "Stanford University, Carnegie Mellon University, Google Research",
                     "We study Robots, Cameras, and Deep Learning in homes", "Toyota Research Institute, Cambridge, USA"):
            self.assertEqual(author_lines([block((text, names))], result(region)), [], text)
        # Names below the abstract are citations or acknowledgements.
        later = block(("Kevin Black, Noah Brown, Allen Ren", (120, 230, 480, 240)))
        self.assertEqual(author_lines([front[1], later], result()), [])

    def test_page_without_figures_is_untouched(self):
        self.assertEqual(plan_page([block(("a", FIGURE))], result()).protected, [])


@unittest.skipIf(np is None, "layout adapter requires the engine dependencies")
class AdapterTests(unittest.TestCase):
    def run_model(self, config=None, rotation=0, crop=False):
        doc = pymupdf.open()
        page = doc.new_page(width=600, height=800)
        page.insert_text((120, 130), "Action Expert")
        page.insert_text((100, 400), "Body text.")
        page.set_rotation(rotation)
        if crop:
            page.set_cropbox(pymupdf.Rect(10, 10, 590, 790))
        original = result(("figure", FIGURE), ("plain text", (90, 380, 500, 410)))
        model = SimpleNamespace(stride=32, handle_document=lambda pages, *_: ((p, original) for p in pages))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {hook_report.ENV: tmp}), \
                patch.object(figure_layout, "emit_marker") as marker:
            pages = [SimpleNamespace(page_number=0)]
            ((_, out),) = FigureLayoutModel(model).handle_document(
                pages, doc, config or SimpleNamespace(ocr_workaround=False), None)
            report = json.loads(next(Path(tmp).glob("figures-*.json")).read_text())
        return original, out, report, marker.call_args.args[0]

    def test_only_label_gets_reference_box(self):
        for rotation in (0, 90, 270):
            original, out, report, log = self.run_model(rotation=rotation)
            self.assertEqual(len(original.boxes), 2)
            added = out.boxes[2:]
            self.assertEqual([out.names[b.cls] for b in added], ["reference"])
            self.assertTrue(pymupdf.Rect(added[0].xyxy).contains(pymupdf.Point(150, 126)))
            self.assertNotIn("reference", original.names.values())
            self.assertEqual((report["status"], report["count"], report["figures"]), ("applied", 1, 1))
            self.assertIn("page=1 figures=1 protected=1", log)

    def test_nested_text_is_distinguished_from_page_text(self):
        inner = pymupdf.open()
        inner.new_page(width=200, height=100).insert_text((10, 50), "nested words")
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "page words")
        self.assertIsNone(page_level_lines(doc, 0))
        page.show_pdf_page(pymupdf.Rect(50, 100, 250, 200), inner, 0)
        self.assertEqual({text for text, *_ in page_level_lines(doc, 0)}, {"page words"})
        self.assertIn("nested words", doc[0].get_text())

    def test_conflicting_figure_font_is_renamed_in_a_copy_only(self):
        def paper(path, conflict):
            figure = pymupdf.open()
            page = figure.new_page(width=200, height=100)
            page.insert_font("F1", fontbuffer=pymupdf.Font("helv").buffer)  # Two-byte Type0 font.
            page.insert_text((10, 50), "Full model", fontname="F1")
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((50, 50), "body", fontname="helv")
            page.show_pdf_page(pymupdf.Rect(50, 100, 250, 200), figure, 0)
            if conflict:
                simple = next(f[0] for f in page.get_fonts() if f[4] == "helv")
                owner, key = figure_fonts._font_dict(doc, page.xref)
                doc.xref_set_key(owner, f"{key}/F1" if key else "F1", f"{simple} 0 R")
            doc.save(path)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "paper.pdf"
            for conflict in (False, True):
                paper(source, conflict)
                before = source.read_bytes()
                config = SimpleNamespace(input_file=str(source), should_translate_page=lambda number: True)
                temporary, count = figure_fonts.prepare_input(config)
                self.assertEqual(source.read_bytes(), before)
                self.assertEqual(count, int(conflict))
                if not conflict:
                    self.assertIsNone(temporary)
                    self.assertEqual(config.input_file, str(source))
                    continue
                with temporary, pymupdf.open(source) as old, pymupdf.open(config.input_file) as new:
                    self.assertEqual(Path(config.input_file).name, source.name)
                    self.assertEqual(new[0].get_pixmap().samples, old[0].get_pixmap().samples)
                    self.assertEqual(new[0].get_text(), old[0].get_text())

    def test_ocr_and_unexpected_cropbox_keep_native_result(self):
        original, out, report, _ = self.run_model(SimpleNamespace(ocr_workaround=True))
        self.assertIs(out, original)
        self.assertEqual(report["status"], "ocr")
        with self.assertLogs(figure_layout.logger, "WARNING"):
            original, out, report, _ = self.run_model(crop=True)
        self.assertIs(out, original)
        self.assertEqual(report["status"], "native")


class WiringTests(unittest.TestCase):
    def config(self, **data):
        return Config(dict(engine="pdf2zh_next", service="bing", next_service="bing", **data))

    def test_option_defaults_off_and_yields_to_forced_ocr(self):
        self.assertFalse(self.config().skip_figure_text)
        self.assertTrue(self.config(skipFigureTextTranslation="true").skip_figure_text)
        forced = self.config(skipFigureTextTranslation="true", ocr="true")
        self.assertFalse(forced.skip_figure_text)
        self.assertIn("figures", forced.ocr_fallbacks)

    def test_command_only_changes_when_enabled(self):
        base = ["python", "-m", "pdf2zh_next.main", "in.pdf"]
        self.assertEqual(prepare_table_runtime_command(base), base)
        command = prepare_table_runtime_command(base + ["--zotero-math-compat", FLAG])
        self.assertEqual(command[3:], ["none", "--zotero-math-compat", FLAG, "in.pdf"])

    def test_unverified_engine_falls_back_with_a_specific_message(self):
        with patch.object(figure_layout, "version", return_value="9.9.9"), \
                patch.object(figure_layout, "emit_marker") as marker, \
                self.assertLogs(figure_layout.logger, "WARNING"):
            figure_layout.install_figure_layout_policy()()
        text = [message for pattern, message in _FALLBACK_MARKERS if pattern.search(marker.call_args.args[0])]
        self.assertEqual(len(text), 1)
        self.assertIn("图片内部文字保护", text[0])


if __name__ == "__main__":
    unittest.main()
