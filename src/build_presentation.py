"""Build a clean, academic 16:9 presentation (19 main + 4 backup slides) from real CSV results."""

from __future__ import annotations

import pathlib
from typing import Iterable, Sequence

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
SLIDE_FIG_DIR = FIG_DIR / "slides"
RES_DIR = ROOT / "results"
OUT_PPTX = ROOT / "STARE_Vessel_Segmentation_Presentation.pptx"

# Color Palette: White/Light bg, Dark Navy primary, Teal accent
NAVY = RGBColor(0x0F, 0x29, 0x42)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_SOFT = RGBColor(0xE6, 0xF4, 0xF1)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

FONT_NAME = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_slide_bg(slide, color: RGBColor = WHITE) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str | None = None, slide_label: str = "") -> None:
    """Consistent top title bar (32-34 pt) + subtle teal accent rule + slide number (16 pt)."""
    # Thin top navy stripe
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Title box
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(11.3), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_NAME
    r.font.size = Pt(32)
    r.font.bold = True
    r.font.color.rgb = NAVY

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.82), Inches(11.8), Inches(0.35))
        stf = sb.text_frame
        stf.word_wrap = True
        stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
        sp = stf.paragraphs[0]
        sr = sp.add_run()
        sr.text = subtitle
        sr.font.name = FONT_NAME
        sr.font.size = Pt(18)
        sr.font.color.rgb = TEXT_MUTED

    rule_y = Inches(1.20) if subtitle else Inches(0.92)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), rule_y, Inches(12.23), Inches(0.03))
    rule.fill.solid()
    rule.fill.fore_color.rgb = TEAL
    rule.line.fill.background()

    # Footer: project tag & slide number (minimum 16 pt!)
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(9.0), Inches(0.35))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = "Retinal Blood Vessel Segmentation (STARE)  |  Classical Image Processing"
    fr.font.name = FONT_NAME
    fr.font.size = Pt(16)
    fr.font.color.rgb = TEXT_MUTED

    nb = slide.shapes.add_textbox(Inches(11.5), Inches(7.05), Inches(1.28), Inches(0.35))
    ntf = nb.text_frame
    ntf.margin_right = ntf.margin_top = 0
    np_ = ntf.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = slide_label
    nr.font.name = FONT_NAME
    nr.font.size = Pt(16)
    nr.font.bold = True
    nr.font.color.rgb = NAVY


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = " ".join(text.split())


def add_bullets(
    slide,
    bullets: Sequence[str],
    left: float,
    top: float,
    width: float,
    height: float,
    font_pt: int = 19,
    space_after_pt: int = 10,
    enforce_limit: bool = True,
) -> None:
    """Add <= 4 bullets, each <= 10 words, cleanly spaced."""
    assert font_pt >= 16, f"Font below 16 pt: {font_pt}"
    if enforce_limit:
        assert len(bullets) <= 4, f"Too many bullets ({len(bullets)}): {bullets}"
        for b in bullets:
            wc = len(b.split())
            assert wc <= 10, f"Bullet exceeds 10 words ({wc}): {b}"

    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, b in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        r_dot = p.add_run()
        r_dot.text = "▪  "
        r_dot.font.name = FONT_NAME
        r_dot.font.size = Pt(font_pt)
        r_dot.font.bold = True
        r_dot.font.color.rgb = TEAL

        r_txt = p.add_run()
        r_txt.text = b
        r_txt.font.name = FONT_NAME
        r_txt.font.size = Pt(font_pt)
        r_txt.font.color.rgb = TEXT_DARK


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: Sequence[str],
    fill_color: RGBColor = BG_LIGHT,
    accent_color: RGBColor = TEAL,
    title_pt: int = 19,
    body_pt: int = 17,
) -> None:
    assert title_pt >= 16 and body_pt >= 16
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = fill_color
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.0)

    # Top accent strip inside card
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.07))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_NAME
    r0.font.size = Pt(title_pt)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    for line in body_lines:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = line
        r.font.name = FONT_NAME
        r.font.size = Pt(body_pt)
        r.font.color.rgb = TEXT_DARK


def add_kpi_box(slide, left: float, top: float, width: float, height: float, value: str, label: str) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = TEAL_SOFT
    box.line.color.rgb = TEAL
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.06), Inches(width - 0.16), Inches(height - 0.12))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_NAME
    r1.font.size = Pt(28)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_NAME
    r2.font.size = Pt(16)
    r2.font.bold = True
    r2.font.color.rgb = TEAL


def add_picture_fit(
    slide,
    img_path: pathlib.Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    caption: str | None = None,
) -> None:
    """Insert image preserving exact aspect ratio, plus optional >=16pt caption below."""
    cap_h = 0.34 if caption else 0.0
    avail_h = max_h - cap_h
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / avail_h > aspect:
        draw_h = avail_h
        draw_w = draw_h * aspect
    else:
        draw_w = max_w
        draw_h = draw_w / aspect
    x = left + (max_w - draw_w) / 2.0
    y = top + (avail_h - draw_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(draw_w), height=Inches(draw_h))

    if caption:
        cb = slide.shapes.add_textbox(Inches(left), Inches(y + draw_h + 0.04), Inches(max_w), Inches(0.30))
        ctf = cb.text_frame
        ctf.word_wrap = True
        ctf.margin_left = ctf.margin_right = ctf.margin_top = ctf.margin_bottom = 0
        cp = ctf.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run()
        cr.text = caption
        cr.font.name = FONT_NAME
        cr.font.size = Pt(16)
        cr.font.italic = True
        cr.font.color.rgb = TEXT_MUTED


def add_styled_table(
    slide,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    left: float,
    top: float,
    width: float,
    height: float,
    col_widths: Sequence[float] | None = None,
    font_pt: int = 16,
    highlight_row_idx: int | None = None,
) -> None:
    assert font_pt >= 16, f"Table font below 16pt: {font_pt}"
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = table_shape.table

    if col_widths is not None:
        for j, cw in enumerate(col_widths):
            table.columns[j].width = Inches(cw)

    def style_cell(cell, text: str, bg: RGBColor, fg: RGBColor, bold: bool = False, align=PP_ALIGN.CENTER):
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.02)
        cell.margin_bottom = Inches(0.02)
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT_NAME
        r.font.size = Pt(font_pt)
        r.font.bold = bold
        r.font.color.rgb = fg

    for j, h in enumerate(headers):
        style_cell(table.cell(0, j), h, NAVY, WHITE, bold=True, align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)

    for i, row in enumerate(rows):
        is_hl = highlight_row_idx is not None and i == highlight_row_idx
        bg = TEAL_SOFT if is_hl else (ROW_ALT if i % 2 == 1 else WHITE)
        for j, val in enumerate(row):
            style_cell(
                table.cell(i + 1, j),
                str(val),
                bg,
                NAVY if is_hl else TEXT_DARK,
                bold=is_hl,
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER,
            )


def build_deck() -> pathlib.Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # Load verified CSVs
    df_sel = pd.read_csv(RES_DIR / "dataset_selection.csv")
    df_t1 = pd.read_csv(RES_DIR / "table1_per_image_final.csv")
    df_t2 = pd.read_csv(RES_DIR / "table2_method_comparison.csv")
    df_t3 = pd.read_csv(RES_DIR / "table3_healthy_vs_pathological.csv")
    df_t4 = pd.read_csv(RES_DIR / "table4_preprocessing_ablation.csv")
    df_vk = pd.read_csv(RES_DIR / "table_interobserver_vk_per_image.csv")

    # =========================================================================
    # SLIDE 1: TITLE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, WHITE)
    top_band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.22))
    top_band.fill.solid()
    top_band.fill.fore_color.rgb = NAVY
    top_band.line.fill.background()

    accent_bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.15), Inches(0.10), Inches(2.55))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.10), Inches(1.10), Inches(11.3), Inches(2.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.space_after = Pt(10)
    r = p.add_run()
    r.text = "Retinal Blood Vessel Segmentation from Color Fundus Images"
    r.font.name = FONT_NAME
    r.font.size = Pt(36)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.space_after = Pt(14)
    r2 = p2.add_run()
    r2.text = "End-to-End Classical Image Processing Pipeline on the STARE Dataset"
    r2.font.name = FONT_NAME
    r2.font.size = Pt(22)
    r2.font.color.rgb = TEAL
    r2.font.bold = True

    p3 = tf.add_paragraph()
    r3 = p3.add_run()
    r3.text = "Basil Hassan Ahmed   |   Hassan Hashim Bayomi   |   Mohamed Sharif Ahmed"
    r3.font.name = FONT_NAME
    r3.font.size = Pt(20)
    r3.font.bold = True
    r3.font.color.rgb = TEXT_DARK

    meta_box = s.shapes.add_textbox(Inches(1.10), Inches(3.95), Inches(11.0), Inches(0.95))
    mtf = meta_box.text_frame
    mp1 = mtf.paragraphs[0]
    mr1 = mp1.add_run()
    mr1.text = "Course: Medical Image Processing   |   Instructor: Course Instructor   |   Date: December 6, 2026"
    mr1.font.name = FONT_NAME
    mr1.font.size = Pt(18)
    mr1.font.color.rgb = TEXT_MUTED

    # 4 Headline KPI Callouts
    add_kpi_box(s, 1.10, 5.15, 2.60, 1.25, "12 Images", "6 Healthy / 6 Pathol.")
    add_kpi_box(s, 4.00, 5.15, 2.60, 1.25, "0.9596", "Mean ROC AUC")
    add_kpi_box(s, 6.90, 5.15, 2.60, 1.25, "0.797 / 0.959", "Sens. / Spec.")
    add_kpi_box(s, 9.80, 5.15, 2.60, 1.25, "0.742", "Dice (vs vk 0.738)")

    num_tb = s.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.35))
    np_ = num_tb.text_frame.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = "1 / 23"
    nr.font.name = FONT_NAME
    nr.font.size = Pt(16)
    nr.font.bold = True
    nr.font.color.rgb = NAVY

    add_notes(
        s,
        "Good afternoon. Today we present our Medical Image Processing course project on retinal blood vessel segmentation using strictly classical techniques without deep learning. "
        "We evaluated a complete end-to-end pipeline on 12 STARE fundus images, achieving an ROC AUC of 0.9596 and a Dice score of 0.742 strictly inside the field of view."
    )

    # =========================================================================
    # SLIDE 2: MOTIVATION & PROBLEM
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Motivation & Clinical Problem", "Why automated retinal vessel analysis matters", "2 / 23")
    add_bullets(
        s,
        [
            "Retinal vessel geometry provides direct non-invasive systemic biomarkers.",
            "Diabetic retinopathy, hypertension, and AMD alter vessel caliber.",
            "Manual pixel tracing is slow and varies across graders.",
            "Classical filtering needs zero training labels and remains interpretable.",
        ],
        0.55, 1.50, 5.7, 3.2, font_pt=20,
    )
    add_card(
        s, 0.55, 4.85, 5.7, 1.90,
        "Core Technical Challenges",
        [
            "• Uneven illumination & circular aperture edges.",
            "• Bright exudates, drusen & dark hemorrhages.",
            "• Capillary widths range from 1 px to >15 px.",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=20, body_pt=18,
    )
    add_card(
        s, 6.55, 1.50, 6.2, 1.55,
        "Diabetic Retinopathy (DR)",
        ["Microaneurysms, hard exudates, hemorrhages, and neovascularization reshape vessel trees."],
        title_pt=20, body_pt=18,
    )
    add_card(
        s, 6.55, 3.25, 6.2, 1.55,
        "Hypertensive & Arteriosclerotic Disease",
        ["Arteriolar narrowing, increased tortuosity, and arteriovenous nicking track vascular risk."],
        title_pt=20, body_pt=18,
    )
    add_card(
        s, 6.55, 5.00, 6.2, 1.75,
        "AMD & Vascular Occlusions (CRAO / CRVO)",
        ["Drusen, choroidal neovascularization, and occlusions demand reliable automated vascular screening."],
        title_pt=20, body_pt=18,
    )
    add_notes(
        s,
        "Retinal blood vessels are the only microvasculature directly observable in vivo without invasive procedures. "
        "Pathologies such as diabetic retinopathy, hypertension, AMD, and vascular occlusions alter vessel width, tortuosity, and branching. "
        "Manual tracing is tedious and differs across human graders, so classical interpretable image processing offers a fast, label-free alternative."
    )

    # =========================================================================
    # SLIDE 3: OBJECTIVES & DATASET
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Objectives & STARE Dataset Cohort", "12 curated images (6 healthy, 6 pathological) with inside-FOV evaluation", "3 / 23")
    add_bullets(
        s,
        [
            "Selected 12 unambiguous STARE images (605×700 RGB).",
            "Primary GT: Adam Hoover (ah); secondary: vk.",
            "Excluded im0077 due to conflicting diagnostic label.",
            "Automated eroded FOV mask prevents rim bias.",
        ],
        0.55, 1.38, 5.05, 2.70, font_pt=18, space_after_pt=6,
    )
    add_card(
        s, 0.55, 4.42, 5.05, 2.42,
        "Automated FOV Mask Pipeline",
        [
            "1. Grayscale + 7×7 Gaussian blur",
            "2. Threshold max(38, 0.48×Otsu)",
            "3. Open 19×19 + Largest Component",
            "4. Close 25×25 + Hole Fill + Erode r=6",
            "→ 70–77% frame; 95.6–99.2% ah kept",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    short_diag = {
        "im0081": "Normal",
        "im0162": "Normal",
        "im0163": "Normal",
        "im0235": "Normal",
        "im0240": "Normal (Dim)",
        "im0255": "Normal",
        "im0001": "Background DR",
        "im0002": "CNV & Arteriosclerotic",
        "im0003": "Large Drusen & GA",
        "im0005": "CRAO & CRVO",
        "im0044": "Retinitis Lesion",
        "im0139": "Background DR",
    }
    ds_rows = [
        [r["image_id"], str(r["stare_code"]), r["group"], short_diag[r["image_id"]]]
        for _, r in df_sel.iterrows()
    ]
    add_styled_table(
        s,
        ["Image", "Code", "Group", "Diagnosis"],
        ds_rows,
        left=5.80, top=1.40, width=7.00, height=5.45,
        col_widths=[1.25, 0.90, 1.65, 3.20], font_pt=16,
    )
    add_notes(
        s,
        "We curated 12 images from the STARE dataset: 6 healthy retinas and 6 pathological retinas covering diabetic retinopathy, choroidal neovascularization, drusen, vascular occlusion, and retinitis. "
        "We excluded im0077 because the official STARE registry marks it with conflicting normal and hypertensive labels. "
        "Adam Hoover's annotations serve as primary ground truth and Valentina Kouznetsova's as secondary observer, evaluated strictly inside our automatically eroded FOV masks."
    )

    # =========================================================================
    # SLIDE 4: PIPELINE OVERVIEW
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Classical Pipeline Overview", "Seven modular stages with zero deep learning", "4 / 23")

    stages = [
        ("1. Input & FOV", "605×700 RGB\nEroded FOV Mask"),
        ("2. Channel", "Green (G) Band\nHighest CNR/FDR"),
        ("3. Denoise & Shade", "Median 3×3\nPadded Median 55×55"),
        ("4. Histogram", "CLAHE (2.0, 4×4)\nLocal Contrast"),
        ("5. Spatial Filter", "Nguyen MSLD\n12 Orientations"),
        ("6. Binarize & Clean", "Triangle + CC<80\n+ Blob Filter"),
        ("7. Validation", "Inside-FOV Metrics\nROC / AUC & vk"),
    ]
    # Two clean rows of cards (4 top, 3 bottom) with arrows
    positions = [
        (0.55, 1.55), (3.70, 1.55), (6.85, 1.55), (10.00, 1.55),
        (1.60, 4.15), (5.25, 4.15), (8.90, 4.15),
    ]
    for idx, ((st_title, st_body), (px, py)) in enumerate(zip(stages, positions)):
        is_final = idx in (3, 4, 5)
        add_card(
            s, px, py, 2.75, 1.85,
            st_title, st_body.split("\n"),
            fill_color=TEAL_SOFT if is_final else BG_LIGHT,
            accent_color=TEAL if is_final else NAVY,
            title_pt=20, body_pt=18,
        )
        # Arrow to next in row
        if idx in (0, 1, 2):
            arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(px + 2.81), Inches(py + 0.72), Inches(0.32), Inches(0.38))
            arr.fill.solid(); arr.fill.fore_color.rgb = TEAL; arr.line.fill.background()
        elif idx in (4, 5):
            arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(px + 2.86), Inches(py + 0.72), Inches(0.75), Inches(0.38))
            arr.fill.solid(); arr.fill.fore_color.rgb = TEAL; arr.line.fill.background()

    # Down arrow connecting row 1 stage 4 -> row 2 stage 5
    down_note = s.shapes.add_textbox(Inches(0.55), Inches(6.25), Inches(12.2), Inches(0.55))
    dp = down_note.text_frame.paragraphs[0]
    dp.alignment = PP_ALIGN.CENTER
    dr = dp.add_run()
    dr.text = "Every spatial kernel and histogram operation pads the FOV border outward via Euclidean distance extrapolation."
    dr.font.name = FONT_NAME
    dr.font.size = Pt(18)
    dr.font.bold = True
    dr.font.color.rgb = NAVY

    add_notes(
        s,
        "This flowchart summarizes our seven-stage classical pipeline. "
        "We extract the green channel inside an eroded FOV mask, suppress grain with a 3-by-3 median filter, flatten illumination via a 55-by-55 padded median background estimate, and enhance local contrast using tuned CLAHE. "
        "Finally, Nguyen's Multi-Scale Line Detector highlights vessels across 12 orientations, followed by Triangle thresholding, morphological cleaning, and strict inside-FOV evaluation."
    )

    # =========================================================================
    # SLIDE 5: COLOR SPACE & CHANNEL SELECTION
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Color Space & Channel Selection", "Green channel maximizes hemoglobin absorption contrast", "5 / 23")
    add_picture_fit(
        s, SLIDE_FIG_DIR / "slide5_channels.png",
        0.55, 1.32, 12.23, 2.75,
        caption="STARE im0081 decomposed into RGB and CIE L* channels; Green (G) yields highest vessel-to-background contrast.",
    )
    add_bullets(
        s,
        [
            "Hemoglobin peaks at 540–580 nm green light absorption.",
            "Red saturates poorly; Blue suffers heavy sensor noise.",
            "Green achieves highest CNR (0.975) and FDR (0.511).",
            "Hue wraps around red, causing high variance (±0.469).",
        ],
        0.55, 4.30, 5.20, 2.55, font_pt=18, space_after_pt=8,
    )
    ch_rows = [
        ["R", "0.040±0.034", "0.260±0.139", "0.043±0.040", "8.30", "0.587"],
        ["G (Best)", "0.201±0.033", "0.975±0.279", "0.511±0.275", "4.60", "0.767"],
        ["B", "0.202±0.207", "0.332±0.207", "0.075±0.074", "2.18", "0.598"],
        ["H (HSV)", "0.239±0.075", "0.636±0.469", "0.303±0.388", "3.61", "0.803"],
        ["L* (LAB)", "0.099±0.028", "0.616±0.140", "0.199±0.075", "6.03", "0.680"],
    ]
    add_styled_table(
        s,
        ["Ch.", "Weber", "CNR", "FDR", "SNR", "AUC"],
        ch_rows,
        left=5.90, top=4.22, width=6.88, height=2.55,
        col_widths=[1.05, 1.40, 1.40, 1.40, 0.80, 0.83], font_pt=16, highlight_row_idx=1,
    )
    add_notes(
        s,
        "Comparing RGB, HSV, and CIE LAB channels inside the FOV confirms our physical expectation. "
        "Oxyhemoglobin and deoxyhemoglobin absorb green light strongly, so the green channel achieves the highest CNR of 0.975 and Fisher discriminant ratio of 0.511, over 2.5 times higher than lightness L-star. "
        "Although Hue shows a slightly higher raw AUC, its circular wraparound near red produces extreme instability, making green the clear choice."
    )

    # =========================================================================
    # SLIDE 6: NOISE REDUCTION & ILLUMINATION CORRECTION
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Denoising & Illumination Correction", "Padded large-median shade subtraction eliminates FOV rim halos", "6 / 23")
    add_picture_fit(
        s, FIG_DIR / "fig2_denoising_illumination.png",
        0.50, 1.35, 6.75, 5.45,
        caption="im0240: naive blur leaks black border inward; padded 55×55 median produces flat background.",
    )
    den_rows = [
        ["None", "0.901", "0.975", "26.28 dB", "0.5797"],
        ["Gaussian 5×5", "0.046", "0.904", "36.22 dB", "0.8955"],
        ["Median 3×3", "0.439", "0.948", "36.80 dB", "0.8908"],
        ["Bilateral d=5", "0.312", "0.918", "28.03 dB", "0.7793"],
    ]
    add_styled_table(
        s,
        ["Denoiser", "Noise", "CNR", "Syn PSNR", "SSIM"],
        den_rows,
        left=7.30, top=1.38, width=5.50, height=2.10,
        col_widths=[1.50, 0.85, 0.85, 1.25, 1.05], font_pt=16, highlight_row_idx=2,
    )
    ill_rows = [
        ["Raw NoCorr", "24.81", "19.06", "0.948", "0.761"],
        ["Naive Blur", "14.42", "29.47", "1.183", "0.819"],
        ["Norm. Gauss", "9.73", "2.56", "1.734", "0.921"],
        ["Padded Med55", "6.73", "1.15", "1.882", "0.947"],
    ]
    add_styled_table(
        s,
        ["Illumination", "BG Std", "Rim Bias", "CNR", "Raw AUC"],
        ill_rows,
        left=7.30, top=3.68, width=5.50, height=2.10,
        col_widths=[1.65, 0.90, 1.00, 0.90, 1.05], font_pt=16, highlight_row_idx=3,
    )
    add_bullets(
        s,
        [
            "Median 3×3 leads PSNR (36.80 dB) and vessel CNR.",
            "Padded 55×55 median cuts Rim Bias 29.47 → 1.15.",
        ],
        7.30, 5.95, 5.50, 0.90, font_pt=17, space_after_pt=6,
    )
    add_notes(
        s,
        "On mixed Gaussian and impulse noise, 3-by-3 median filtering achieved the highest synthetic PSNR of 36.80 dB while preserving real vessel CNR at 0.948, whereas bilateral filtering left impulse spikes unsmoothed. "
        "For illumination correction, blurring directly across the FOV boundary leaks dark pixels inward, creating a rim bias of 29.47. "
        "Extrapolating the FOV border and subtracting a 55-by-55 median background drops rim bias to 1.15 and jumps raw AUC from 0.761 to 0.947."
    )

    # =========================================================================
    # SLIDE 7: HISTOGRAM EQUALIZATION (GHE)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Manual Global Histogram Equalization (GHE)", "Implemented from scratch in NumPy and verified against OpenCV", "7 / 23")
    add_card(
        s, 0.55, 1.40, 6.00, 2.20,
        "Mathematical Formulation (From Scratch)",
        [
            "• PDF:  p(k) = h(k) / N   (computed inside FOV)",
            "• CDF:  c(k) = Σ_{j=0..k} p(j)",
            "• Map:  T(k) = round( (Σ h(j) − h(k₀)) / (N − h(k₀)) × 255 )",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=19, body_pt=17,
    )
    add_bullets(
        s,
        [
            "Exact 0-pixel max difference vs cv2.equalizeHist.",
            "FOV masking prevents 30% dark border bias.",
            "GHE over-stretches narrow flat background grain.",
            "Noise jumps 18× (0.486 → 8.661); Frangi AUC drops.",
        ],
        6.80, 1.45, 6.00, 2.15, font_pt=18,
    )
    add_picture_fit(
        s, SLIDE_FIG_DIR / "slide7_ghe.png",
        0.55, 3.72, 12.23, 3.15,
        caption="im0240: GHE creates sparse quantization spikes and mottled background noise (Entropy=4.56 bits, Frangi AUC=0.8214 vs 0.9238 Base).",
    )
    add_notes(
        s,
        "We implemented global histogram equalization from scratch in NumPy using the exact non-zero CDF offset formula and verified zero pixel difference against OpenCV equalizeHist across all 12 images. "
        "Inside the pipeline, we mask histogram counts strictly to the FOV so exterior black margins do not skew the CDF. "
        "However, because background flattening narrows the intensity peak, GHE aggressively stretches background grain by 18 times, producing mottled blotches and dropping Frangi AUC to 0.8214."
    )

    # =========================================================================
    # SLIDE 8: CLAHE PARAMETER TUNING
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "CLAHE Hyperparameter Tuning", "Balancing local vessel contrast against background noise amplification", "8 / 23")
    add_picture_fit(
        s, FIG_DIR / "fig3_clahe_sweep.png",
        0.55, 1.32, 12.23, 3.20,
        caption="18-configuration grid sweep across all 12 STARE images inside FOV (clipLimit 1–6 × tileGridSize 4×4, 8×8, 16×16).",
    )
    add_kpi_box(s, 0.55, 4.78, 2.55, 1.15, "2.0", "Optimal clipLimit")
    add_kpi_box(s, 3.30, 4.78, 2.55, 1.15, "4 × 4", "Optimal tileGridSize")
    add_kpi_box(s, 6.05, 4.78, 2.55, 1.15, "0.9263", "Peak Frangi AUC")
    add_bullets(
        s,
        [
            "FOV-padded input avoids tile boundary halos.",
            "Higher clipLimit raises CNR (2.05 → 2.39) steadily.",
            "Noise grows linearly (0.89 → 2.82), hurting AUC.",
            "clipLimit=2.0, 4×4 maximizes AUC and entropy.",
        ],
        8.85, 4.68, 4.00, 2.15, font_pt=17, space_after_pt=5,
    )
    add_notes(
        s,
        "To avoid global noise blowup, we tuned CLAHE across six clip limits from 1 to 6 and three tile grids on FOV-padded images. "
        "While raising clipLimit increases vessel CNR, background Immerkaer noise climbs linearly from 0.89 to 2.82, degrading downstream Frangi AUC past clipLimit 2.0. "
        "The 4-by-4 grid with clipLimit 2.0 achieved the peak Frangi AUC of 0.9263 with controlled noise at 1.292 and the highest information entropy of 6.10 bits."
    )

    # =========================================================================
    # SLIDE 9: HISTOGRAM MATCHING
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Manual Histogram Matching (Specification)", "Aligning every retina's FOV CDF to healthy reference im0163", "9 / 23")
    add_picture_fit(
        s, SLIDE_FIG_DIR / "slide9_histmatch.png",
        0.55, 1.35, 12.23, 3.05,
        caption="Dim im0240 matched to healthy reference im0163: output CDF aligns directly onto reference CDF.",
    )
    add_card(
        s, 0.55, 4.55, 5.95, 2.25,
        "Reference Selection: im0163 (Healthy)",
        [
            "• Highest composite score among 6 healthy images (10.488)",
            "• Vessel CNR = 2.494,  Background SNR = 21.03",
            "• Wide dynamic range (P99 − P1 = 66.0 gray levels)",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    add_bullets(
        s,
        [
            "Maps each level via z*(k) = argmin |G(z) − s_k|.",
            "Verified vs skimage: MAE=0.000, Pearson r=1.000000.",
            "Normalizes dim images with minimal noise (0.581).",
            "Achieves strong Frangi AUC (0.9314) across cohort.",
        ],
        6.75, 4.65, 6.00, 2.20, font_pt=18,
    )
    add_notes(
        s,
        "We also implemented histogram specification from scratch by matching each image's FOV CDF to a single high-quality healthy reference. "
        "Among the six healthy images, im0163 scored highest on contrast, background SNR, and dynamic range. "
        "Our NumPy implementation matched scikit-image with zero mean absolute error and elevated dim images like im0240 while keeping background noise near 0.581."
    )

    # =========================================================================
    # SLIDE 10: PREPROCESSING COMPARISON & DECISION
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Preprocessing Comparison & Final Choice", "Ablation on the final MSLD pipeline strictly inside FOV", "10 / 23")
    add_picture_fit(
        s, FIG_DIR / "fig3b_histogram_comparison.png",
        0.50, 1.35, 6.35, 5.45,
        caption="Visual images, PDFs, and CDFs on im0240 across Base, GHE, CLAHE, and Histogram Matching.",
    )
    ab_rows = [
        ["None (Raw Green)", "0.9577", "0.760", "0.892", "0.698"],
        ["Base (Med3 + Med55)", "0.9568", "0.761", "0.890", "0.692"],
        ["Base + GHE (FOV)", "0.9325", "0.345", "0.983", "0.420"],
        ["Base + CLAHE (2.0, 4×4)", "0.9596", "0.797", "0.959", "0.742"],
        ["Base + HistMatch", "0.9586", "0.781", "0.963", "0.743"],
    ]
    add_styled_table(
        s,
        ["Preprocessing", "AUC", "Sens.", "Spec.", "Dice"],
        ab_rows,
        left=7.00, top=1.40, width=5.80, height=2.95,
        col_widths=[2.40, 0.90, 0.85, 0.85, 0.80], font_pt=16, highlight_row_idx=3,
    )
    add_card(
        s, 7.00, 4.55, 5.80, 2.25,
        "Decision: Base + CLAHE (2.0, 4×4)",
        [
            "• Highest MSLD AUC (0.9596) and Sensitivity (0.797)",
            "• Eliminates unnormalized Spec. instability (±0.275 → ±0.014)",
            "• Avoids GHE collapse (Sens. 0.345) & adapts locally",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    add_notes(
        s,
        "Testing all five preprocessing variants on the final Multi-Scale Line Detector clarifies the tradeoff. "
        "Without histogram normalization, Triangle thresholding suffers huge specificity variance of plus or minus 0.275, and GHE collapses sensitivity to 0.345. "
        "Both CLAHE and Histogram Matching stabilize specificity above 0.959, and we select CLAHE because it achieves the highest AUC of 0.9596 and highest sensitivity of 0.797."
    )

    # =========================================================================
    # SLIDE 11: VESSEL FILTERS (1/2) — MATCHED & GABOR
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Spatial Vessel Filters (1/2): Matched & Gabor", "Oriented directional templates detect dark tubular centerlines", "11 / 23")
    add_picture_fit(
        s, SLIDE_FIG_DIR / "slide11_mf_gabor.png",
        0.55, 1.35, 12.23, 3.00,
        caption="Filter responses on im0081: both Matched Filter and Multi-Scale Gabor isolate branching vascular centerlines.",
    )
    add_card(
        s, 0.55, 4.50, 5.95, 2.35,
        "Chaudhuri Matched Filter (1989)",
        [
            "• K_θ(u,v) = −exp(−u² / 2σ²) − m_θ,   |u|≤3σ, |v|≤L/2",
            "• Parameters: σ = 1.8, L = 9 px, 12 angles (15° step)",
            "• Zero-mean + L2 norm; max positive response",
            "• Result: AUC = 0.9441 ± 0.0238  |  CNR = 1.964",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=19, body_pt=17,
    )
    add_card(
        s, 6.80, 4.50, 5.95, 2.35,
        "Multi-Scale 2-D Gabor Bank (Soares 2006)",
        [
            "• g(u,v) = exp(−(u² + γ²v²) / 2σ²) cos(2πu / λ) − m",
            "• Parameters: σ∈{1.5, 2.5, 3.5}, γ=0.5, λ=3.5σ, 12 angles",
            "• Applied to I_inv = 255 − I; L1-normalized kernels",
            "• Result: AUC = 0.9579 ± 0.0203  |  CNR = 2.180",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    add_notes(
        s,
        "Moving to spatial filtering, Chaudhuri's matched filter models a vessel's cross-section as an inverted Gaussian profile rotated across 12 orientations, reaching an AUC of 0.9441. "
        "Extending to multiple scales, the even-symmetric 2-D Gabor filter bank spans sigmas 1.5, 2.5, and 3.5 with elongation gamma 0.5, capturing both fine capillaries and thick arcades cleanly. "
        "This multi-scale directional selectivity raises AUC to 0.9579 and response CNR to 2.180."
    )

    # =========================================================================
    # SLIDE 12: VESSEL FILTERS (2/2) — FRANGI, MSLD & EDGE DETECTORS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Spatial Vessel Filters (2/2): Frangi, MSLD & Edges", "Why oriented ridge/line detectors outperform plain edge operators", "12 / 23")
    add_picture_fit(
        s, SLIDE_FIG_DIR / "slide12_frangi_edge.png",
        0.55, 1.35, 12.23, 3.00,
        caption="im0081: Frangi & MSLD peak along vessel centers, whereas Sobel produces hollow double edges and Canny fractures.",
    )
    add_card(
        s, 0.55, 4.50, 3.90, 2.35,
        "Frangi Hessian (1998)",
        [
            "• R_B = |λ₁|/|λ₂|, S = √(λ₁²+λ₂²)",
            "• σ∈[1.0..4.0], black_ridges=True",
            "• Clean bg, weak at junctions",
            "• AUC = 0.9269 ± 0.0303",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=18, body_pt=16,
    )
    add_card(
        s, 4.70, 4.50, 3.95, 2.35,
        "Nguyen MSLD (2013) [Best]",
        [
            "• S_l = max_θ L_θ(I_inv) − N_W(I_inv)",
            "• l∈{5,9,13,15}, W=15, 12 angles",
            "• Averaged w/ z-scored I_inv",
            "• AUC = 0.9596 ± 0.0189",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=18, body_pt=16,
    )
    add_card(
        s, 8.90, 4.50, 3.88, 2.35,
        "Why Edge Detectors Fail",
        [
            "• Sobel gives hollow double edges",
            "• Fires on exudates & disc rim",
            "• Canny yields broken 1-px lines",
            "• Sobel AUC = 0.7446 ± 0.0436",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=18, body_pt=16,
    )
    add_notes(
        s,
        "Frangi vesselness uses multi-scale Hessian eigenvalues to suppress flat tissue cleanly, reaching 0.9269 AUC, though it attenuates vessel crossings where both eigenvalues are comparable. "
        "Nguyen's Multi-Scale Line Detector measures oriented line prominence above a 15-by-15 window across four lengths, achieving our highest AUC of 0.9596. "
        "By contrast, Sobel and Canny edge detectors peak along both vessel boundaries, creating hollow double contours and dropping AUC to 0.7446."
    )

    # =========================================================================
    # SLIDE 13: BINARIZATION & POST-PROCESSING
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Binarization & Morphological Post-Processing", "Triangle thresholding + geometric artifact removal inside FOV", "13 / 23")
    add_picture_fit(
        s, SLIDE_FIG_DIR / "slide13_binarization.png",
        0.55, 1.35, 12.23, 2.95,
        caption="im0001 (BDR exudates): red pixels in right panel highlight noise specks and compact artifacts removed by cleaning.",
    )
    th_rows = [
        ["Otsu", "0.777", "0.959", "0.717", "0.732"],
        ["Isodata", "0.784", "0.956", "0.709", "0.730"],
        ["Triangle (Final)", "0.797", "0.959", "0.702", "0.742"],
        ["Hysteresis", "0.848", "0.939", "0.644", "0.721"],
    ]
    add_styled_table(
        s,
        ["Threshold", "Sens.", "Spec.", "Prec.", "Dice"],
        th_rows,
        left=0.55, top=4.45, width=5.65, height=2.35,
        col_widths=[1.85, 0.95, 0.95, 0.95, 0.95], font_pt=16, highlight_row_idx=2,
    )
    cl_rows = [
        ["Raw Triangle", "12,919", "6,225", "0.676", "0.733"],
        ["+ CC < 80 px", "11,310", "6,713", "0.701", "0.741"],
        ["+ Close & Fill", "11,446", "6,677", "0.699", "0.740"],
        ["+ Blob Filter", "11,248", "6,679", "0.702", "0.742"],
    ]
    add_styled_table(
        s,
        ["Cleaning Stage", "FP (px)", "FN (px)", "Prec.", "Dice"],
        cl_rows,
        left=6.45, top=4.45, width=6.33, height=2.35,
        col_widths=[1.95, 1.15, 1.15, 1.04, 1.04], font_pt=16, highlight_row_idx=3,
    )
    add_notes(
        s,
        "Because vessels occupy less than 10 percent of the retina, their response histograms are heavily skewed. "
        "Triangle thresholding adapts naturally to this tail, outperforming Otsu and Isodata at Dice 0.742, while on drusen image im0003 Triangle boosts Dice from 0.534 to 0.671. "
        "Morphological cleaning—pruning components under 80 pixels, closing 1-pixel reflex gaps, and filtering compact round blobs—cuts false positives by 12.9 percent from 12,919 to 11,248 pixels."
    )

    # =========================================================================
    # SLIDE 14: VALIDATION PROTOCOL
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Quantitative Validation Protocol", "All pixel counts, thresholds, and ROC curves restricted strictly to FOV", "14 / 23")
    add_bullets(
        s,
        [
            "Evaluate TP, TN, FP, FN solely inside M_fov.",
            "Exclude ~30% black margins to prevent inflated Specificity.",
            "Primary GT: ah; secondary benchmark: human grader vk.",
            "Sweep response inside M_fov via sklearn roc_curve.",
        ],
        0.55, 1.45, 5.75, 2.55, font_pt=19,
    )
    add_card(
        s, 0.55, 4.20, 5.75, 2.55,
        "ROC & Mean Curve Methodology",
        [
            "1. Extract continuous scores y_score[fov] ∈ [0, 1]",
            "2. Sweep all unique thresholds → (FPR, TPR) & AUC",
            "3. Interpolate TPR onto 1001-pt FPR grid [0, 1]",
            "4. Report Mean ± 1 Std ROC + observer vk star",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    metrics_cards = [
        ("Sensitivity (Recall)", "TP / (TP + FN)"),
        ("Specificity", "TN / (TN + FP)"),
        ("Accuracy", "(TP + TN) / N_fov"),
        ("Precision", "TP / (TP + FP)"),
        ("Dice / F1 Score", "2·TP / (2·TP + FP + FN)"),
        ("Jaccard (IoU)", "TP / (TP + FP + FN)"),
    ]
    for idx, (mtitle, mform) in enumerate(metrics_cards):
        col = idx % 2
        row = idx // 2
        add_card(
            s, 6.60 + col * 3.15, 1.45 + row * 1.80, 2.95, 1.55,
            mtitle, [mform],
            fill_color=BG_LIGHT, accent_color=NAVY, title_pt=18, body_pt=18,
        )
    add_notes(
        s,
        "To ensure fair evaluation, every confusion-matrix count, threshold, and ROC curve is computed strictly inside the eroded FOV mask. "
        "This avoids inflating specificity and accuracy with the dark 30 percent exterior frame. "
        "For threshold-independent comparison, we sweep the continuous response inside the FOV, interpolate each image's ROC onto a uniform 1001-point grid, and plot mean curves alongside observer vk."
    )

    # =========================================================================
    # SLIDE 15: RESULTS — METHOD COMPARISON & ROC
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Experimental Results: Method Comparison", "MSLD + Triangle achieves 0.9596 AUC and 0.742 Dice inside FOV", "15 / 23")
    add_kpi_box(s, 0.55, 1.35, 2.90, 1.05, "0.9596", "Mean ROC AUC")
    add_kpi_box(s, 3.65, 1.35, 2.90, 1.05, "0.797", "Sensitivity")
    add_kpi_box(s, 6.75, 1.35, 2.90, 1.05, "0.959", "Specificity")
    add_kpi_box(s, 9.85, 1.35, 2.90, 1.05, "0.742", "Dice (vs vk 0.738)")

    m_rows = [
        ["Matched (Otsu)", "0.657", "0.974", "0.697", "0.9441"],
        ["Matched (Hyst.)", "0.748", "0.958", "0.711", "0.9441"],
        ["Gabor (Otsu)", "0.725", "0.957", "0.695", "0.9579"],
        ["Frangi (Otsu)", "0.224", "0.998", "0.348", "0.9269"],
        ["Frangi (Tri.)", "0.656", "0.977", "0.696", "0.9269"],
        ["Sobel (Otsu)", "0.523", "0.899", "0.444", "0.7446"],
        ["MSLD (Otsu)", "0.777", "0.959", "0.732", "0.9596"],
        ["MSLD (Tri., Final)", "0.797", "0.959", "0.742", "0.9596"],
        ["Observer vk vs ah", "0.894", "0.934", "0.738", "—"],
    ]
    add_styled_table(
        s,
        ["Method (n=12)", "Sens.", "Spec.", "Dice", "AUC"],
        m_rows,
        left=0.55, top=2.60, width=6.10, height=4.20,
        col_widths=[2.30, 0.92, 0.92, 0.92, 1.04], font_pt=16, highlight_row_idx=7,
    )
    add_picture_fit(
        s, FIG_DIR / "fig6_roc_curves.png",
        6.80, 2.55, 6.00, 4.25,
        caption="Per-image MSLD ROC (left) & multi-method mean ROC with observer vk (right).",
    )
    add_notes(
        s,
        "Across all 12 images, our final Multi-Scale Line Detector with Triangle thresholding and cleaning achieved 0.797 sensitivity, 0.959 specificity, 0.941 accuracy, and 0.742 Dice, with an AUC of 0.9596. "
        "Note how Otsu collapsed on sparse Frangi maps at 0.224 sensitivity, whereas Triangle restored Frangi to 0.656 sensitivity and 0.696 Dice. "
        "On the ROC plot, MSLD and Gabor track closely near the top-left corner right beside the human second observer vk star."
    )

    # =========================================================================
    # SLIDE 16: HEALTHY VS PATHOLOGICAL & LITERATURE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Healthy vs. Pathological & Benchmark Comparison", "Group breakdown, inter-observer vk, and classical literature", "16 / 23")
    g_rows = [
        ["Matched (Otsu)", "Healthy", "0.656", "0.988", "0.747", "0.9570"],
        ["Matched (Otsu)", "Pathol.", "0.658", "0.959", "0.648", "0.9313"],
        ["Gabor (Otsu)", "Healthy", "0.730", "0.978", "0.766", "0.9726"],
        ["Gabor (Otsu)", "Pathol.", "0.720", "0.936", "0.625", "0.9431"],
        ["Frangi (Tri.)", "Healthy", "0.737", "0.982", "0.780", "0.9413"],
        ["Frangi (Tri.)", "Pathol.", "0.575", "0.972", "0.613", "0.9126"],
        ["MSLD (Final)", "Healthy", "0.847", "0.965", "0.796", "0.9732"],
        ["MSLD (Final)", "Pathol.", "0.748", "0.952", "0.689", "0.9461"],
        ["Observer vk", "Healthy", "0.965", "0.920", "0.750", "—"],
        ["Observer vk", "Pathol.", "0.822", "0.949", "0.726", "—"],
    ]
    add_styled_table(
        s,
        ["Method", "Group", "Sens.", "Spec.", "Dice", "AUC"],
        g_rows,
        left=0.55, top=1.40, width=7.20, height=5.40,
        col_widths=[1.95, 1.15, 0.95, 0.95, 0.95, 1.25], font_pt=16, highlight_row_idx=6,
    )
    add_card(
        s, 8.00, 1.40, 4.80, 2.55,
        "Comparison vs. Literature",
        [
            "• Classical target: Sens 0.70–0.80, Spec 0.95+, AUC 0.90+",
            "• Ours: Sens 0.797, Spec 0.959, AUC 0.9596",
            "• Matches Soares (0.9614) & Nguyen (0.94–0.96)",
            "• Zero supervised training required",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    add_card(
        s, 8.00, 4.10, 4.80, 2.75,
        "Honest Differences & Gaps",
        [
            "• Observer vk Sens. is higher (0.894 vs 0.797) on sub-pixel capillaries, with lower Spec. (0.934).",
            "• Pathological retinas drop MSLD Dice 0.796 → 0.689.",
            "• Even vk Sens. drops 0.965 → 0.822 on pathology.",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=19, body_pt=17,
    )
    add_notes(
        s,
        "Stratifying results reveals that every method drops on pathological retinas: MSLD falls from 0.796 Dice on healthy images to 0.689 on pathological images. "
        "Even human observer vk drops in sensitivity from 0.965 to 0.822 on diseased cases, reflecting true clinical ambiguity. "
        "Compared with classical STARE literature, our unsupervised pipeline meets or exceeds published AUC and specificity benchmarks, while differing from vk primarily on faint sub-pixel capillaries."
    )

    # =========================================================================
    # SLIDE 17: FAILURE-CASE ANALYSIS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Failure-Case Analysis", "Best case (im0255) vs. worst pathological cases (TP=Green, FP=Red, FN=Blue)", "17 / 23")
    add_picture_fit(
        s, FIG_DIR / "fig7_failure_cases.png",
        0.55, 1.35, 6.45, 5.45,
        caption="im0255 (Dice=0.828) vs im0002 (0.580), im0003 (0.671), im0001 (0.682).",
    )
    add_bullets(
        s,
        [
            "Inter-lesion crevices trigger red FP webs in im0002/0003/0001.",
            "Thick arcades (>15 px) saturate W=15 window in im0001.",
            "Dim temporal capillaries fall below threshold (blue FNs).",
            "STARE aperture notch adds minor rim FP triangles.",
        ],
        7.20, 1.55, 5.55, 2.85, font_pt=18,
    )
    add_card(
        s, 7.20, 4.65, 5.55, 2.15,
        "Quantitative Worst-Case Breakdown",
        [
            "• im0002 (CNV): Dice=0.580, FP=18,971, Prec=0.502",
            "• im0003 (Drusen): Dice=0.671, Sens=0.663, Spec=0.972",
            "• im0001 (BDR Exudates): Dice=0.682, FN=9,731",
            "• im0240 (Healthy Dim): Dice=0.741, Sens=0.655",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=19, body_pt=17,
    )
    add_notes(
        s,
        "Inspecting TP, FP, and FN error maps highlights why our worst cases failed. "
        "In im0002, im0003, and im0001, dark tissue valleys trapped between bright CNV rings, drusen clusters, and hard exudates elevate the local 15-by-15 window mean, causing red false-positive webs. "
        "Meanwhile, major temporal arcades wider than 15 pixels in im0001 saturate the window interior, producing blue false-negative trunks alongside faint temporal capillaries in dim im0240."
    )

    # =========================================================================
    # SLIDE 18: CONCLUSION & FUTURE WORK
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Conclusion & Future Work", "Key findings, honest limitations, and concrete next steps", "18 / 23")
    add_card(
        s, 0.55, 1.45, 5.95, 3.05,
        "Three Key Findings",
        [
            "1. Preprocessing matters: Green + padded Median55",
            "    + CLAHE (2.0, 4×4) stabilizes Spec. & boosts AUC.",
            "2. Oriented ridge/line detectors (MSLD 0.9596,",
            "    Gabor 0.9579) dominate edge detectors (0.7446).",
            "3. Triangle thresholding + blob cleaning hits",
            "    Dice 0.742, matching human vk vs ah (0.738).",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=20, body_pt=18,
    )
    add_card(
        s, 0.55, 4.70, 5.95, 2.05,
        "Key Limitations",
        [
            "• Inter-exudate & drusen crevices mimic dark vessels.",
            "• Fixed W=15 window attenuates >15 px thick arcades.",
            "• Lower sensitivity on dim capillaries (im0240: 0.655).",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=20, body_pt=18,
    )
    add_card(
        s, 6.80, 1.45, 5.95, 5.30,
        "Three Concrete Classical Improvements",
        [
            "1. Bright-Lesion Masking Before Filtering",
            "    Detect hyper-reflective exudates/drusen in yellow",
            "    or red channels and inpaint before computing N_W.",
            "",
            "2. Multi-Window MSLD + Gabor Fusion",
            "    Extend window to W∈{15, 25} or fuse with Gabor",
            "    to preserve wide optic-disc vessel trunks.",
            "",
            "3. Vascular Graph Connectivity Pruning",
            "    Trace connected trees from confident trunks to",
            "    recover faint capillaries while pruning lesion webs.",
        ],
        fill_color=BG_LIGHT, accent_color=TEAL, title_pt=20, body_pt=18,
    )
    add_notes(
        s,
        "In summary, disciplined FOV-aware preprocessing, tuned CLAHE, Nguyen's Multi-Scale Line Detector, and Triangle thresholding with morphological cleaning achieved 0.9596 AUC and 0.742 Dice without deep learning. "
        "Our main limitations are inter-lesion crevice false positives and thick-vessel attenuation in pathological retinas. "
        "Three concrete improvements—pre-masking bright exudates, expanding window scales to 25 pixels, and applying graph connectivity pruning—directly target those failure modes."
    )

    # =========================================================================
    # SLIDE 19: THANK YOU + QUESTIONS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, WHITE)
    top_b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.22))
    top_b.fill.solid(); top_b.fill.fore_color.rgb = NAVY; top_b.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.0), Inches(1.85), Inches(11.3), Inches(2.2))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(14)
    r = p.add_run()
    r.text = "Thank You — Questions?"
    r.font.name = FONT_NAME
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(10)
    r2 = p2.add_run()
    r2.text = "Retinal Blood Vessel Segmentation on STARE (Classical Image Processing)"
    r2.font.name = FONT_NAME
    r2.font.size = Pt(22)
    r2.font.color.rgb = TEAL
    r2.font.bold = True

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = "Basil Hassan Ahmed   |   Hassan Hashim Bayomi   |   Mohamed Sharif Ahmed"
    r3.font.name = FONT_NAME
    r3.font.size = Pt(20)
    r3.font.color.rgb = TEXT_DARK

    add_kpi_box(s, 1.75, 4.55, 3.00, 1.25, "0.9596", "Mean ROC AUC")
    add_kpi_box(s, 5.15, 4.55, 3.00, 1.25, "0.797 / 0.959", "Sens. / Spec.")
    add_kpi_box(s, 8.55, 4.55, 3.00, 1.25, "0.742", "Dice (vs vk 0.738)")

    num_tb = s.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(1.0), Inches(0.35))
    np_ = num_tb.text_frame.paragraphs[0]
    np_.alignment = PP_ALIGN.RIGHT
    nr = np_.add_run()
    nr.text = "19 / 23"
    nr.font.name = FONT_NAME
    nr.font.size = Pt(16)
    nr.font.bold = True
    nr.font.color.rgb = NAVY

    add_notes(
        s,
        "Thank you for your attention. We are happy to answer any questions about our preprocessing pipeline, spatial filter formulations, or quantitative validation, and we have backup slides with per-image tables and mathematical details."
    )

    # =========================================================================
    # BACKUP SLIDE B1: DETAILED PER-IMAGE TABLE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Backup B1: Per-Image Results (Final Pipeline)", "CLAHE (2.0, 4×4) + MSLD + Triangle + Morphological Cleaning (Inside FOV)", "B1 (20/23)")
    t1_rows = []
    for _, r in df_t1.iterrows():
        t1_rows.append([
            r["image_id"],
            "Heal." if r["group"] == "Healthy" else "Path.",
            f"{int(r['TP']):,}",
            f"{int(r['FP']):,}",
            f"{int(r['FN']):,}",
            f"{r['Sensitivity']:.3f}",
            f"{r['Specificity']:.3f}",
            f"{r['Accuracy']:.3f}",
            f"{r['Precision']:.3f}",
            f"{r['Dice']:.3f}",
            f"{r['IoU']:.3f}",
            f"{r['AUC']:.4f}",
        ])
    t1_rows.append([
        "Mean±Std", "n=12", "—", "—", "—",
        f"{df_t1['Sensitivity'].mean():.3f}",
        f"{df_t1['Specificity'].mean():.3f}",
        f"{df_t1['Accuracy'].mean():.3f}",
        f"{df_t1['Precision'].mean():.3f}",
        f"{df_t1['Dice'].mean():.3f}",
        f"{df_t1['IoU'].mean():.3f}",
        f"{df_t1['AUC'].mean():.4f}",
    ])
    add_styled_table(
        s,
        ["Image", "Grp", "TP", "FP", "FN", "Sens.", "Spec.", "Acc.", "Prec.", "Dice", "IoU", "AUC"],
        t1_rows,
        left=0.45, top=1.35, width=12.43, height=5.55,
        col_widths=[1.25, 0.80, 1.05, 1.05, 1.05, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.23],
        font_pt=16, highlight_row_idx=12,
    )
    add_notes(
        s,
        "This backup table lists exact pixel-level counts and segmentation metrics for all 12 STARE images inside the FOV. "
        "Healthy retinas span Dice scores from 0.741 on dim im0240 up to 0.828 on im0255, with AUCs up to 0.9857 on im0163. "
        "Pathological cases span 0.580 on im0002 up to 0.743 on im0139."
    )

    # =========================================================================
    # BACKUP SLIDE B2: MATCHED FILTER MATH & KERNEL CONSTRUCTION
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Backup B2: Chaudhuri Matched Filter Math", "Kernel rotation, zero-mean centering, and 12-orientation max response", "B2 (21/23)")
    add_card(
        s, 0.55, 1.45, 6.00, 5.30,
        "Kernel Construction Equations",
        [
            "1. Rotate grid coordinates by θ_k = k·π / 12  (k=0..11):",
            "     u =  x cos(θ) + y sin(θ)",
            "     v = −x sin(θ) + y cos(θ)",
            "",
            "2. Gaussian cross-section over active support S_θ:",
            "     S_θ = { (x,y) : |u| ≤ 3σ  and  |v| ≤ L/2 }",
            "     K_θ(x,y) = −exp(−u² / (2σ²)) − m_θ   on S_θ",
            "",
            "3. Zero-mean & L2 normalization:",
            "     m_θ = mean_{(x,y)∈S_θ}(−exp(−u²/(2σ²)))",
            "     K_θ ← K_θ / ||K_θ||₂   ⇒   Σ K_θ = 0",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=20, body_pt=17,
    )
    add_card(
        s, 6.80, 1.45, 5.95, 2.55,
        "Parameter Justification",
        [
            "• σ = 1.8 px matches typical medium capillary radius.",
            "• L = 9 px integrates piecewise-linear vessel segments.",
            "• 12 orientations (15° step) cover all vessel angles.",
            "• Response: R_MF = max_{θ} max(0, I_pre * K_θ).",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=20, body_pt=18,
    )
    add_card(
        s, 6.80, 4.20, 5.95, 2.55,
        "Measured Performance (n=12, Inside FOV)",
        [
            "• Response CNR = 1.964 ± 0.294",
            "• Mean ROC AUC = 0.9441 ± 0.0238",
            "• Otsu Binary: Sens = 0.657, Spec = 0.974, Dice = 0.697",
            "• Hysteresis Binary: Sens = 0.748, Spec = 0.958, Dice = 0.711",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=20, body_pt=18,
    )
    add_notes(
        s,
        "Chaudhuri's matched filter rotates an inverted Gaussian cross-section across 12 angles spaced by 15 degrees. "
        "Zero-mean centering over the active support guarantees zero response on flat retinal background, while L2 normalization ensures uniform gain across orientations. "
        "Pairing the matched filter with hysteresis thresholding lifts sensitivity from 0.657 to 0.748."
    )

    # =========================================================================
    # BACKUP SLIDE B3: CLAHE ALGORITHM EXPLAINED
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Backup B3: CLAHE Algorithm & Padding Details", "How Zuiderveld's Contrast Limited AHE prevents noise blowup", "B3 (22/23)")
    b3_steps = [
        ("1. FOV Border Extrapolation", "Extend retinal edge outward via Euclidean distance transform so boundary tiles contain zero black-margin artifacts."),
        ("2. Contextual Tile Partition", "Divide the 605×700 image into a 4×4 grid (~151×175 px tiles) to adapt to local vascular illumination."),
        ("3. Histogram Clipping & Redistribution", "Clip local bin counts exceeding clipLimit=2.0 and redistribute clipped pixels uniformly across all 256 bins."),
        ("4. Bilinear Interpolation", "Interpolate pixel intensity using CDF mappings from the four nearest tile centers to eliminate block seams."),
    ]
    for idx, (bt, bb) in enumerate(b3_steps):
        col = idx % 2
        row = idx // 2
        add_card(
            s, 0.55 + col * 6.25, 1.45 + row * 2.15, 5.95, 1.90,
            bt, [bb],
            fill_color=TEAL_SOFT if idx in (0, 2) else BG_LIGHT,
            accent_color=TEAL if idx in (0, 2) else NAVY,
            title_pt=20, body_pt=18,
        )
    add_card(
        s, 0.55, 5.75, 12.20, 1.10,
        "Quantitative Tradeoff Across clipLimit (4×4 Grid)",
        ["clipLimit=1.0: AUC 0.9252, Noise 0.89   |   clipLimit=2.0 (Chosen): AUC 0.9263, Noise 1.29, CNR 2.200   |   clipLimit=6.0: AUC 0.9085, Noise 2.82"],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=18, body_pt=17,
    )
    add_notes(
        s,
        "CLAHE improves upon standard adaptive histogram equalization by capping the slope of the local CDF via clipLimit. "
        "Before tiling, we extrapolate the FOV boundary outward so tiles straddling the circular rim do not over-enhance dark margins. "
        "Clamped pixels are redistributed uniformly across bins, and bilinear interpolation across the four surrounding tile centers removes blocking artifacts."
    )

    # =========================================================================
    # BACKUP SLIDE B4: ROC / AUC COMPUTATION DETAILS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    set_slide_bg(s)
    add_header(s, "Backup B4: Inside-FOV ROC & AUC Computation", "Threshold-independent validation and multi-image curve aggregation", "B4 (23/23)")
    add_card(
        s, 0.55, 1.45, 5.95, 5.30,
        "Exact Computation Pipeline",
        [
            "1. Mask Extraction:",
            "    y_true = ah[fov_mask].astype(uint8)",
            "    y_score = resp[fov_mask].astype(float64)",
            "",
            "2. Per-Image ROC & AUC:",
            "    fpr, tpr, _ = sklearn.metrics.roc_curve(y_true, y_score)",
            "    auc_i = sklearn.metrics.auc(fpr, tpr)",
            "",
            "3. Mean Curve Aggregation (n=12):",
            "    Interpolate TPR onto 1001-pt grid fpr_grid ∈ [0, 1]",
            "    Plot Mean TPR ± 1 Std shaded band",
            "    Overlay observer vk at (1 − Spec_vk, Sens_vk)",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=20, body_pt=17,
    )
    add_card(
        s, 6.80, 1.45, 5.95, 2.55,
        "Why Inside-FOV ROC Matters",
        [
            "• STARE exterior contains ~125,000 non-retinal pixels.",
            "• Including exterior zeros artificially drops FPR by ~30%.",
            "• Inside-FOV evaluation keeps ~300k true retinal pixels.",
        ],
        fill_color=TEAL_SOFT, accent_color=TEAL, title_pt=20, body_pt=18,
    )
    add_card(
        s, 6.80, 4.20, 5.95, 2.55,
        "AUC Summary Across Spatial Detectors",
        [
            "• Multi-Scale Line (MSLD):  0.9596 ± 0.0189",
            "• Multi-Scale Gabor Bank:  0.9579 ± 0.0203",
            "• Chaudhuri Matched Filter: 0.9441 ± 0.0238",
            "• Frangi Hessian: 0.9269   |   Sobel Edge: 0.7446",
        ],
        fill_color=BG_LIGHT, accent_color=NAVY, title_pt=20, body_pt=18,
    )
    add_notes(
        s,
        "To compute ROC curves without bias, we extract only the ~300,000 retinal pixels inside each eroded FOV mask and pass them to scikit-learn roc_curve and trapezoidal auc. "
        "We then interpolate each image's true positive rate onto a shared 1001-point false positive grid to compute the mean ROC curve and plus-or-minus one standard deviation band. "
        "Observer vk is plotted as a single star marker at 1 minus specificity 0.066 and sensitivity 0.894."
    )

    prs.save(OUT_PPTX)
    print(f"Saved {len(prs.slides)}-slide presentation to: {OUT_PPTX}")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
