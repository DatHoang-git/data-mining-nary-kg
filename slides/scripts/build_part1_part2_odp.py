#!/usr/bin/env python3
"""Build native editable ODP deck for Opening + Part 1 + Part 2,
preserving VNU-UET master pages and assets from 'Báo cáo cuối kì Data Mining.odp'.
"""

from pathlib import Path
import zipfile
from lxml import etree as ET

ROOT = Path("/mnt/lamviec/PROJECTS/Data Mining")
TEMPLATE_ODP = ROOT / "Báo cáo cuối kì Data Mining.odp"
FIG_DIR = ROOT / "figures/custom"
OUT_ODP = ROOT / "slides/Data_Mining_Part1_Part2.odp"

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
    "xlink": "http://www.w3.org/1999/xlink",
    "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
    "presentation": "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0",
    "manifest": "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0",
    "loext": "urn:org:documentfoundation:names:experimental:office:xmlns:loext:1.0",
    "draw_ext": "http://openoffice.org/2010/draw",
}


def q(prefix: str, tag: str) -> str:
    return f"{{{NS[prefix]}}}{tag}"


class StyleRegistry:
    def __init__(self, auto_styles_el):
        self.auto_styles_el = auto_styles_el
        self.cache = {}
        self.counter = 1

    def _next_name(self, prefix: str) -> str:
        name = f"{prefix}{self.counter}"
        self.counter += 1
        return name

    def graphic(
        self,
        fill="none",
        fill_color=None,
        fill_opacity=None,
        stroke="none",
        stroke_width="0cm",
        stroke_color=None,
        stroke_dash=None,
        valign="top",
        pad_t="0.10cm",
        pad_b="0.10cm",
        pad_l="0.16cm",
        pad_r="0.16cm",
        parent="standard",
        gradient_name=None,
    ) -> str:
        key = (
            "G", fill, fill_color, fill_opacity, stroke, stroke_width,
            stroke_color, stroke_dash, valign, pad_t, pad_b, pad_l, pad_r,
            parent, gradient_name,
        )
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("g_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {
                q("style", "name"): name,
                q("style", "family"): "graphic",
                q("style", "parent-style-name"): parent,
            },
        )
        gp_attrs = {
            q("draw", "stroke"): stroke,
            q("svg", "stroke-width"): stroke_width,
            q("draw", "fill"): fill,
            q("draw", "textarea-vertical-align"): valign,
            q("draw", "auto-grow-height"): "false",
            q("draw", "fit-to-size"): "false",
            q("style", "shrink-to-fit"): "false",
            q("fo", "padding-top"): pad_t,
            q("fo", "padding-bottom"): pad_b,
            q("fo", "padding-left"): pad_l,
            q("fo", "padding-right"): pad_r,
            q("fo", "wrap-option"): "wrap",
        }
        if fill_color:
            gp_attrs[q("draw", "fill-color")] = fill_color
        if fill_opacity:
            gp_attrs[q("draw", "opacity")] = fill_opacity
        if gradient_name:
            gp_attrs[q("draw", "fill-gradient-name")] = gradient_name
        if stroke_color:
            gp_attrs[q("svg", "stroke-color")] = stroke_color
        if stroke_dash:
            gp_attrs[q("draw", "stroke-dash")] = stroke_dash
        ET.SubElement(st, q("style", "graphic-properties"), gp_attrs)
        self.cache[key] = name
        return name

    def image_frame(self) -> str:
        return self.graphic(
            fill="none",
            stroke="none",
            pad_t="0cm",
            pad_b="0cm",
            pad_l="0cm",
            pad_r="0cm",
            parent="Object_20_with_20_no_20_fill_20_and_20_no_20_line",
        )

    def paragraph(
        self,
        align="left",
        line_height="120%",
        margin_top="0cm",
        margin_bottom="0.06cm",
        margin_left="0cm",
    ) -> str:
        key = ("P", align, line_height, margin_top, margin_bottom, margin_left)
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("p_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {q("style", "name"): name, q("style", "family"): "paragraph"},
        )
        ET.SubElement(
            st,
            q("style", "paragraph-properties"),
            {
                q("fo", "text-align"): align,
                q("fo", "line-height"): line_height,
                q("fo", "margin-top"): margin_top,
                q("fo", "margin-bottom"): margin_bottom,
                q("fo", "margin-left"): margin_left,
            },
        )
        self.cache[key] = name
        return name

    def text(
        self,
        size="10pt",
        color="#191919",
        weight="normal",
        style="normal",
        font="Noto Sans",
        position=None,
    ) -> str:
        key = ("T", size, color, weight, style, font, position)
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("t_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {q("style", "name"): name, q("style", "family"): "text"},
        )
        attrs = {
            q("fo", "font-size"): size,
            q("fo", "color"): color,
            q("fo", "font-weight"): weight,
            q("fo", "font-style"): style,
            q("style", "font-name"): font,
            q("fo", "font-family"): f"'{font}'",
            q("style", "font-name-asian"): font,
            q("style", "font-size-asian"): size,
            q("style", "font-weight-asian"): weight,
            q("style", "font-style-asian"): style,
            q("style", "font-name-complex"): font,
            q("style", "font-size-complex"): size,
            q("style", "font-weight-complex"): weight,
            q("style", "font-style-complex"): style,
        }
        if position:
            attrs[q("style", "text-position")] = position
        ET.SubElement(st, q("style", "text-properties"), attrs)
        self.cache[key] = name
        return name

    def table(self) -> str:
        key = ("TBL",)
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("tbl_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {q("style", "name"): name, q("style", "family"): "table"},
        )
        ET.SubElement(st, q("style", "table-properties"), {q("table", "border-model"): "collapsing"})
        self.cache[key] = name
        return name

    def table_col(self, width_cm: float) -> str:
        key = ("TCOL", round(width_cm, 3))
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("tcol_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {q("style", "name"): name, q("style", "family"): "table-column"},
        )
        ET.SubElement(
            st,
            q("style", "table-column-properties"),
            {q("style", "column-width"): f"{width_cm:.3f}cm"},
        )
        self.cache[key] = name
        return name

    def table_row(self, height_cm: float) -> str:
        key = ("TROW", round(height_cm, 3))
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("trow_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {q("style", "name"): name, q("style", "family"): "table-row"},
        )
        ET.SubElement(
            st,
            q("style", "table-row-properties"),
            {q("style", "min-row-height"): f"{height_cm:.3f}cm"},
        )
        self.cache[key] = name
        return name

    def table_cell(
        self,
        bg="#FFFFFF",
        border="0.5pt solid #D5DCE4",
        valign="middle",
        pad_v="0.09cm",
        pad_h="0.16cm",
    ) -> str:
        key = ("TCELL", bg, border, valign, pad_v, pad_h)
        if key in self.cache:
            return self.cache[key]
        name = self._next_name("tcell_custom_")
        st = ET.SubElement(
            self.auto_styles_el,
            q("style", "style"),
            {q("style", "name"): name, q("style", "family"): "table-cell"},
        )
        ET.SubElement(
            st,
            q("style", "graphic-properties"),
            {
                q("draw", "fill"): "solid",
                q("draw", "fill-color"): bg,
                q("draw", "textarea-vertical-align"): valign,
            },
        )
        ET.SubElement(
            st,
            q("style", "table-cell-properties"),
            {
                q("fo", "background-color"): bg,
                q("fo", "border"): border,
                q("fo", "padding-top"): pad_v,
                q("fo", "padding-bottom"): pad_v,
                q("fo", "padding-left"): pad_h,
                q("fo", "padding-right"): pad_h,
                q("style", "vertical-align"): valign,
            },
        )
        self.cache[key] = name
        return name


def add_paragraphs(parent_el, lines, reg: StyleRegistry):
    """Add rich text paragraphs.
    Each line is either:
      - (p_style, [(text, t_style), ...])
      - (p_style, text_str, t_style)
    """
    for item in lines:
        if len(item) == 3:
            p_st, txt, t_st = item
            spans = [(txt, t_st)]
        else:
            p_st, spans = item
        p = ET.SubElement(parent_el, q("text", "p"), {q("text", "style-name"): p_st})
        for txt, t_st in spans:
            if "\u2014" in txt:
                raise ValueError(f"Em-dash detected in slide text: {txt!r}")
            sp = ET.SubElement(p, q("text", "span"), {q("text", "style-name"): t_st})
            sp.text = txt


def add_rect(
    page_el,
    x: float,
    y: float,
    w: float,
    h: float,
    g_style: str,
    reg: StyleRegistry,
    lines=None,
    radius_cm: float = 0.0,
    name: str = None,
):
    attrs = {
        q("draw", "style-name"): g_style,
        q("draw", "layer"): "layout",
        q("svg", "x"): f"{x:.3f}cm",
        q("svg", "y"): f"{y:.3f}cm",
        q("svg", "width"): f"{w:.3f}cm",
        q("svg", "height"): f"{h:.3f}cm",
    }
    if radius_cm > 0:
        attrs[q("draw", "corner-radius")] = f"{radius_cm:.3f}cm"
    if name:
        attrs[q("draw", "name")] = name
    el = ET.SubElement(page_el, q("draw", "rect"), attrs)
    if lines:
        add_paragraphs(el, lines, reg)
    return el


def add_textbox(
    page_el,
    x: float,
    y: float,
    w: float,
    h: float,
    g_style: str,
    reg: StyleRegistry,
    lines,
):
    frame = ET.SubElement(
        page_el,
        q("draw", "frame"),
        {
            q("draw", "style-name"): g_style,
            q("draw", "layer"): "layout",
            q("svg", "x"): f"{x:.3f}cm",
            q("svg", "y"): f"{y:.3f}cm",
            q("svg", "width"): f"{w:.3f}cm",
            q("svg", "height"): f"{h:.3f}cm",
        },
    )
    tb = ET.SubElement(frame, q("draw", "text-box"))
    add_paragraphs(tb, lines, reg)
    return frame


def add_image(
    page_el,
    x: float,
    y: float,
    w: float,
    h: float,
    href: str,
    reg: StyleRegistry,
):
    frame = ET.SubElement(
        page_el,
        q("draw", "frame"),
        {
            q("draw", "style-name"): reg.image_frame(),
            q("draw", "layer"): "layout",
            q("svg", "x"): f"{x:.3f}cm",
            q("svg", "y"): f"{y:.3f}cm",
            q("svg", "width"): f"{w:.3f}cm",
            q("svg", "height"): f"{h:.3f}cm",
        },
    )
    img = ET.SubElement(
        frame,
        q("draw", "image"),
        {
            q("xlink", "href"): href,
            q("xlink", "type"): "simple",
            q("xlink", "show"): "embed",
            q("xlink", "actuate"): "onLoad",
        },
    )
    ET.SubElement(img, q("text", "p"))
    return frame


def add_header_and_footer(
    page_el,
    slide_num: int,
    eyebrow: str,
    title: str,
    eyebrow_color: str,
    footer_label: str,
    reg: StyleRegistry,
):
    # Fits strictly left of UET circular logo (x=22.85cm)
    p_left = reg.paragraph("left", "110%", "0cm", "0cm")
    t_eye = reg.text("9.5pt", eyebrow_color, "bold")
    t_title = reg.text("18.5pt", "#FFFFFF", "bold")
    g_trans = reg.graphic(valign="middle", pad_t="0cm", pad_b="0cm", pad_l="0cm", pad_r="0cm")

    add_textbox(page_el, 1.27, 0.25, 20.8, 0.45, g_trans, reg, [(p_left, eyebrow, t_eye)])
    add_textbox(page_el, 1.27, 0.72, 20.8, 1.15, g_trans, reg, [(p_left, title, t_title)])

    p_foot_l = reg.paragraph("left", "100%", "0cm", "0cm")
    p_foot_r = reg.paragraph("right", "100%", "0cm", "0cm")
    t_foot = reg.text("8.5pt", "#5A6772", "normal")
    t_num = reg.text("9pt", "#5A6772", "bold")

    add_textbox(page_el, 1.00, 13.70, 19.0, 0.42, g_trans, reg, [(p_foot_l, footer_label, t_foot)])
    add_textbox(page_el, 22.80, 13.70, 1.65, 0.42, g_trans, reg, [(p_foot_r, f"{slide_num} / 10", t_num)])


def add_notes(page_el, page_num: int, note_paragraphs, reg: StyleRegistry):
    notes = ET.SubElement(page_el, q("presentation", "notes"), {q("draw", "style-name"): "dp2"})
    frame = ET.SubElement(
        notes,
        q("draw", "frame"),
        {
            q("presentation", "style-name"): "pr8",
            q("draw", "layer"): "layout",
            q("svg", "x"): "1.905cm",
            q("svg", "y"): "12.065cm",
            q("svg", "width"): "15.239cm",
            q("svg", "height"): "11.429cm",
            q("presentation", "class"): "notes",
            q("presentation", "placeholder"): "true",
            q("presentation", "user-transformed"): "true",
        },
    )
    tb = ET.SubElement(frame, q("draw", "text-box"))
    p_note = reg.paragraph("left", "125%", "0cm", "0.14cm")
    t_note_bold = reg.text("12pt", "#191919", "bold")
    t_note = reg.text("12pt", "#191919", "normal")
    for label, text in note_paragraphs:
        if "\u2014" in text or "\u2014" in label:
            raise ValueError(f"Em-dash detected in notes: {text!r}")
        p = ET.SubElement(tb, q("text", "p"), {q("text", "style-name"): p_note})
        if label:
            sp1 = ET.SubElement(p, q("text", "span"), {q("text", "style-name"): t_note_bold})
            sp1.text = label
        sp2 = ET.SubElement(p, q("text", "span"), {q("text", "style-name"): t_note})
        sp2.text = text

    ET.SubElement(
        notes,
        q("draw", "page-thumbnail"),
        {
            q("draw", "style-name"): "gr8",
            q("draw", "layer"): "layout",
            q("svg", "x"): "1.059cm",
            q("svg", "y"): "1.905cm",
            q("svg", "width"): "16.933cm",
            q("svg", "height"): "9.524cm",
            q("draw", "page-number"): str(page_num),
            q("presentation", "class"): "page",
        },
    )


def add_table(page_el, x: float, y: float, w: float, h: float, col_widths, rows, reg: StyleRegistry):
    """rows: list of (row_height_cm, [(bg, [(p_style, [(txt, t_style), ...])]), ...])"""
    frame = ET.SubElement(
        page_el,
        q("draw", "frame"),
        {
            q("draw", "style-name"): reg.image_frame(),
            q("draw", "layer"): "layout",
            q("svg", "x"): f"{x:.3f}cm",
            q("svg", "y"): f"{y:.3f}cm",
            q("svg", "width"): f"{w:.3f}cm",
            q("svg", "height"): f"{h:.3f}cm",
        },
    )
    tbl = ET.SubElement(frame, q("table", "table"), {q("table", "style-name"): reg.table()})
    for cw in col_widths:
        ET.SubElement(tbl, q("table", "table-column"), {q("table", "style-name"): reg.table_col(cw)})
    for rh, cells in rows:
        tr = ET.SubElement(tbl, q("table", "table-row"), {q("table", "style-name"): reg.table_row(rh)})
        for cell_bg, cell_lines in cells:
            tc = ET.SubElement(
                tr,
                q("table", "table-cell"),
                {q("table", "style-name"): reg.table_cell(bg=cell_bg)},
            )
            add_paragraphs(tc, cell_lines, reg)
    return frame


def new_page(pres_el, idx: int, master: str) -> ET._Element:
    return ET.SubElement(
        pres_el,
        q("draw", "page"),
        {
            q("draw", "name"): f"page{idx}",
            q("draw", "style-name"): "dp1",
            q("draw", "master-page-name"): master,
        },
    )


def build_slides(pres_el, reg: StyleRegistry):
    # Reusable text/paragraph helpers
    p_l = reg.paragraph("left", "122%", "0cm", "0.06cm")
    p_l_tight = reg.paragraph("left", "115%", "0cm", "0.03cm")
    p_c = reg.paragraph("center", "118%", "0cm", "0.04cm")
    p_r = reg.paragraph("right", "115%", "0cm", "0.02cm")
    g_none = reg.graphic(valign="top", pad_t="0.04cm", pad_b="0.04cm", pad_l="0.08cm", pad_r="0.08cm")
    g_mid_none = reg.graphic(valign="middle", pad_t="0.04cm", pad_b="0.04cm", pad_l="0.08cm", pad_r="0.08cm")

    FOOTER_STD = "Khai phá Dữ liệu  |  Dự đoán Liên kết trên Đồ thị Tri thức Đa nguyên & Siêu quan hệ (2020-2026)"

    # =========================================================================
    # SLIDE 1: TRANG BÌA (Title Slide)
    # =========================================================================
    s1 = new_page(pres_el, 1, "Title_20_Slide")
    # Right-aligned VNU-UET header inside 2.15cm white top strip
    add_textbox(
        s1, 13.80, 0.36, 10.60, 1.65, g_mid_none, reg,
        [
            (p_r, "Vietnam National University", reg.text("10pt", "#114B9F", "bold")),
            (p_r, "University of Engineering and Technology", reg.text("10pt", "#114B9F", "bold")),
            (p_r, "Môn học: Khai phá Dữ liệu (Data Mining)", reg.text("9.5pt", "#191919", "normal")),
        ],
    )
    # Deep blue #114B9F hero panel
    g_hero_bg = reg.graphic(fill="solid", fill_color="#114B9F", stroke="none")
    add_rect(s1, 0.0, 2.22, 25.4, 10.95, g_hero_bg, reg)
    # Campus skyline background texture at bottom of blue panel
    add_image(s1, 0.0, 9.30, 25.4, 3.87, "Pictures/10000201000004B9000000F7FC90723BF0882D42.png", reg)
    # Right hero visual FIG-00_hero_einstein.png (560x520 -> aspect 1.077 -> 8.30 x 7.70)
    add_image(s1, 16.20, 3.05, 8.30, 7.70, "Pictures/FIG-00_hero_einstein.png", reg)

    # Teal pill badge
    g_hero_pill = reg.graphic(
        fill="solid", fill_color="#083B4C", stroke="solid", stroke_width="0.03cm",
        stroke_color="#4DB6AC", valign="middle", pad_t="0.04cm", pad_b="0.04cm", pad_l="0.20cm", pad_r="0.20cm",
    )
    add_rect(
        s1, 1.40, 2.65, 7.60, 0.62, g_hero_pill, reg,
        lines=[(p_c, "BÁO CÁO CUỐI KỲ   |   KHAI PHÁ DỮ LIỆU", reg.text("9.5pt", "#4DB6AC", "bold"))],
        radius_cm=0.30,
    )
    # Main title
    p_title1 = reg.paragraph("left", "118%", "0cm", "0.06cm")
    add_textbox(
        s1, 1.40, 3.55, 14.30, 3.30, g_none, reg,
        [
            (p_title1, "Dự đoán Liên kết trên", reg.text("22pt", "#FFFFFF", "bold")),
            (p_title1, "Đồ thị Tri thức Đa nguyên", reg.text("22pt", "#4DB6AC", "bold")),
            (p_title1, "và Siêu quan hệ", reg.text("22pt", "#FFFFFF", "bold")),
        ],
    )
    # English title + Subtitle
    add_textbox(
        s1, 1.40, 6.90, 14.30, 0.65, g_none, reg,
        [(p_l_tight, "Link Prediction in N-ary & Hyper-Relational Knowledge Graphs", reg.text("11.5pt", "#CBE0FF", "normal", "italic"))],
    )
    add_textbox(
        s1, 1.40, 7.65, 14.30, 1.50, g_none, reg,
        [(p_l, "Từ Biểu diễn Cục bộ, Lan truyền Toàn đồ thị đến Quy nạp Thế giới mở và Biểu diễn Phân tầng Thống nhất (2020-2026)", reg.text("10.5pt", "#EBF3FF", "normal"))],
    )
    # Metadata footer inside blue panel
    add_textbox(
        s1, 1.40, 10.65, 6.60, 2.00, g_none, reg,
        [
            (p_l_tight, "HỌC PHẦN", reg.text("8.5pt", "#A5C4EE", "bold")),
            (p_l_tight, "Khai phá Dữ liệu (Data Mining)", reg.text("10.5pt", "#FFFFFF", "bold")),
            (p_l_tight, "VNU University of Engineering and Technology", reg.text("9pt", "#DCE8F9", "normal")),
        ],
    )
    add_textbox(
        s1, 8.40, 10.65, 7.40, 2.00, g_none, reg,
        [
            (p_l_tight, "THÀNH VIÊN NHÓM", reg.text("8.5pt", "#A5C4EE", "bold")),
            (p_l_tight, "[Điền tên các thành viên nhóm]", reg.text("10.5pt", "#FFFFFF", "bold")),
            (p_l_tight, "Nhóm báo cáo chuyên đề N-ary & Hyper-Relational KG", reg.text("9pt", "#DCE8F9", "normal")),
        ],
    )
    # Bottom white bar date
    add_textbox(
        s1, 7.00, 13.36, 11.40, 0.65, g_mid_none, reg,
        [(p_c, "[Ngày báo cáo: .../2026]", reg.text("10.5pt", "#262626", "normal"))],
    )
    add_notes(
        s1, 1,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Kính chào cô và các bạn. Hôm nay nhóm xin trình bày chủ đề Dự đoán liên kết trên Đồ thị Tri thức Đa nguyên và Siêu quan hệ."),
            ("", "Thay vì nhìn đồ thị tri thức chỉ như các cặp quan hệ hai ngôi đơn giản, báo cáo tập trung vào cách các công trình tiêu biểu giai đoạn 2020-2026 biểu diễn và suy luận trên các sự kiện nhiều thực thể giàu ngữ cảnh trong thế giới thực."),
            ("Câu nối (Transition): ",
             "Để cô và các bạn dễ theo dõi mạch lập luận xuyên suốt, nhóm xin điểm qua cấu trúc 5 phần của bài trình bày."),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 2: LỘ TRÌNH TRÌNH BÀY (Outline / Agenda)
    # =========================================================================
    s2 = new_page(pres_el, 2, "Blank")
    add_header_and_footer(
        s2, 2,
        "CẤU TRÚC BÀI TRÌNH BÀY  |  OUTLINE",
        "Lộ trình 5 Phần theo Mạch Câu hỏi Cốt lõi",
        "#4DB6AC",
        FOOTER_STD,
        reg,
    )
    steps = [
        ("01", "#008080", "#E6F5F4", "Phần 1", "Bài toán & Động lực",
         "Vì sao bộ ba nhị phân không đủ?",
         "Số liệu Freebase, ví dụ Einstein, 3 thách thức & 6 bài báo."),
        ("02", "#D95F02", "#FFF6F0", "Phần 2", "Bản đồ Nghiên cứu",
         "Các hướng tiếp cận phân tách ra sao?",
         "3 hình thức hóa, Taxonomy 2025 & lộ trình 3 trục."),
        ("03", "#114B9F", "#EAF1FB", "Phần 3", "Tiến hóa 5 Phương pháp",
         "Từng kiến trúc giải quyết gì?",
         "HINGE -> StarE -> GRAN -> MetaNIR & UniHR."),
        ("04", "#114B9F", "#EAF1FB", "Phần 4", "Thực nghiệm & Phản biện",
         "Bằng chứng định lượng nói gì?",
         "Audit dữ liệu, khả năng so sánh & kiểm chứng luận điểm."),
        ("05", "#008080", "#E6F5F4", "Phần 5", "Kết luận & Hướng mở",
         "Quy luật & khoảng trống là gì?",
         "Quy luật 2020-2026, thế giới mở & bài toán còn ngỏ."),
    ]
    card_w = 4.34
    gap = 0.42
    start_x = 1.00
    for idx, (num, accent, tint, part_lbl, title_txt, q_txt, desc_txt) in enumerate(steps):
        cx = start_x + idx * (card_w + gap)
        g_card = reg.graphic(
            fill="solid", fill_color="#FFFFFF", stroke="solid", stroke_width="0.04cm",
            stroke_color="#D5DCE4", valign="top", pad_t="0cm", pad_b="0cm", pad_l="0cm", pad_r="0cm",
        )
        add_rect(s2, cx, 2.75, card_w, 8.15, g_card, reg, radius_cm=0.22)

        # Colored top header strip inside card
        g_head = reg.graphic(
            fill="solid", fill_color=tint, stroke="none", valign="middle",
            pad_t="0.04cm", pad_b="0.04cm", pad_l="0.14cm", pad_r="0.14cm",
        )
        add_rect(s2, cx + 0.14, 2.90, card_w - 0.28, 1.35, g_head, reg, radius_cm=0.16)

        # Step badge number
        g_badge = reg.graphic(fill="solid", fill_color=accent, stroke="none", valign="middle", pad_t="0cm", pad_b="0cm", pad_l="0cm", pad_r="0cm")
        add_rect(
            s2, cx + 0.28, 3.12, 0.90, 0.90, g_badge, reg,
            lines=[(p_c, num, reg.text("13pt", "#FFFFFF", "bold"))],
            radius_cm=0.16,
        )
        add_textbox(
            s2, cx + 1.28, 3.05, card_w - 1.45, 1.08, g_mid_none, reg,
            [
                (p_l_tight, part_lbl.upper(), reg.text("8.5pt", accent, "bold")),
                (p_l_tight, title_txt, reg.text("11pt", "#191919", "bold")),
            ],
        )
        # Question box
        g_q = reg.graphic(fill="solid", fill_color="#F5F7FA", stroke="none", valign="middle", pad_t="0.10cm", pad_b="0.10cm", pad_l="0.16cm", pad_r="0.16cm")
        add_rect(
            s2, cx + 0.20, 4.55, card_w - 0.40, 2.00, g_q, reg,
            lines=[
                (p_l_tight, "CÂU HỎI CỐT LÕI", reg.text("8pt", accent, "bold")),
                (p_l, q_txt, reg.text("10.5pt", "#191919", "bold")),
            ],
            radius_cm=0.14,
        )
        # Focus text
        add_textbox(
            s2, cx + 0.20, 6.80, card_w - 0.40, 3.85, g_none, reg,
            [
                (p_l_tight, "NỘI DUNG TRỌNG TÂM", reg.text("8pt", "#5A6772", "bold")),
                (p_l, desc_txt, reg.text("9.5pt", "#262626", "normal")),
            ],
        )
        # Connector arrow between cards
        if idx < 4:
            add_textbox(
                s2, cx + card_w + 0.02, 6.20, 0.38, 0.80, g_mid_none, reg,
                [(p_c, "->", reg.text("13pt", "#114B9F", "bold"))],
            )

    # Bottom banner
    g_banner = reg.graphic(
        fill="solid", fill_color="#EAF1FB", stroke="solid", stroke_width="0.035cm",
        stroke_color="#7DA7E0", valign="middle", pad_t="0.12cm", pad_b="0.12cm", pad_l="0.30cm", pad_r="0.30cm",
    )
    add_rect(
        s2, 1.00, 11.30, 23.40, 1.95, g_banner, reg,
        lines=[
            (p_l_tight, "NỀN TẢNG KHUNG THAM CHIẾU", reg.text("9.5pt", "#114B9F", "bold")),
            (p_l, [
                ("Survey Wei et al. (EMNLP 2025)", reg.text("10.5pt", "#114B9F", "bold")),
                ("  +  5 công trình hạng A* (WWW 2020, EMNLP 2020, ACL Findings 2021, COLING 2025, AAAI 2026).", reg.text("10.5pt", "#191919", "normal")),
            ]),
        ],
        radius_cm=0.18,
    )
    add_notes(
        s2, 2,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Bài trình bày của nhóm được thiết kế thành 5 phần liên kết chặt chẽ với nhau."),
            ("", "Phần 1 làm rõ bản chất bài toán và lý do phải vượt ra khỏi giới hạn của bộ ba nhị phân. Phần 2 dựa trên bài khảo sát EMNLP 2025 để dựng bản đồ toàn cảnh và định vị chính xác 5 mô hình nhóm lựa chọn."),
            ("", "Trọng tâm lớn nhất nằm ở Phần 3 và Phần 4: nhóm không tóm tắt rời rạc từng bài báo, mà phân tích sự tiến hóa có chủ đích qua 3 trục thiết kế, sau đó kiểm chứng thẳng tính khả so sánh của các kết quả thực nghiệm. Cuối cùng, Phần 5 đúc kết xu hướng và các khoảng trống nghiên cứu còn bỏ ngỏ."),
            ("Câu nối (Transition): ",
             "Chúng ta bắt đầu ngay với Phần 1: bản chất bài toán dự đoán liên kết trên đồ thị tri thức đa nguyên."),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 3: SECTION 01 DIVIDER
    # =========================================================================
    s3 = new_page(pres_el, 3, "Blank")
    g_sec1_pill = reg.graphic(
        fill="solid", fill_color="#E6F5F4", stroke="solid", stroke_width="0.035cm",
        stroke_color="#4DB6AC", valign="middle", pad_t="0.05cm", pad_b="0.05cm", pad_l="0.15cm", pad_r="0.15cm",
    )
    add_rect(
        s3, 1.30, 4.35, 3.20, 0.85, g_sec1_pill, reg,
        lines=[(p_c, "SECTION 01", reg.text("11pt", "#008080", "bold"))],
        radius_cm=0.16,
    )
    p_sec_title = reg.paragraph("left", "112%", "0cm", "0.04cm")
    add_textbox(
        s3, 1.10, 5.75, 22.00, 3.80, g_none, reg,
        [
            (p_sec_title, "Giới thiệu Bài toán &", reg.text("35pt", "#191919", "bold")),
            (p_sec_title, "Chiến lược Lựa chọn", reg.text("35pt", "#008080", "bold")),
        ],
    )
    # Gradient bar matching template (gr10 = Gradient_20_2)
    add_rect(s3, 1.10, 10.30, 3.20, 0.18, "gr10", reg)
    add_textbox(
        s3, 1.10, 10.88, 19.50, 1.80, g_none, reg,
        [(p_l, "Vì sao bộ ba nhị phân không còn đủ cho tri thức thực tế, các thách thức cốt lõi và chiến lược chọn 6 công trình tiêu biểu (2020-2026)", reg.text("13pt", "#262626", "normal"))],
    )
    add_textbox(s3, 22.80, 13.70, 1.65, 0.42, g_mid_none, reg, [(p_r, "3 / 10", reg.text("9pt", "#5A6772", "bold"))])
    add_notes(
        s3, 3,
        [
            ("Chuyển mục (Section 01): ",
             "Bước vào Phần 1: làm rõ bối cảnh thực tế, định nghĩa toán học của bài toán Dự đoán Liên kết trên N-ary KG, lý do biểu diễn bộ ba nhị phân bị thất thoát ngữ cảnh và chiến lược lựa chọn 6 công trình nghiên cứu."),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 4: BỐI CẢNH THỰC TẾ VÀ ĐỊNH NGHĨA HÌNH THỨC BÀI TOÁN (MD Slide 3)
    # =========================================================================
    s4 = new_page(pres_el, 4, "Blank")
    add_header_and_footer(
        s4, 4,
        "PHẦN 1  |  BỐI CẢNH & ĐỊNH NGHĨA HÌNH THỨC",
        "Quy mô Sự kiện Đa nguyên và Bài toán Dự đoán Liên kết",
        "#4DB6AC",
        FOOTER_STD,
        reg,
    )
    # Column headers
    add_textbox(s4, 1.00, 2.38, 11.10, 0.50, g_none, reg, [(p_l_tight, "Thực tế dữ liệu Freebase (Survey Wei et al., EMNLP 2025)", reg.text("11pt", "#114B9F", "bold"))])
    add_textbox(s4, 12.45, 2.38, 11.95, 0.50, g_none, reg, [(p_l_tight, "Định nghĩa hình thức bài toán (Survey §2.1)", reg.text("11pt", "#114B9F", "bold"))])

    # Left Col: 2 KPI Cards
    g_kpi_blue = reg.graphic(fill="solid", fill_color="#EAF1FB", stroke="solid", stroke_width="0.035cm", stroke_color="#7DA7E0", valign="middle", pad_t="0.14cm", pad_b="0.14cm", pad_l="0.22cm", pad_r="0.22cm")
    add_rect(
        s4, 1.00, 2.95, 5.40, 2.65, g_kpi_blue, reg,
        lines=[
            (p_c, "> 1/3", reg.text("24pt", "#114B9F", "bold")),
            (p_c, "Thực thể tham gia sự kiện đa nguyên", reg.text("10pt", "#191919", "bold")),
            (p_c, "(Wen et al., 2016)", reg.text("8.5pt", "#5A6772", "italic")),
        ],
        radius_cm=0.18,
    )
    g_kpi_teal = reg.graphic(fill="solid", fill_color="#E6F5F4", stroke="solid", stroke_width="0.035cm", stroke_color="#4DB6AC", valign="middle", pad_t="0.14cm", pad_b="0.14cm", pad_l="0.22cm", pad_r="0.22cm")
    add_rect(
        s4, 6.70, 2.95, 5.40, 2.65, g_kpi_teal, reg,
        lines=[
            (p_c, "> 61%", reg.text("24pt", "#008080", "bold")),
            (p_c, "Tổng số sự kiện là sự kiện đa nguyên", reg.text("10pt", "#191919", "bold")),
            (p_c, "(Fatemi et al., 2021)", reg.text("8.5pt", "#5A6772", "italic")),
        ],
        radius_cm=0.18,
    )

    # Left Col: Chart card with cropped survey_fig1_trend.png
    g_white_card = reg.graphic(fill="solid", fill_color="#FFFFFF", stroke="solid", stroke_width="0.035cm", stroke_color="#D5DCE4", valign="top", pad_t="0.14cm", pad_b="0.12cm", pad_l="0.22cm", pad_r="0.22cm")
    add_rect(s4, 1.00, 5.82, 11.10, 7.58, g_white_card, reg, radius_cm=0.18)
    add_textbox(
        s4, 1.25, 5.98, 10.60, 0.55, g_none, reg,
        [(p_l_tight, "Xu hướng công bố Link Prediction trên N-ary KG (2016-2024+)", reg.text("10pt", "#114B9F", "bold"))],
    )
    # 636x306 -> aspect 2.078 -> w=10.50, h=5.05
    add_image(s4, 1.30, 6.62, 10.50, 5.05, "Pictures/survey_fig1_trend.png", reg)
    add_textbox(
        s4, 1.25, 12.68, 10.60, 0.55, g_none, reg,
        [(p_c, "Nguồn: Figure 1, Wei et al. (EMNLP 2025 Survey) - gần 50 phương pháp được đề xuất.", reg.text("8.5pt", "#5A6772", "italic"))],
    )

    # Right Col: 3 stacked definition cards
    g_soft_card = reg.graphic(fill="solid", fill_color="#F5F7FA", stroke="solid", stroke_width="0.035cm", stroke_color="#D5DCE4", valign="middle", pad_t="0.16cm", pad_b="0.16cm", pad_l="0.28cm", pad_r="0.28cm")
    add_rect(
        s4, 12.45, 2.95, 11.95, 2.65, g_soft_card, reg,
        lines=[
            (p_l, "1. Biểu diễn Đồ thị & Bậc sự kiện (Arity)", reg.text("11pt", "#114B9F", "bold")),
            (p_l, [
                ("Triple KG (Binary, ", reg.text("10pt", "#191919", "bold")),
                ("n", reg.text("10pt", "#191919", "bold", "italic")),
                (" = 2): ", reg.text("10pt", "#191919", "bold")),
                ("tập các bộ ba (", reg.text("10pt", "#262626", "normal")),
                ("h, r, t", reg.text("10pt", "#262626", "normal", "italic")),
                (") nối 2 thực thể.", reg.text("10pt", "#262626", "normal")),
            ]),
            (p_l, [
                ("N-ary KG (", reg.text("10pt", "#191919", "bold")),
                ("n", reg.text("10pt", "#191919", "bold", "italic")),
                (" >= 2): ", reg.text("10pt", "#191919", "bold")),
                ("tập sự kiện đa nguyên chứa ", reg.text("10pt", "#262626", "normal")),
                ("n", reg.text("10pt", "#262626", "normal", "italic")),
                (" thực thể (arity = ", reg.text("10pt", "#262626", "normal")),
                ("n", reg.text("10pt", "#262626", "normal", "italic")),
                (").", reg.text("10pt", "#262626", "normal")),
            ]),
        ],
        radius_cm=0.18,
    )

    g_lp_card = reg.graphic(fill="solid", fill_color="#FFFFFF", stroke="solid", stroke_width="0.045cm", stroke_color="#114B9F", valign="middle", pad_t="0.18cm", pad_b="0.18cm", pad_l="0.28cm", pad_r="0.28cm")
    add_rect(
        s4, 12.45, 5.82, 11.95, 4.10, g_lp_card, reg,
        lines=[
            (p_l, "2. Bài toán Dự đoán Liên kết (Link Prediction)", reg.text("11pt", "#114B9F", "bold")),
            (p_l, [
                ("Đầu vào: ", reg.text("10pt", "#114B9F", "bold")),
                ("Đồ thị G đã biết + sự kiện truy vấn khuyết 1 phần tử ([MASK]).", reg.text("10pt", "#262626", "normal")),
            ]),
            (p_l, [
                ("Đầu ra: ", reg.text("10pt", "#114B9F", "bold")),
                ("Xếp hạng các ứng viên thực thể / quan hệ sao cho đáp án đúng đạt hạng cao nhất.", reg.text("10pt", "#262626", "normal")),
            ]),
            (p_l, [
                ("Thước đo phổ biến: ", reg.text("10pt", "#114B9F", "bold")),
                ("MRR và Hits@K (K = 1, 3, 5, 10) trên xếp hạng đã lọc.", reg.text("10pt", "#262626", "normal")),
            ]),
        ],
        radius_cm=0.18,
    )

    g_ex_card = reg.graphic(fill="solid", fill_color="#E6F5F4", stroke="solid", stroke_width="0.04cm", stroke_color="#008080", valign="middle", pad_t="0.16cm", pad_b="0.16cm", pad_l="0.28cm", pad_r="0.28cm")
    add_rect(
        s4, 12.45, 10.15, 11.95, 3.25, g_ex_card, reg,
        lines=[
            (p_l, "3. Ví dụ Minh họa (Sự kiện bậc n = 4)", reg.text("11pt", "#008080", "bold")),
            (p_l, [
                ("Truy vấn: ", reg.text("10pt", "#191919", "bold")),
                ("\"Einstein học Vật lý và nhận bằng PhD tại ", reg.text("10pt", "#191919", "italic")),
                ("[MASK]", reg.text("10pt", "#D95F02", "bold")),
                ("?\"", reg.text("10pt", "#191919", "italic")),
            ]),
            (p_l, [
                ("Đáp án mục tiêu: ", reg.text("10pt", "#191919", "bold")),
                ("Uni. Zurich", reg.text("10.5pt", "#114B9F", "bold")),
                ("   (4 thực thể: Einstein, Uni. Zurich, Physics, PhD)", reg.text("9.5pt", "#262626", "normal")),
            ]),
        ],
        radius_cm=0.18,
    )
    add_notes(
        s4, 4,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Đồ thị tri thức truyền thống biểu diễn tri thức bằng các bộ ba nhị phân (h, r, t) gồm hai thực thể và một quan hệ. Tuy nhiên, tri thức thực tế hiếm khi dừng ở hai thực thể."),
            ("", "Có hai con số đáng chú ý được tổng hợp trong Survey EMNLP 2025: trên kho tri thức Freebase, hơn một phần ba số thực thể tham gia vào các sự kiện nhiều hơn hai thực thể, và hơn 61% tổng số sự kiện thực chất là sự kiện đa nguyên (n-ary facts)."),
            ("", "Trong báo cáo này, arity (n) được hiểu thống nhất là tổng số thực thể tham gia trong một sự kiện. Chẳng hạn, câu \"Einstein học Vật lý và nhận bằng Tiến sĩ tại Đại học Zurich\" có 4 thực thể nên là một sự kiện 4-ary."),
            ("", "Bài toán Dự đoán liên kết (Link Prediction) nhận đầu vào là các sự kiện đã tồn tại trong đồ thị cùng một sự kiện đang bị khuyết một phần tử, và yêu cầu mô hình xếp hạng toàn bộ tập ứng viên để khôi phục chính xác thành phần bị thiếu đó."),
            ("Câu nối (Transition): ",
             "Một câu hỏi tự nhiên đặt ra là: nếu sự kiện đa nguyên phổ biến như vậy, tại sao ta không đơn giản chuyển nó về dạng bộ ba nhị phân để dùng lại các mô hình KG cũ?"),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 5: TẠI SAO BỘ BA NHỊ PHÂN KHÔNG ĐỦ? (MD Slide 4)
    # =========================================================================
    s5 = new_page(pres_el, 5, "Blank")
    add_header_and_footer(
        s5, 5,
        "PHẦN 1  |  HẠN CHẾ CỦA BIỂU DIỄN NHỊ PHÂN",
        "Tại sao Bộ ba Nhị phân Không Đủ? (Ví dụ Albert Einstein)",
        "#4DB6AC",
        FOOTER_STD,
        reg,
    )
    # FIG-01: 1180x500 -> aspect 2.36 -> 21.24 x 9.00 cm centered
    add_image(s5, 2.08, 2.34, 21.24, 9.00, "Pictures/FIG-01_einstein_running_example.png", reg)

    # Bottom 3 summary cards: y=11.48, h=2.02
    downgrade_cards = [
        ("1. Basic (Bỏ qualifiers)", "#C62828", "#FDEDEC",
         "Cắt bỏ phần bổ nghĩa -> mất ngữ cảnh phân biệt không thể phục hồi."),
        ("2. Reification (Đỉnh ảo CVT)", "#D95F02", "#FFF6F0",
         "Tạo hàng loạt đỉnh và cạnh nhân tạo -> phình tham số, gây nhiễu biểu diễn."),
        ("3. Star-to-Clique / Relation Path", "#5A6772", "#F5F7FA",
         "Nối mọi cặp thực thể -> phá vỡ ngữ cảnh thống nhất, sinh quan hệ giả."),
    ]
    dw = 7.56
    dgap = 0.36
    for i, (dtitle, dcol, dbg, ddesc) in enumerate(downgrade_cards):
        dx = 1.00 + i * (dw + dgap)
        g_dc = reg.graphic(
            fill="solid", fill_color=dbg, stroke="solid", stroke_width="0.035cm",
            stroke_color=dcol, valign="middle", pad_t="0.12cm", pad_b="0.12cm", pad_l="0.22cm", pad_r="0.22cm",
        )
        add_rect(
            s5, dx, 11.48, dw, 2.02, g_dc, reg,
            lines=[
                (p_l_tight, dtitle, reg.text("10pt", dcol, "bold")),
                (p_l, ddesc, reg.text("9.5pt", "#262626", "normal")),
            ],
            radius_cm=0.16,
        )
    add_notes(
        s5, 5,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Để xuyên suốt toàn bộ bài trình bày mà không phải đổi ví dụ liên tục giữa 6 bài báo gốc, nhóm chuẩn hóa một ví dụ duy nhất về Albert Einstein, lấy trực tiếp từ Survey EMNLP 2025 và bài báo StarE."),
            ("", "Nhìn sang bên trái: khi chỉ biểu diễn bằng bộ ba nhị phân, ta chỉ biết Einstein từng học ở ETH Zurich và Đại học Zurich. Nếu hệ thống cần trả lời ông nhận bằng Tiến sĩ Vật lý ở đâu, thông tin liên kết giữa ngôi trường, bậc học và chuyên ngành đã bị cắt đứt hoàn toàn."),
            ("", "Cộng đồng từng thử ba cách ép sự kiện bậc cao về bộ ba cũ, nhưng đều gặp đánh đổi lớn: Một là Basic (vứt bỏ toàn bộ phần bổ nghĩa) dẫn đến mất thông tin không thể phục hồi. Hai là Reification (tạo thực thể ảo như nút CVT trong Freebase) giữ được cấu trúc nhưng sinh thêm hàng loạt đỉnh và cạnh nhân tạo, làm tăng tham số và gây nhiễu quá trình nhúng. Ba là Star-to-Clique hoặc Relation Path (nối trực tiếp mọi cặp thực thể) không thêm đỉnh ảo nhưng làm mờ ranh giới ngữ nghĩa của từng sự kiện riêng biệt."),
            ("", "Do đó, xu hướng tất yếu là mô hình hóa trực tiếp cấu trúc đa nguyên và siêu quan hệ như minh họa ở vế phải."),
            ("Câu nối (Transition): ",
             "Nhưng mô hình hóa trực tiếp sự kiện đa nguyên lại mở ra những thách thức kỹ thuật mới nào, và nhóm đã chọn 6 công trình nào để giải mã trọn vẹn bài toán này?"),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 6: BA THÁCH THỨC CỐT LÕI & CHIẾN LƯỢC LỰA CHỌN 6 BÀI BÁO (MD Slide 5)
    # =========================================================================
    s6 = new_page(pres_el, 6, "Blank")
    add_header_and_footer(
        s6, 6,
        "PHẦN 1  |  THÁCH THỨC & CHIẾN LƯỢC LỰA CHỌN",
        "Ba Thách thức Cốt lõi và Lộ trình Chọn 6 Công trình",
        "#4DB6AC",
        FOOTER_STD,
        reg,
    )
    challenges = [
        ("THÁCH THỨC 1", "Cấu trúc biến thiên & 2 tầng ngữ cảnh", "#114B9F", "#EAF1FB",
         "Arity biến thiên mạnh (n = 2..67 trên WD50K); cần cân bằng tương tác cục bộ qualifiers và ngữ cảnh toàn đồ thị."),
        ("THÁCH THỨC 2", "Thế giới mở (Inductive)", "#008080", "#E6F5F4",
         "Thực thể mới và vai trò mới (unseen entities & roles) liên tục phát sinh ngoài tập huấn luyện."),
        ("THÁCH THỨC 3", "Phân mảnh lược đồ KG", "#D95F02", "#FFF6F0",
         "Dữ liệu thực trộn lẫn HKG, TKG (thời gian) và Nested KG (sự kiện lồng nhau), đòi hỏi khung thống nhất."),
    ]
    for i, (tag, ctitle, ccol, cbg, cdesc) in enumerate(challenges):
        cx = 1.00 + i * (7.56 + 0.36)
        g_cc = reg.graphic(
            fill="solid", fill_color=cbg, stroke="solid", stroke_width="0.035cm",
            stroke_color=ccol, valign="top", pad_t="0.14cm", pad_b="0.12cm", pad_l="0.22cm", pad_r="0.22cm",
        )
        add_rect(
            s6, cx, 2.38, 7.56, 3.05, g_cc, reg,
            lines=[
                (p_l_tight, tag, reg.text("8.5pt", ccol, "bold")),
                (p_l_tight, ctitle, reg.text("10.5pt", "#191919", "bold")),
                (p_l, cdesc, reg.text("9.5pt", "#262626", "normal")),
            ],
            radius_cm=0.16,
        )

    # Native 6-row table (plus header row = 7 rows)
    p_th = reg.paragraph("left", "110%", "0cm", "0cm")
    p_td = reg.paragraph("left", "112%", "0cm", "0cm")
    p_tc = reg.paragraph("center", "112%", "0cm", "0cm")
    t_th = reg.text("9.5pt", "#FFFFFF", "bold")
    t_td_b = reg.text("9.5pt", "#114B9F", "bold")
    t_td_t = reg.text("9.5pt", "#008080", "bold")
    t_td_o = reg.text("9.5pt", "#D95F02", "bold")
    t_td = reg.text("9.5pt", "#262626", "normal")
    t_td_k = reg.text("9.5pt", "#191919", "bold")

    tbl6_rows = [
        (0.85, [
            ("#114B9F", [(p_th, "Vai trò", t_th)]),
            ("#114B9F", [(p_th, "Công trình", t_th)]),
            ("#114B9F", [(p_tc, "Hội nghị / Năm", t_th)]),
            ("#114B9F", [(p_th, "Đóng góp trục tiến hóa", t_th)]),
        ]),
        (0.92, [
            ("#FFFFFF", [(p_td, "Khung bản đồ", t_td_k)]),
            ("#FFFFFF", [(p_td, "Wei et al. (Survey)", t_td_b)]),
            ("#FFFFFF", [(p_tc, "EMNLP 2025", t_td)]),
            ("#FFFFFF", [(p_td, "Hệ thống hóa gần 50 phương pháp & >10 benchmark", t_td)]),
        ]),
        (0.92, [
            ("#F5F7FA", [(p_td, "Trục 1A", t_td_b)]),
            ("#F5F7FA", [(p_td, "HINGE (Rosso et al.)", t_td_k)]),
            ("#F5F7FA", [(p_tc, "WWW 2020", t_td)]),
            ("#F5F7FA", [(p_td, "CNN 2D trên bộ ba gốc + các bộ năm siêu quan hệ", t_td)]),
        ]),
        (0.92, [
            ("#FFFFFF", [(p_td, "Trục 1B", t_td_b)]),
            ("#FFFFFF", [(p_td, "StarE (Galkin et al.)", t_td_k)]),
            ("#FFFFFF", [(p_tc, "EMNLP 2020", t_td)]),
            ("#FFFFFF", [(p_td, "GNN toàn đồ thị cho HKG + chuẩn hóa WD50K", t_td)]),
        ]),
        (0.92, [
            ("#F5F7FA", [(p_td, "Trục 1C", t_td_b)]),
            ("#F5F7FA", [(p_td, "GRAN (Wang et al.)", t_td_k)]),
            ("#F5F7FA", [(p_tc, "ACL Findings 2021", t_td)]),
            ("#F5F7FA", [(p_td, "Đồ thị sự kiện 4 loại cạnh + Edge-biased Attention", t_td)]),
        ]),
        (0.92, [
            ("#E6F5F4", [(p_td, "Trục 2", t_td_t)]),
            ("#E6F5F4", [(p_td, "MetaNIR (Wei et al.)", t_td_k)]),
            ("#E6F5F4", [(p_tc, "COLING 2025", t_td)]),
            ("#E6F5F4", [(p_td, "Quy nạp thế giới mở (unseen entity & unseen role)", t_td)]),
        ]),
        (0.92, [
            ("#FFF6F0", [(p_td, "Trục 3", t_td_o)]),
            ("#FFF6F0", [(p_td, "UniHR (Liu et al.)", t_td_k)]),
            ("#FFF6F0", [(p_tc, "AAAI 2026", t_td)]),
            ("#FFF6F0", [(p_td, "Biểu diễn phân tầng HiDR thống nhất đa loại KG (Hậu-Survey)", t_td)]),
        ]),
    ]
    add_table(s6, 1.00, 5.68, 23.40, 7.65, [3.10, 5.10, 3.80, 11.40], tbl6_rows, reg)

    add_notes(
        s6, 6,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Khi đi thẳng vào mô hình hóa sự kiện đa nguyên, nghiên cứu đối mặt với ba thách thức cốt lõi: Một là cấu trúc biến thiên rất mạnh (trên bộ dữ liệu WD50K, arity dao động từ 2 đến tận 67) và mô hình phải cân bằng giữa tương tác tinh tế bên trong một sự kiện với thông tin lân cận trên toàn đồ thị. Hai là giả định thế giới đóng bị phá vỡ trong thực tế khi thực thể và quan hệ mới liên tục phát sinh. Ba là sự phân mảnh: đồ thị thực không chỉ có qualifiers (HKG), mà còn có yếu tố thời gian (TKG) và sự kiện lồng nhau (Nested KG)."),
            ("", "Xuất phát từ ba thách thức đó, nhóm xây dựng chiến lược lựa chọn gồm 1 bài khảo sát mới nhất tại EMNLP 2025 làm bản đồ định vị, kết hợp với 5 bài báo kỹ thuật đều đăng ở các hội nghị hạng A* (WWW, EMNLP, ACL Findings, COLING và AAAI 2026). Năm bài này không rời rạc mà đại diện cho ba trục tiến hóa trực tiếp từ năm 2020 đến 2026."),
            ("", "Lưu ý nhỏ về ký hiệu: trong các bài gốc, viết tắt N-ary KG và Nested KG bị dùng trùng nhãn. Xuyên suốt báo cáo, nhóm tách bạch hoàn toàn thành N-ary KG, HKG, TKG và Nested KG để tránh mọi nhầm lẫn."),
            ("Câu nối (Transition): ",
             "Giờ chúng ta bước vào Phần 2 để xem bức tranh tổng quan các hướng nghiên cứu và định vị chính xác vị trí của 5 công trình này."),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 7: SECTION 02 DIVIDER
    # =========================================================================
    s7 = new_page(pres_el, 7, "Blank")
    g_sec2_pill = reg.graphic(
        fill="solid", fill_color="#FFF1EB", stroke="solid", stroke_width="0.035cm",
        stroke_color="#FF8A65", valign="middle", pad_t="0.05cm", pad_b="0.05cm", pad_l="0.15cm", pad_r="0.15cm",
    )
    add_rect(
        s7, 1.30, 4.35, 3.20, 0.85, g_sec2_pill, reg,
        lines=[(p_c, "SECTION 02", reg.text("11pt", "#D95F02", "bold"))],
        radius_cm=0.16,
    )
    add_textbox(
        s7, 1.10, 5.75, 22.50, 3.80, g_none, reg,
        [
            (p_sec_title, "Tổng quan Hướng Nghiên cứu", reg.text("34pt", "#191919", "bold")),
            (p_sec_title, "& Định vị 5 Công trình", reg.text("34pt", "#D95F02", "bold")),
        ],
    )
    # Gradient bar matching template (gr12 = Gradient_20_3)
    add_rect(s7, 1.10, 10.30, 3.20, 0.18, "gr12", reg)
    add_textbox(
        s7, 1.10, 10.88, 19.50, 1.80, g_none, reg,
        [(p_l, "Ba dạng hình thức hóa dữ liệu, cây phân loại Survey EMNLP 2025 và sợi chỉ đỏ tiến hóa 5 mô hình theo 3 trục (2020-2026)", reg.text("13pt", "#262626", "normal"))],
    )
    add_textbox(s7, 22.80, 13.70, 1.65, 0.42, g_mid_none, reg, [(p_r, "7 / 10", reg.text("9pt", "#5A6772", "bold"))])
    add_notes(
        s7, 7,
        [
            ("Chuyển mục (Section 02): ",
             "Phần 2 dựng bản đồ toàn cảnh theo Wei et al. (EMNLP 2025): bắt đầu từ 3 dạng hình thức hóa sự kiện đa nguyên, sang cây phân loại 3 trường phái phương pháp, và khép lại bằng cầu nối lộ trình 3 trục dẫn thẳng vào Phần 3."),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 8: BA DẠNG HÌNH THỨC HÓA SỰ KIỆN ĐA NGUYÊN (MD Slide 6)
    # =========================================================================
    s8 = new_page(pres_el, 8, "Blank")
    add_header_and_footer(
        s8, 8,
        "PHẦN 2  |  HÌNH THỨC HÓA SỰ KIỆN ĐA NGUYÊN",
        "Ba Dạng Hình thức hóa trên Cùng Sự kiện Einstein (Survey §2.2)",
        "#FF8A65",
        FOOTER_STD,
        reg,
    )
    # FIG-02: 1160x375 -> aspect 3.093 -> 23.40 x 7.56 cm
    add_image(s8, 1.00, 2.34, 23.40, 7.56, "Pictures/FIG-02_three_formalizations.png", reg)

    # Bottom 3-row Native ODP Table (plus header = 4 rows): y=10.05..13.50 (h=3.45)
    t_sub = reg.text("9pt", "#262626", "italic", position="sub 65%")
    t_sup = reg.text("9pt", "#262626", "italic", position="super 65%")
    t_math = reg.text("9pt", "#191919", "normal", "italic")
    t_math_b = reg.text("9pt", "#114B9F", "bold", "italic")
    t_sub_b = reg.text("9pt", "#114B9F", "bold", "italic", position="sub 65%")
    t_sup_b = reg.text("9pt", "#114B9F", "bold", "italic", position="super 65%")

    tbl8_rows = [
        (0.75, [
            ("#114B9F", [(p_th, "Dạng hình thức hóa", t_th)]),
            ("#114B9F", [(p_th, "Ký hiệu toán học", t_th)]),
            ("#114B9F", [(p_th, "Điểm mạnh cốt lõi", t_th)]),
            ("#114B9F", [(p_th, "Giới hạn chính", t_th)]),
        ]),
        (0.88, [
            ("#FFFFFF", [(p_td, "1. Hyperedge", t_td_k)]),
            ("#FFFFFF", [(p_td, [
                ("(H, e", t_math), ("1", t_sub), (", ..., e", t_math), ("n", t_sub), (")", t_math),
            ])]),
            ("#FFFFFF", [(p_td, "Nối trực tiếp nhiều thực thể trong cùng sự kiện", t_td)]),
            ("#FFFFFF", [(p_td, "Khóa cứng thứ tự và số lượng thực thể theo H", t_td)]),
        ]),
        (0.88, [
            ("#F5F7FA", [(p_td, "2. Role-Value Pair", t_td_k)]),
            ("#F5F7FA", [(p_td, [
                ("{r", t_math), ("i", t_sub), (" : v", t_math), ("i", t_sub), ("}", t_math), ("i=1..n", t_sub),
            ])]),
            ("#F5F7FA", [(p_td, "Không phụ thuộc thứ tự, số lượng cặp tùy ý", t_td)]),
            ("#F5F7FA", [(p_td, "Cào bằng mọi cặp, mất phân cấp chính - phụ", t_td)]),
        ]),
        (0.92, [
            ("#EAF1FB", [(p_td, "3. Hyper-Relational ★", t_td_b)]),
            ("#EAF1FB", [(p_td, [
                ("((h, r, t), {q", t_math_b), ("i", t_sub_b), (" : v", t_math_b), ("i", t_sub_b), ("}", t_math_b), ("i=1..m", t_sub_b), (")", t_math_b),
            ])]),
            ("#EAF1FB", [(p_td, "Giữ bộ ba chính + tập qualifiers linh hoạt", t_td_k)]),
            ("#EAF1FB", [(p_td, "Cần xác định rõ chủ thể và tân ngữ chính", t_td)]),
        ]),
    ]
    add_table(s8, 1.00, 10.05, 23.40, 3.45, [4.50, 5.10, 6.80, 7.00], tbl8_rows, reg)

    add_notes(
        s8, 8,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Theo bài khảo sát Wei et al. (EMNLP 2025), toàn bộ lĩnh vực dự đoán liên kết trên N-ary KG dựa trên ba dạng hình thức hóa sự kiện. Ta quan sát ngay trên cùng sự kiện Tiến sĩ của Albert Einstein."),
            ("", "Dạng thứ nhất là Hyperedge (khởi xướng từ Wen et al., 2016): gom toàn bộ thực thể vào một siêu cạnh có tên phức hợp như educated_with_degree_major. Điểm yếu chí mạng là thứ tự và số lượng thực thể bị khóa cứng theo loại siêu cạnh; hễ thêm một thuộc tính mới như năm tốt nghiệp thì phải định nghĩa một loại siêu cạnh hoàn toàn mới."),
            ("", "Dạng thứ hai là Role-Value Pair (Guan et al., 2019): phá bỏ thứ tự cố định bằng tập các cặp vai trò - giá trị. Tuy nhiên, nó đánh đồng mọi thực thể là bình đẳng, làm mất cấu trúc xương sống chủ thể - tân ngữ vốn có của đồ thị tri thức."),
            ("", "Dạng thứ ba là Hyper-Relational (Rosso et al., 2020; Guan et al., 2020): tách rạch ròi bộ ba chính (Einstein, educated_at, Uni. Zurich) và tập các cặp bổ nghĩa (qualifiers) {degree: PhD, major: Physics}. Dạng này vừa phản ánh đúng phân cấp tầm quan trọng, vừa tương thích hoàn hảo với các kho tri thức hiện đại như Wikidata nên đã trở thành chuẩn mực chủ đạo."),
            ("Câu nối (Transition): ",
             "Từ ba dạng hình thức hóa dữ liệu này, cộng đồng đã phát triển những trường phái mô hình học biểu diễn nào, và 5 bài báo nhóm chọn nằm chính xác ở đâu trên bản đồ đó?"),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 9: TAXONOMY & ĐỊNH VỊ 5 CÔNG TRÌNH (MD Slide 7 - NO exclusion reasons on slide!)
    # =========================================================================
    s9 = new_page(pres_el, 9, "Blank")
    add_header_and_footer(
        s9, 9,
        "PHẦN 2  |  BẢN ĐỒ PHƯƠNG PHÁP (SURVEY FIG. 3)",
        "Phân loại Phương pháp và Định vị 5 Công trình Trọng tâm",
        "#FF8A65",
        FOOTER_STD,
        reg,
    )
    # FIG-02b: 1160x542 -> aspect 2.140 -> 22.90 x 10.70 cm centered cleanly
    add_image(s9, 1.25, 2.34, 22.90, 10.70, "Pictures/FIG-02b_taxonomy_tree.png", reg)
    add_textbox(
        s9, 1.25, 13.10, 22.90, 0.48, g_mid_none, reg,
        [(p_c, "Nguồn: Chuyển thể trực quan từ Figure 3, Wei et al. (EMNLP 2025 Survey) kết hợp mở rộng hậu-survey UniHR (AAAI 2026).", reg.text("9pt", "#5A6772", "italic"))],
    )
    add_notes(
        s9, 9,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Hình trên tái hiện cây phân loại gần 50 công trình trong Survey của Wei et al. (EMNLP 2025), chia bài toán thành ba trường phái lớn: Spatial Mapping, Tensor Decomposition và Neural Network."),
            ("", "Nhóm tập trung toàn bộ phân tích sâu vào nhánh Neural Network với 4 đại diện nằm trực tiếp trong cây phân loại này: HINGE ở nhánh CNN, StarE ở nhánh GNN kịch bản tổng quát, GRAN ở nhánh Transformer, và MetaNIR ở nhánh GNN kịch bản đặc biệt (quy nạp). Ngoài ra, nhóm bổ sung công trình hậu-survey UniHR (AAAI 2026) nằm ngoài phạm vi biên soạn của bài EMNLP 2025 để cập nhật biên giới thống nhất đa loại KG."),
            ("Lý do súc tích không đi sâu vào Spatial Mapping và Tensor Decomposition (dựa trên Table 1, §3.5-3.6 và Table 4 của Survey): ",
             "Một là nhóm Spatial Mapping (như m-TransH, RAE) dù có độ phức tạp thời gian thấp và ít tham số nhưng năng lực biểu diễn tương tác bậc cao rất hạn chế, luôn cho độ chính xác thấp nhất trên các benchmark (m-TransH chỉ đạt MRR 0.102, RAE đạt 0.310 trên JF17K); chính bài khảo sát cũng khuyến nghị không dùng trừ khi yêu cầu tốc độ cực đoan. Hai là nhóm Tensor Decomposition (như HypE, GETD, S2S) có nền tảng toán học chặt chẽ và khả năng diễn giải cấu trúc tốt, nhưng độ phức tạp tính toán tăng rất nhanh khi arity lớn, nhiều phương pháp như GETD chỉ chạy được trên tập arity cố định, và điểm tốt nhất (S2S đạt MRR 0.528 trên JF17K) vẫn tụt lại khá xa so với các mô hình Neural Network (GRAN 0.656, HAHE 0.668)."),
            ("", "Chính vì vậy, việc đào sâu vào nhánh Neural Network phản ánh đúng xu hướng chủ đạo và mang lại chiều sâu kỹ thuật cao nhất."),
            ("Câu nối (Transition): ",
             "Tuy cùng thuộc nhánh Neural Network, nhưng 5 bài báo nhóm chọn không đứng rời rạc ở 5 ô trên cây phân loại. Slide tiếp theo sẽ kết nối chúng thành một lộ trình tiến hóa nhân quả theo 3 trục."),
        ],
        reg,
    )

    # =========================================================================
    # SLIDE 10: CẦU NỐI SANG PHẦN 3 - LỘ TRÌNH 3 TRỤC (MD Slide 8)
    # =========================================================================
    s10 = new_page(pres_el, 10, "Blank")
    add_header_and_footer(
        s10, 10,
        "PHẦN 2 -> PHẦN 3  |  CẦU NỐI LẬP LUẬN",
        "Lộ trình Tiến hóa 5 Phương pháp theo 3 Trục Thiết kế",
        "#FF8A65",
        FOOTER_STD,
        reg,
    )
    # FIG-03: 1180x475 -> aspect 2.484 -> 23.40 x 9.42 cm
    add_image(s10, 1.00, 2.34, 23.40, 9.42, "Pictures/FIG-03_three_axis_roadmap.png", reg)

    # Bottom minimap preview bar: y=11.92, h=1.55
    g_mini_bar = reg.graphic(
        fill="solid", fill_color="#F5F7FA", stroke="solid", stroke_width="0.035cm",
        stroke_color="#D5DCE4", valign="middle", pad_t="0.10cm", pad_b="0.10cm", pad_l="0.22cm", pad_r="0.22cm",
    )
    add_rect(s10, 1.00, 11.92, 23.40, 1.56, g_mini_bar, reg, radius_cm=0.18)
    add_textbox(
        s10, 1.25, 12.06, 15.60, 1.28, g_mid_none, reg,
        [
            (p_l_tight, "BẢN ĐỒ ĐỊNH VỊ GÓC SLIDE TRONG PHẦN 3 (FIG-03-MINI)", reg.text("9pt", "#114B9F", "bold")),
            (p_l, "Biểu tượng thu gọn bên phải sẽ xuất hiện tại góc trên phải mỗi slide Phần 3, tô đậm đúng mô hình đang phân tích để giữ mạch theo dõi liên tục.", reg.text("9.5pt", "#262626", "normal")),
        ],
    )
    # FIG-03_mini: 520x104 -> aspect 5.0 -> 6.30 x 1.26 cm
    add_image(s10, 17.85, 12.07, 6.30, 1.26, "Pictures/FIG-03_mini.png", reg)

    add_notes(
        s10, 10,
        [
            ("Diễn giải miệng (Speaker Notes): ",
             "Trước khi đi vào chi tiết từng mô hình ở Phần 3, slide này tóm gọn sợi chỉ đỏ kết nối cả 5 bài báo theo ba trục tiến hóa."),
            ("", "Ở Trục 1, cả ba bài đầu tiên đều giải bài toán HKG trong thế giới đóng nhưng liên tục giải quyết điểm yếu của nhau: HINGE đặt nền móng giữ bộ ba chính nhưng tách rời qualifiers và thiếu ngữ cảnh đồ thị; StarE đưa GNN toàn đồ thị vào nhưng lại quá nặng và dùng decoder tuyến tính; GRAN đảo ngược bằng cách bỏ hẳn GNN nặng để tối ưu chú ý cục bộ 4 loại cạnh ngay trong từng sự kiện."),
            ("", "Từ nền tảng của GRAN, lĩnh vực tách ra hai biên giới SOTA lớn trong hai năm gần đây: Trên Trục 2, MetaNIR (2025) giữ nguyên GRAN làm bộ chấm điểm cốt lõi và xây dựng tầng học quy nạp phía trước để phá vỡ rào cản thế giới đóng cho cả thực thể lẫn vai trò chưa thấy. Trên Trục 3, UniHR (2026) giải quyết đồng thời hai khoảng trống còn lại: khôi phục ngữ cảnh liên sự kiện mà GRAN bỏ qua, và thống nhất các loại đồ thị vốn bị phân mảnh (HKG, TKG, Nested KG) bằng biểu diễn phân tầng không mất mát HiDR."),
            ("Câu nối (Transition): ",
             "Hãy bắt đầu đi dọc theo Trục 1 với viên gạch nền tảng đầu tiên: mô hình HINGE (WWW 2020)."),
        ],
        reg,
    )


def main():
    assert TEMPLATE_ODP.exists(), f"Missing template: {TEMPLATE_ODP}"

    new_pictures = {
        "Pictures/survey_fig1_trend.png": FIG_DIR / "survey_fig1_trend.png",
        "Pictures/FIG-00_hero_einstein.png": FIG_DIR / "FIG-00_hero_einstein.png",
        "Pictures/FIG-01_einstein_running_example.png": FIG_DIR / "FIG-01_einstein_running_example.png",
        "Pictures/FIG-02_three_formalizations.png": FIG_DIR / "FIG-02_three_formalizations.png",
        "Pictures/FIG-02b_taxonomy_tree.png": FIG_DIR / "FIG-02b_taxonomy_tree.png",
        "Pictures/FIG-03_three_axis_roadmap.png": FIG_DIR / "FIG-03_three_axis_roadmap.png",
        "Pictures/FIG-03_mini.png": FIG_DIR / "FIG-03_mini.png",
    }
    for href, path in new_pictures.items():
        assert path.exists(), f"Missing figure PNG: {path}"

    with zipfile.ZipFile(TEMPLATE_ODP, "r") as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]

    content_bytes = dict((info.filename, data) for info, data in entries)["content.xml"]
    manifest_bytes = dict((info.filename, data) for info, data in entries)["META-INF/manifest.xml"]

    # 1. Update content.xml
    parser = ET.XMLParser(remove_blank_text=False)
    croot = ET.fromstring(content_bytes, parser)

    font_decls = croot.find(q("office", "font-face-decls"))
    if font_decls is not None:
        existing_fonts = {el.attrib.get(q("style", "name")) for el in font_decls}
        if "Noto Sans" not in existing_fonts:
            ET.SubElement(
                font_decls,
                q("style", "font-face"),
                {
                    q("style", "name"): "Noto Sans",
                    q("svg", "font-family"): "'Noto Sans'",
                    q("style", "font-family-generic"): "swiss",
                    q("style", "font-pitch"): "variable",
                },
            )

    auto_styles = croot.find(q("office", "automatic-styles"))
    pres_el = croot.find(f".//{q('office', 'presentation')}")
    assert auto_styles is not None and pres_el is not None

    # Remove old template draw:page elements (keep presentation settings/header/footer decls if any)
    for old_page in list(pres_el.findall(q("draw", "page"))):
        pres_el.remove(old_page)

    reg = StyleRegistry(auto_styles)
    build_slides(pres_el, reg)

    new_content_bytes = ET.tostring(croot, encoding="UTF-8", xml_declaration=True)
    assert "\u2014" not in new_content_bytes.decode("utf-8"), "Em-dash found in content.xml!"

    # 2. Update META-INF/manifest.xml
    mroot = ET.fromstring(manifest_bytes, parser)
    existing_manifest = {el.attrib.get(q("manifest", "full-path")) for el in mroot}
    for href in new_pictures:
        if href not in existing_manifest:
            ET.SubElement(
                mroot,
                q("manifest", "file-entry"),
                {
                    q("manifest", "full-path"): href,
                    q("manifest", "media-type"): "image/png",
                },
            )
    new_manifest_bytes = ET.tostring(mroot, encoding="UTF-8", xml_declaration=True)

    # 3. Write new ODP preserving 'mimetype' as first ZIP_STORED entry
    OUT_ODP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ODP, "w") as zout:
        # First entry: mimetype uncompressed
        mimetype_data = dict((info.filename, data) for info, data in entries)["mimetype"]
        zout.writestr("mimetype", mimetype_data, compress_type=zipfile.ZIP_STORED)

        for info, data in entries:
            fn = info.filename
            if fn == "mimetype":
                continue
            elif fn == "content.xml":
                zout.writestr(fn, new_content_bytes, compress_type=zipfile.ZIP_DEFLATED)
            elif fn == "META-INF/manifest.xml":
                zout.writestr(fn, new_manifest_bytes, compress_type=zipfile.ZIP_DEFLATED)
            elif fn.endswith("/"):
                zout.writestr(info, data)
            else:
                zout.writestr(fn, data, compress_type=zipfile.ZIP_DEFLATED)

        for href, path in new_pictures.items():
            zout.write(path, arcname=href, compress_type=zipfile.ZIP_DEFLATED)

    print(f"Built native ODP: {OUT_ODP} ({OUT_ODP.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
