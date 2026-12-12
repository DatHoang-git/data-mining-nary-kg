#!/usr/bin/env python3
"""Generate all custom vector figures (SVG -> PNG + PDF) and cropped charts
for Data Mining Part 1 & Part 2 slides.
"""

from pathlib import Path
import subprocess
from xml.sax.saxutils import escape
from PIL import Image

ROOT = Path("/mnt/lamviec/PROJECTS/Data Mining")
RAW_SURVEY_P2 = ROOT / "figures/raw/00_Survey_Wei2025_EMNLP_p2.png"
OUT_DIR = ROOT / "figures/custom"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "Noto Sans, DejaVu Sans, sans-serif"

# Unified VNU-UET + IEEE Academic Palette
NAVY = "#114B9F"
NAVY_DARK = "#0B326B"
NAVY_LIGHT = "#EAF1FB"
NAVY_BORDER = "#7DA7E0"

TEAL = "#008080"
TEAL_BRIGHT = "#4DB6AC"
TEAL_LIGHT = "#E6F5F4"
TEAL_BORDER = "#4DB6AC"

ORANGE = "#D95F02"
ORANGE_CORAL = "#FF8A65"
ORANGE_LIGHT = "#FFF6F0"
ORANGE_BORDER = "#F08A5D"

CRIMSON = "#C62828"
CRIMSON_LIGHT = "#FDEDEC"
CRIMSON_BORDER = "#E57373"

INK = "#191919"
BODY = "#262626"
MUTED = "#5A6772"
BORDER = "#D5DCE4"
CARD_BG = "#F5F7FA"
WHITE = "#FFFFFF"


def esc(text: str) -> str:
    return escape(text)


def sub(base: str, s: str, sub_size: int = 10) -> str:
    return (
        f'{esc(base)}<tspan dy="3.5" font-size="{sub_size}">{esc(s)}</tspan>'
        f'<tspan dy="-3.5" font-size="{sub_size}">&#8203;</tspan>'
    )


def rounded_path(points, r=8):
    if len(points) < 2:
        return ""
    d = [f"M {points[0][0]},{points[0][1]}"]
    for i in range(1, len(points) - 1):
        p0, p1, p2 = points[i - 1], points[i], points[i + 1]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        len1 = (dx1 ** 2 + dy1 ** 2) ** 0.5
        len2 = (dx2 ** 2 + dy2 ** 2) ** 0.5
        cr = min(r, len1 / 2, len2 / 2)
        ux1 = 0 if len1 == 0 else dx1 / len1
        uy1 = 0 if len1 == 0 else dy1 / len1
        ux2 = 0 if len2 == 0 else dx2 / len2
        uy2 = 0 if len2 == 0 else dy2 / len2
        q_start = (p1[0] - ux1 * cr, p1[1] - uy1 * cr)
        q_end = (p1[0] + ux2 * cr, p1[1] + uy2 * cr)
        d.append(f"L {q_start[0]:.1f},{q_start[1]:.1f}")
        d.append(f"Q {p1[0]:.1f},{p1[1]:.1f} {q_end[0]:.1f},{q_end[1]:.1f}")
    d.append(f"L {points[-1][0]},{points[-1][1]}")
    return " ".join(d)


def defs_block(markers: dict) -> str:
    marker_defs = []
    for mid, color in markers.items():
        marker_defs.append(
            f'''<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5"
                    markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
              <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{color}"/>
            </marker>'''
        )
    return f'''<defs>
      <filter id="softShadow" x="-10%" y="-10%" width="125%" height="125%">
        <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0B326B" flood-opacity="0.09"/>
      </filter>
      {"".join(marker_defs)}
    </defs>'''


def shadow_rect(x, y, w, h, rx=10, fill=WHITE):
    return f'<g filter="url(#softShadow)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"/></g>'


def compile_svg(name: str, svg_text: str, png_width: int = 2400):
    assert "\u2014" not in svg_text, f"Em-dash found in {name}!"
    svg_path = OUT_DIR / f"{name}.svg"
    png_path = OUT_DIR / f"{name}.png"
    pdf_path = OUT_DIR / f"{name}.pdf"
    svg_path.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-w", str(png_width), "-o", str(png_path), str(svg_path)],
        check=True,
    )
    subprocess.run(
        ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )
    print(f"Generated {name}: SVG, PNG ({png_width}px), PDF")


def crop_survey_fig1():
    im = Image.open(RAW_SURVEY_P2).convert("RGB")
    # Measured chart bounds: x=[197..802], y=[201..480]; add clean padding
    crop = im.crop((182, 186, 818, 492))
    out = OUT_DIR / "survey_fig1_trend.png"
    crop.save(out, format="PNG")
    print(f"Cropped survey_fig1_trend.png: {crop.size}")


def build_fig00_hero():
    # 560 x 520 transparent background for Slide 1 deep-blue #114B9F hero panel
    markers = {
        "arrW": WHITE,
        "arrT": TEAL_BRIGHT,
        "arrO": ORANGE_CORAL,
    }
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 520" width="560" height="520" font-family="{FONT}">
  {defs_block(markers)}

  <!-- Subtle translucent orbital network background -->
  <g fill="none" stroke="{WHITE}">
    <circle cx="280" cy="255" r="228" stroke-opacity="0.12" stroke-width="1.5"/>
    <circle cx="280" cy="255" r="168" stroke-opacity="0.14" stroke-width="1.2" stroke-dasharray="6,6"/>
    <circle cx="280" cy="255" r="106" stroke-opacity="0.10" stroke-width="1.0"/>
    <line x1="75" y1="145" x2="280" y2="62" stroke-opacity="0.13" stroke-width="1.2"/>
    <line x1="485" y1="145" x2="280" y2="62" stroke-opacity="0.13" stroke-width="1.2"/>
    <line x1="95" y1="385" x2="465" y2="395" stroke-opacity="0.10" stroke-width="1.2"/>
    <circle cx="280" cy="62" r="5" fill="{WHITE}" fill-opacity="0.18" stroke="none"/>
    <circle cx="75" cy="145" r="4.5" fill="{TEAL_BRIGHT}" fill-opacity="0.28" stroke="none"/>
    <circle cx="485" cy="145" r="4.5" fill="{ORANGE_CORAL}" fill-opacity="0.28" stroke="none"/>
  </g>

  <!-- Primary triple edge: Einstein -> Uni. Zurich -->
  <line x1="176" y1="168" x2="368" y2="168" stroke="{WHITE}" stroke-width="3.2" marker-end="url(#arrW)"/>
  <rect x="220" y="138" width="114" height="24" rx="12" fill="{NAVY_DARK}" fill-opacity="0.90" stroke="{WHITE}" stroke-opacity="0.7" stroke-width="1.2"/>
  <text x="277" y="154" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">educated_at</text>

  <!-- Node: Albert Einstein -->
  <rect x="28" y="136" width="148" height="64" rx="14" fill="#0B326B" fill-opacity="0.92" stroke="{WHITE}" stroke-width="2.2"/>
  <text x="102" y="164" text-anchor="middle" font-size="15" font-weight="700" fill="{WHITE}">Albert Einstein</text>
  <text x="102" y="185" text-anchor="middle" font-size="11" fill="#CBE0FF">Chủ thể chính (h)</text>

  <!-- Node: Uni. Zurich -->
  <rect x="378" y="136" width="152" height="64" rx="14" fill="#0B326B" fill-opacity="0.92" stroke="{WHITE}" stroke-width="2.2"/>
  <text x="454" y="164" text-anchor="middle" font-size="15" font-weight="700" fill="{WHITE}">Uni. Zurich</text>
  <text x="454" y="185" text-anchor="middle" font-size="11" fill="#CBE0FF">Tân ngữ chính (t)</text>

  <!-- Dashed teal connectors hanging from primary edge midpoint (277, 168) -->
  <circle cx="277" cy="168" r="5" fill="{TEAL_BRIGHT}" stroke="{WHITE}" stroke-width="1.5"/>
  <path d="{rounded_path([(277, 173), (277, 212), (170, 212), (170, 232)], 8)}" fill="none" stroke="{TEAL_BRIGHT}" stroke-width="2.2" stroke-dasharray="5,4" marker-end="url(#arrT)"/>
  <path d="{rounded_path([(277, 173), (277, 212), (384, 212), (384, 232)], 8)}" fill="none" stroke="{TEAL_BRIGHT}" stroke-width="2.2" stroke-dasharray="5,4" marker-end="url(#arrT)"/>

  <!-- Qualifier Pill 1 -->
  <rect x="74" y="240" width="192" height="50" rx="12" fill="#083B4C" fill-opacity="0.88" stroke="{TEAL_BRIGHT}" stroke-width="1.8"/>
  <text x="170" y="262" text-anchor="middle" font-size="12" font-weight="700" fill="{TEAL_BRIGHT}">QUALIFIER 1</text>
  <text x="170" y="280" text-anchor="middle" font-size="13.5" font-weight="600" fill="{WHITE}">degree: PhD</text>

  <!-- Qualifier Pill 2 -->
  <rect x="288" y="240" width="192" height="50" rx="12" fill="#083B4C" fill-opacity="0.88" stroke="{TEAL_BRIGHT}" stroke-width="1.8"/>
  <text x="384" y="262" text-anchor="middle" font-size="12" font-weight="700" fill="{TEAL_BRIGHT}">QUALIFIER 2</text>
  <text x="384" y="280" text-anchor="middle" font-size="13.5" font-weight="600" fill="{WHITE}">major: Physics</text>

  <!-- Secondary faint dashed branch down-right: Einstein -> Nobel Prize (1921) routed cleanly left of Qualifier 1 -->
  <path d="{rounded_path([(56, 200), (56, 378), (222, 378)], 14)}" fill="none" stroke="{ORANGE_CORAL}" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrO)"/>
  <rect x="82" y="346" width="96" height="23" rx="11" fill="{NAVY_DARK}" fill-opacity="0.92" stroke="{ORANGE_CORAL}" stroke-width="1.2"/>
  <text x="130" y="362" text-anchor="middle" font-size="11.5" font-weight="700" fill="{ORANGE_CORAL}">won (F₂)</text>

  <rect x="232" y="338" width="296" height="82" rx="13" fill="#2A1D28" fill-opacity="0.72" stroke="{ORANGE_CORAL}" stroke-width="1.8" stroke-dasharray="5,3"/>
  <text x="380" y="364" text-anchor="middle" font-size="14" font-weight="700" fill="{WHITE}">Nobel Prize in Physics</text>
  <rect x="252" y="378" width="256" height="28" rx="9" fill="#0B326B" fill-opacity="0.82" stroke="{ORANGE_CORAL}" stroke-opacity="0.75" stroke-width="1.0"/>
  <text x="380" y="396" text-anchor="middle" font-size="12" font-weight="600" fill="#FFD4C4">{{time: 1921, place: Switzerland}}</text>

  <!-- Bottom caption badge -->
  <rect x="128" y="452" width="304" height="32" rx="16" fill="{WHITE}" fill-opacity="0.13" stroke="{WHITE}" stroke-opacity="0.35" stroke-width="1"/>
  <text x="280" y="473" text-anchor="middle" font-size="12" font-weight="600" fill="{WHITE}">Sự kiện Siêu quan hệ (Hyper-Relational KG)</text>
</svg>'''
    compile_svg("FIG-00_hero_einstein", svg, png_width=1250)


def build_fig01_einstein():
    # 1180 x 500 white bg
    markers = {
        "arrSlate": MUTED,
        "arrNavy": NAVY,
        "arrTeal": TEAL,
        "arrOrange": ORANGE,
        "arrBig": NAVY,
    }
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 500" width="1180" height="500" font-family="{FONT}">
  {defs_block(markers)}
  <rect x="0" y="0" width="1180" height="500" fill="{WHITE}"/>

  <!-- LEFT PANEL: Triple KG -->
  {shadow_rect(12, 12, 456, 476, rx=14, fill=WHITE)}
  <rect x="12" y="12" width="456" height="476" rx="14" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.8"/>
  <path d="M 12,26 Q 12,12 26,12 L 454,12 Q 468,12 468,26 L 468,54 L 12,54 Z" fill="#EDF1F5"/>
  <line x1="12" y1="54" x2="468" y2="54" stroke="{BORDER}" stroke-width="1.4"/>
  <text x="240" y="39" text-anchor="middle" font-size="16" font-weight="700" fill="{INK}">Triple KG (Nhị phân, <tspan font-style="italic">n</tspan> = 2)</text>

  <!-- Central Node: Albert Einstein -->
  <rect x="150" y="74" width="180" height="42" rx="10" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.8"/>
  <text x="240" y="100" text-anchor="middle" font-size="14.5" font-weight="700" fill="{INK}">Albert Einstein</text>

  <!-- Branches down to ETH Zurich and Uni. Zurich -->
  <path d="{rounded_path([(198, 116), (132, 186)], 6)}" fill="none" stroke="{MUTED}" stroke-width="2.0" marker-end="url(#arrSlate)"/>
  <path d="{rounded_path([(282, 116), (348, 186)], 6)}" fill="none" stroke="{MUTED}" stroke-width="2.0" marker-end="url(#arrSlate)"/>

  <rect x="86" y="138" width="90" height="22" rx="6" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="131" y="153" text-anchor="middle" font-size="11.5" font-weight="600" fill="{MUTED}">educated_at</text>
  <rect x="304" y="138" width="90" height="22" rx="6" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="349" y="153" text-anchor="middle" font-size="11.5" font-weight="600" fill="{MUTED}">educated_at</text>

  <rect x="44" y="194" width="166" height="42" rx="10" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.6"/>
  <text x="127" y="220" text-anchor="middle" font-size="14" font-weight="700" fill="{INK}">ETH Zurich</text>

  <rect x="270" y="194" width="166" height="42" rx="10" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.6"/>
  <text x="353" y="220" text-anchor="middle" font-size="14" font-weight="700" fill="{INK}">Uni. Zurich</text>

  <!-- Disconnected Crimson Warning Zone -->
  <rect x="32" y="268" width="416" height="198" rx="12" fill="{CRIMSON_LIGHT}" stroke="{CRIMSON_BORDER}" stroke-width="1.8" stroke-dasharray="7,5"/>
  <!-- Warning triangle icon -->
  <g transform="translate(52, 282) scale(0.95)" fill="none" stroke="{CRIMSON}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
    <line x1="12" y1="9" x2="12" y2="13"/>
    <line x1="12" y1="17" x2="12.01" y2="17"/>
  </g>
  <text x="84" y="299" font-size="14" font-weight="700" fill="{CRIMSON}">Ngữ cảnh bị tách rời khỏi đồ thị</text>

  <!-- Two detached qualifier chips with big red ? in between -->
  <rect x="48" y="324" width="150" height="58" rx="9" fill="{WHITE}" stroke="{CRIMSON}" stroke-width="1.5" stroke-dasharray="4,3"/>
  <text x="123" y="348" text-anchor="middle" font-size="13" font-weight="700" fill="{CRIMSON}">{{PhD, Physics}}</text>
  <text x="123" y="369" text-anchor="middle" font-size="11.5" fill="{MUTED}">Thuộc trường nào?</text>

  <circle cx="240" cy="353" r="19" fill="{CRIMSON}"/>
  <text x="240" y="361" text-anchor="middle" font-size="22" font-weight="800" fill="{WHITE}">?</text>

  <rect x="282" y="324" width="150" height="58" rx="9" fill="{WHITE}" stroke="{CRIMSON}" stroke-width="1.5" stroke-dasharray="4,3"/>
  <text x="357" y="348" text-anchor="middle" font-size="13" font-weight="700" fill="{CRIMSON}">{{Bachelor, Math}}</text>
  <text x="357" y="369" text-anchor="middle" font-size="11.5" fill="{MUTED}">Thuộc trường nào?</text>

  <!-- Summary pill inside warning zone -->
  <rect x="66" y="404" width="348" height="42" rx="10" fill="{WHITE}" stroke="{CRIMSON_BORDER}" stroke-width="1.3"/>
  <text x="240" y="430" text-anchor="middle" font-size="13.5" font-weight="700" fill="{CRIMSON}">Mất liên kết bằng cấp - trường học</text>

  <!-- CENTER TRANSITION CHEVRON -->
  <polygon points="480,226 504,226 504,210 526,250 504,290 504,274 480,274" fill="{NAVY}"/>

  <!-- RIGHT PANEL: Hyper-Relational KG -->
  {shadow_rect(534, 12, 634, 476, rx=14, fill=WHITE)}
  <rect x="534" y="12" width="634" height="476" rx="14" fill="{WHITE}" stroke="{NAVY}" stroke-width="2.2"/>
  <path d="M 534,26 Q 534,12 548,12 L 1154,12 Q 1168,12 1168,26 L 1168,54 L 534,54 Z" fill="{NAVY}"/>
  <text x="851" y="39" text-anchor="middle" font-size="16" font-weight="700" fill="{WHITE}">Hyper-Relational KG (Siêu quan hệ, <tspan font-style="italic">n</tspan> = 4)</text>

  <!-- Main Subject Node on Left of Right Panel -->
  <rect x="554" y="160" width="134" height="56" rx="11" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="2.0"/>
  <text x="621" y="185" text-anchor="middle" font-size="14" font-weight="700" fill="{NAVY_DARK}">Albert</text>
  <text x="621" y="204" text-anchor="middle" font-size="14" font-weight="700" fill="{NAVY_DARK}">Einstein</text>

  <!-- Branch 1: F1 (Uni. Zurich + PhD Physics) -->
  <path d="{rounded_path([(688, 174), (722, 174), (722, 102), (986, 102)], 8)}" fill="none" stroke="{NAVY}" stroke-width="2.6" marker-end="url(#arrNavy)"/>
  <rect x="760" y="74" width="110" height="23" rx="6" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.3"/>
  <text x="815" y="90" text-anchor="middle" font-size="12" font-weight="700" fill="{NAVY}">educated_at</text>
  <rect x="900" y="74" width="38" height="23" rx="6" fill="{NAVY}"/>
  <text x="919" y="90" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">{sub("F", "1", 9)}</text>

  <rect x="996" y="78" width="150" height="46" rx="10" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="2.0"/>
  <text x="1071" y="106" text-anchor="middle" font-size="14.5" font-weight="700" fill="{NAVY_DARK}">Uni. Zurich</text>

  <!-- Teal qualifier card attached to F1 edge midpoint -->
  <circle cx="815" cy="102" r="4.5" fill="{TEAL}"/>
  <line x1="815" y1="106" x2="815" y2="127" stroke="{TEAL}" stroke-width="1.8" stroke-dasharray="3,2"/>
  <rect x="738" y="128" width="234" height="36" rx="9" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.6"/>
  <text x="855" y="151" text-anchor="middle" font-size="12.5" font-weight="700" fill="{TEAL}">degree: PhD  |  major: Physics</text>

  <!-- Branch 2: F1' (ETH Zurich + Bachelor Math) -->
  <path d="{rounded_path([(688, 198), (722, 198), (722, 232), (986, 232)], 8)}" fill="none" stroke="{NAVY}" stroke-width="2.6" marker-end="url(#arrNavy)"/>
  <rect x="760" y="204" width="110" height="23" rx="6" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.3"/>
  <text x="815" y="220" text-anchor="middle" font-size="12" font-weight="700" fill="{NAVY}">educated_at</text>
  <rect x="900" y="204" width="38" height="23" rx="6" fill="{NAVY}"/>
  <text x="919" y="220" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">{sub("F", "1'", 9)}</text>

  <rect x="996" y="209" width="150" height="46" rx="10" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="2.0"/>
  <text x="1071" y="237" text-anchor="middle" font-size="14.5" font-weight="700" fill="{NAVY_DARK}">ETH Zurich</text>

  <!-- Teal qualifier card attached to F1' edge midpoint -->
  <circle cx="815" cy="232" r="4.5" fill="{TEAL}"/>
  <line x1="815" y1="236" x2="815" y2="257" stroke="{TEAL}" stroke-width="1.8" stroke-dasharray="3,2"/>
  <rect x="726" y="258" width="286" height="36" rx="9" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.6"/>
  <text x="869" y="281" text-anchor="middle" font-size="12.5" font-weight="700" fill="{TEAL}">degree: Bachelor  |  major: Mathematics</text>

  <!-- Bottom Orange Dashed Extension Strip (F2) -->
  <rect x="554" y="330" width="594" height="140" rx="12" fill="{ORANGE_LIGHT}" stroke="{ORANGE}" stroke-width="1.8" stroke-dasharray="7,4"/>
  <rect x="570" y="342" width="218" height="22" rx="6" fill="{ORANGE}"/>
  <text x="679" y="357" text-anchor="middle" font-size="11.5" font-weight="700" fill="{WHITE}">MỞ RỘNG SỰ KIỆN ĐỒNG HÀNH ({sub("F", "2", 9)})</text>

  <!-- F2 fact graph -->
  <rect x="570" y="376" width="84" height="34" rx="8" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.5"/>
  <text x="612" y="398" text-anchor="middle" font-size="12.5" font-weight="700" fill="{NAVY_DARK}">Einstein</text>

  <line x1="654" y1="393" x2="720" y2="393" stroke="{ORANGE}" stroke-width="2.2" marker-end="url(#arrOrange)"/>
  <text x="687" y="385" text-anchor="middle" font-size="11.5" font-weight="700" fill="{ORANGE}">won</text>

  <rect x="728" y="376" width="160" height="34" rx="8" fill="{WHITE}" stroke="{ORANGE}" stroke-width="1.6"/>
  <text x="808" y="398" text-anchor="middle" font-size="12" font-weight="700" fill="{INK}">Nobel Prize in Physics</text>

  <rect x="570" y="420" width="318" height="34" rx="8" fill="{WHITE}" stroke="{ORANGE_BORDER}" stroke-width="1.3"/>
  <text x="729" y="442" text-anchor="middle" font-size="12" font-weight="600" fill="{ORANGE}">Qualifiers: {{time: 1921, place: Switzerland}}</text>

  <!-- Two compact right-side badges inside extension strip -->
  <rect x="904" y="344" width="230" height="52" rx="9" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.5"/>
  <text x="1019" y="366" text-anchor="middle" font-size="11.5" font-weight="700" fill="{TEAL}">Unseen entity / role</text>
  <text x="1019" y="384" text-anchor="middle" font-size="12" font-weight="700" fill="{INK}">-&gt; Inductive (MetaNIR)</text>

  <rect x="904" y="404" width="230" height="52" rx="9" fill="{WHITE}" stroke="{ORANGE}" stroke-width="1.5"/>
  <text x="1019" y="426" text-anchor="middle" font-size="11.5" font-weight="700" fill="{ORANGE}">Time 1921 + Nested</text>
  <text x="1019" y="444" text-anchor="middle" font-size="12" font-weight="700" fill="{INK}">-&gt; Unified (UniHR)</text>
</svg>'''
    compile_svg("FIG-01_einstein_running_example", svg, png_width=2400)


def build_fig02_formalizations():
    # 1160 x 375 white bg: 3 equal cards w=368, gap=16
    markers = {
        "arrGray": MUTED,
        "arrNavy": NAVY,
        "arrTeal": TEAL,
    }
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 375" width="1160" height="375" font-family="{FONT}">
  {defs_block(markers)}
  <rect x="0" y="0" width="1160" height="375" fill="{WHITE}"/>

  <!-- CARD 1: Hyperedge Formalization -->
  {shadow_rect(12, 12, 368, 351, rx=14, fill=WHITE)}
  <rect x="12" y="12" width="368" height="351" rx="14" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.8"/>
  <path d="M 12,26 Q 12,12 26,12 L 366,12 Q 380,12 380,26 L 380,54 L 12,54 Z" fill="#EDF1F5"/>
  <line x1="12" y1="54" x2="380" y2="54" stroke="{BORDER}" stroke-width="1.2"/>
  <text x="196" y="39" text-anchor="middle" font-size="15.5" font-weight="700" fill="{INK}">1. Hyperedge Formalization</text>

  <!-- Outer hyperedge hull -->
  <rect x="34" y="96" width="324" height="202" rx="26" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="2.0"/>
  <rect x="74" y="78" width="244" height="28" rx="9" fill="{MUTED}"/>
  <text x="196" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">educated_with_degree_major</text>

  <!-- 4 flat entities with fixed order badges (1)..(4) -->
  <!-- Node (1) -->
  <rect x="52" y="128" width="132" height="56" rx="10" fill="{WHITE}" stroke="{MUTED}" stroke-width="1.5"/>
  <circle cx="68" cy="144" r="11" fill="{ORANGE}"/>
  <text x="68" y="148" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">1</text>
  <text x="125" y="162" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">Einstein</text>

  <!-- Node (2) -->
  <rect x="208" y="128" width="132" height="56" rx="10" fill="{WHITE}" stroke="{MUTED}" stroke-width="1.5"/>
  <circle cx="224" cy="144" r="11" fill="{ORANGE}"/>
  <text x="224" y="148" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">2</text>
  <text x="281" y="162" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">Uni. Zurich</text>

  <!-- Node (3) -->
  <rect x="52" y="210" width="132" height="56" rx="10" fill="{WHITE}" stroke="{MUTED}" stroke-width="1.5"/>
  <circle cx="68" cy="226" r="11" fill="{ORANGE}"/>
  <text x="68" y="230" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">3</text>
  <text x="125" y="244" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">PhD</text>

  <!-- Node (4) -->
  <rect x="208" y="210" width="132" height="56" rx="10" fill="{WHITE}" stroke="{MUTED}" stroke-width="1.5"/>
  <circle cx="224" cy="226" r="11" fill="{ORANGE}"/>
  <text x="224" y="230" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">4</text>
  <text x="281" y="244" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">Physics</text>

  <text x="196" y="286" text-anchor="middle" font-size="11.5" font-weight="600" fill="{ORANGE}">Thứ tự &amp; số lượng thực thể khóa cứng</text>
  <rect x="34" y="314" width="324" height="34" rx="8" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1"/>
  <text x="196" y="336" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}" font-style="italic">(H, {sub("e", "1", 10)}, {sub("e", "2", 10)}, {sub("e", "3", 10)}, {sub("e", "4", 10)})</text>

  <!-- CARD 2: Role-Value Pair Formalization -->
  {shadow_rect(396, 12, 368, 351, rx=14, fill=WHITE)}
  <rect x="396" y="12" width="368" height="351" rx="14" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.8"/>
  <path d="M 396,26 Q 396,12 410,12 L 750,12 Q 764,12 764,26 L 764,54 L 396,54 Z" fill="#EDF1F5"/>
  <line x1="396" y1="54" x2="764" y2="54" stroke="{BORDER}" stroke-width="1.2"/>
  <text x="580" y="39" text-anchor="middle" font-size="15.5" font-weight="700" fill="{INK}">2. Role-Value Pair Formalization</text>

  <!-- Central hollow dashed circle with '=' -->
  <circle cx="580" cy="186" r="24" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="2.0" stroke-dasharray="4,3"/>
  <text x="580" y="194" text-anchor="middle" font-size="22" font-weight="800" fill="{MUTED}">=</text>

  <!-- 4 symmetric radial edges (arrowheads terminate cleanly outside entity boxes) -->
  <line x1="560" y1="168" x2="486" y2="125" stroke="{MUTED}" stroke-width="2.0" marker-end="url(#arrGray)"/>
  <line x1="600" y1="168" x2="674" y2="125" stroke="{MUTED}" stroke-width="2.0" marker-end="url(#arrGray)"/>
  <line x1="560" y1="204" x2="486" y2="245" stroke="{MUTED}" stroke-width="2.0" marker-end="url(#arrGray)"/>
  <line x1="600" y1="204" x2="674" y2="245" stroke="{MUTED}" stroke-width="2.0" marker-end="url(#arrGray)"/>

  <!-- 4 outer entity pills -->
  <rect x="414" y="80" width="114" height="36" rx="9" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.5"/>
  <text x="471" y="103" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">Einstein</text>
  <rect x="498" y="135" width="58" height="20" rx="5" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="527" y="149" text-anchor="middle" font-size="11" font-weight="600" fill="{MUTED}">person</text>

  <rect x="632" y="80" width="114" height="36" rx="9" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.5"/>
  <text x="689" y="103" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">Uni. Zurich</text>
  <rect x="598" y="135" width="76" height="20" rx="5" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="636" y="149" text-anchor="middle" font-size="11" font-weight="600" fill="{MUTED}">institution</text>

  <rect x="414" y="252" width="114" height="36" rx="9" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.5"/>
  <text x="471" y="275" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">PhD</text>
  <rect x="498" y="213" width="58" height="20" rx="5" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="527" y="227" text-anchor="middle" font-size="11" font-weight="600" fill="{MUTED}">degree</text>

  <rect x="632" y="252" width="114" height="36" rx="9" fill="{CARD_BG}" stroke="{MUTED}" stroke-width="1.5"/>
  <text x="689" y="275" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}">Physics</text>
  <rect x="606" y="213" width="58" height="20" rx="5" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="635" y="227" text-anchor="middle" font-size="11" font-weight="600" fill="{MUTED}">major</text>

  <text x="580" y="304" text-anchor="middle" font-size="11.5" font-weight="600" fill="{MUTED}">Mọi cặp bình đẳng, mất phân cấp chính - phụ</text>
  <rect x="418" y="314" width="324" height="34" rx="8" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1"/>
  <text x="580" y="336" text-anchor="middle" font-size="13.5" font-weight="700" fill="{INK}" font-style="italic">{{{sub("r", "i", 10)} : {sub("v", "i", 10)}}} (<tspan font-style="normal">i = 1..4</tspan>)</text>

  <!-- CARD 3: Hyper-Relational Formalization (Highlighted) -->
  {shadow_rect(780, 12, 368, 351, rx=14, fill=WHITE)}
  <rect x="780" y="12" width="368" height="351" rx="14" fill="{WHITE}" stroke="{NAVY}" stroke-width="2.6"/>
  <path d="M 780,26 Q 780,12 794,12 L 1134,12 Q 1148,12 1148,26 L 1148,54 L 780,54 Z" fill="{NAVY}"/>
  <text x="888" y="39" text-anchor="middle" font-size="15" font-weight="700" fill="{WHITE}">3. Hyper-Relational</text>
  <!-- Corner badge -->
  <rect x="994" y="20" width="142" height="25" rx="12.5" fill="{TEAL_BRIGHT}"/>
  <text x="1065" y="37" text-anchor="middle" font-size="11" font-weight="700" fill="{NAVY_DARK}">Chuẩn mực chọn dùng</text>

  <!-- Upper primary triple tier -->
  <rect x="796" y="72" width="336" height="90" rx="11" fill="{NAVY_LIGHT}" stroke="{NAVY_BORDER}" stroke-width="1.3"/>
  <text x="964" y="92" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">Tầng 1: Bộ ba chính (Primary Triple)</text>

  <rect x="810" y="106" width="96" height="40" rx="9" fill="{WHITE}" stroke="{NAVY}" stroke-width="2.0"/>
  <text x="858" y="131" text-anchor="middle" font-size="13.5" font-weight="700" fill="{NAVY_DARK}">Einstein</text>

  <line x1="906" y1="126" x2="1012" y2="126" stroke="{NAVY}" stroke-width="2.8" marker-end="url(#arrNavy)"/>
  <rect x="920" y="102" width="84" height="20" rx="5" fill="{NAVY}"/>
  <text x="962" y="116" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">educated_at</text>

  <rect x="1020" y="106" width="98" height="40" rx="9" fill="{WHITE}" stroke="{NAVY}" stroke-width="2.0"/>
  <text x="1069" y="131" text-anchor="middle" font-size="13.5" font-weight="700" fill="{NAVY_DARK}">Uni. Zurich</text>

  <!-- Lower qualifier tier hanging off primary edge midpoint (962, 126) -->
  <circle cx="962" cy="126" r="4.5" fill="{TEAL}" stroke="{WHITE}" stroke-width="1.3"/>
  <path d="{rounded_path([(962, 131), (962, 184), (882, 184), (882, 206)], 8)}" fill="none" stroke="{TEAL}" stroke-width="2.0" stroke-dasharray="5,3" marker-end="url(#arrTeal)"/>
  <path d="{rounded_path([(962, 131), (962, 184), (1046, 184), (1046, 206)], 8)}" fill="none" stroke="{TEAL}" stroke-width="2.0" stroke-dasharray="5,3" marker-end="url(#arrTeal)"/>

  <rect x="802" y="212" width="154" height="72" rx="10" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.7"/>
  <text x="879" y="234" text-anchor="middle" font-size="11.5" font-weight="700" fill="{TEAL}">degree</text>
  <line x1="879" y1="240" x2="879" y2="252" stroke="{TEAL}" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <rect x="832" y="256" width="94" height="22" rx="6" fill="{WHITE}" stroke="{TEAL}" stroke-width="1.2"/>
  <text x="879" y="271" text-anchor="middle" font-size="12.5" font-weight="700" fill="{INK}">PhD</text>

  <rect x="972" y="212" width="154" height="72" rx="10" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.7"/>
  <text x="1049" y="234" text-anchor="middle" font-size="11.5" font-weight="700" fill="{TEAL}">major</text>
  <line x1="1049" y1="240" x2="1049" y2="252" stroke="{TEAL}" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <rect x="1002" y="256" width="94" height="22" rx="6" fill="{WHITE}" stroke="{TEAL}" stroke-width="1.2"/>
  <text x="1049" y="271" text-anchor="middle" font-size="12.5" font-weight="700" fill="{INK}">Physics</text>

  <text x="964" y="303" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">Giữ bộ ba chính + qualifiers linh hoạt</text>
  <rect x="802" y="314" width="324" height="34" rx="8" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="1.3"/>
  <text x="964" y="336" text-anchor="middle" font-size="13.5" font-weight="700" fill="{NAVY_DARK}" font-style="italic">((h, r, t), {{{sub("q", "i", 10)} : {sub("v", "i", 10)}}}) <tspan font-style="normal">(i = 1..2)</tspan></text>
</svg>'''
    compile_svg("FIG-02_three_formalizations", svg, png_width=2400)


def build_fig02b_taxonomy():
    # 1160 x 542 white bg: CLEAN taxonomy tree (NO exclusion rationale inside SVG)
    markers = {
        "arrSlate": MUTED,
        "arrNavy": NAVY,
        "arrTeal": TEAL,
    }
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 542" width="1160" height="542" font-family="{FONT}">
  {defs_block(markers)}
  <rect x="0" y="0" width="1160" height="542" fill="{WHITE}"/>

  <!-- TOP FORMALIZATIONS BAR -->
  <rect x="14" y="8" width="1132" height="40" rx="10" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1.4"/>
  <text x="34" y="33" font-size="13" font-weight="700" fill="{INK}">3 Dạng Hình thức hóa Nền tảng:</text>
  <rect x="272" y="15" width="144" height="26" rx="13" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.2"/>
  <text x="344" y="33" text-anchor="middle" font-size="12.5" font-weight="600" fill="{MUTED}">Hyperedge</text>
  <rect x="430" y="15" width="166" height="26" rx="13" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.2"/>
  <text x="513" y="33" text-anchor="middle" font-size="12.5" font-weight="600" fill="{MUTED}">Role-Value Pair</text>
  <rect x="610" y="14" width="322" height="28" rx="14" fill="{NAVY}"/>
  <text x="771" y="33" text-anchor="middle" font-size="12.5" font-weight="700" fill="{WHITE}">Hyper-Relational ★ (Nền tảng 5 bài báo)</text>

  <!-- TREE CONNECTORS -->
  <path d="{rounded_path([(186, 224), (210, 224), (210, 102), (240, 102)], 8)}" fill="none" stroke="{MUTED}" stroke-width="1.8"/>
  <path d="{rounded_path([(186, 224), (210, 224), (210, 180), (240, 180)], 8)}" fill="none" stroke="{MUTED}" stroke-width="1.8"/>
  <path d="{rounded_path([(186, 224), (210, 224), (210, 322), (236, 322)], 8)}" fill="none" stroke="{NAVY}" stroke-width="2.6"/>

  <!-- ROOT NODE -->
  {shadow_rect(14, 182, 172, 84, rx=12, fill=WHITE)}
  <rect x="14" y="182" width="172" height="84" rx="12" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="2.0"/>
  <text x="100" y="213" text-anchor="middle" font-size="14" font-weight="700" fill="{NAVY_DARK}">Link Prediction</text>
  <text x="100" y="233" text-anchor="middle" font-size="13.5" font-weight="700" fill="{NAVY_DARK}">trên N-ary KG</text>
  <text x="100" y="253" text-anchor="middle" font-size="11" font-weight="600" fill="{MUTED}">Survey EMNLP 2025</text>

  <!-- BRANCH 1: Spatial Mapping (§3.1) -->
  <rect x="240" y="64" width="240" height="76" rx="10" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1.5"/>
  <text x="360" y="96" text-anchor="middle" font-size="14" font-weight="700" fill="{INK}">1. Spatial Mapping (§3.1)</text>
  <text x="360" y="118" text-anchor="middle" font-size="11.5" fill="{MUTED}">Chiếu thực thể vào không gian hình học</text>

  <line x1="480" y1="102" x2="510" y2="102" stroke="{MUTED}" stroke-width="1.5"/>
  <rect x="510" y="64" width="636" height="76" rx="10" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.4"/>
  <text x="528" y="86" font-size="12" fill="{BODY}"><tspan font-weight="700" fill="{INK}">Euclidean:</tspan> m-TransH, RAE, RETA</text>
  <text x="528" y="107" font-size="12" fill="{BODY}"><tspan font-weight="700" fill="{INK}">Hyperbolic:</tspan> HYPER2, PolygonE, WPolygonE+</text>
  <text x="528" y="128" font-size="12" fill="{BODY}"><tspan font-weight="700" fill="{INK}">Complex:</tspan> ShrinkE, HYPERMONO</text>

  <!-- BRANCH 2: Tensor Decomposition (§3.2) -->
  <rect x="240" y="152" width="240" height="56" rx="10" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1.5"/>
  <text x="360" y="177" text-anchor="middle" font-size="14" font-weight="700" fill="{INK}">2. Tensor Decomp. (§3.2)</text>
  <text x="360" y="196" text-anchor="middle" font-size="11.5" fill="{MUTED}">Phân rã tensor bậc cao</text>

  <line x1="480" y1="180" x2="510" y2="180" stroke="{MUTED}" stroke-width="1.5"/>
  <rect x="510" y="152" width="636" height="56" rx="10" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.4"/>
  <text x="528" y="185" font-size="12.5" fill="{BODY}"><tspan font-weight="700" fill="{INK}">High-order Tensor:</tspan> HSimplE, HypE, GETD, S2S</text>

  <!-- BRANCH 3: Neural Networks (§3.3 - Highlighted Container) -->
  {shadow_rect(236, 220, 910, 232, rx=13, fill=WHITE)}
  <rect x="236" y="220" width="910" height="232" rx="13" fill="#F8FBFF" stroke="{NAVY}" stroke-width="2.2"/>
  <rect x="248" y="232" width="186" height="208" rx="10" fill="{NAVY}"/>
  <text x="341" y="324" text-anchor="middle" font-size="15.5" font-weight="700" fill="{WHITE}">3. Neural</text>
  <text x="341" y="346" text-anchor="middle" font-size="15.5" font-weight="700" fill="{WHITE}">Networks (§3.3)</text>
  <text x="341" y="370" text-anchor="middle" font-size="11.5" fill="#CFE2FF">Trọng tâm nghiên cứu</text>

  <!-- Connectors from Neural box to 5 sub-rows -->
  <path d="{rounded_path([(434, 336), (452, 336), (452, 249), (470, 249)], 5)}" fill="none" stroke="{NAVY}" stroke-width="1.7"/>
  <path d="{rounded_path([(434, 336), (452, 336), (452, 289), (470, 289)], 5)}" fill="none" stroke="{NAVY}" stroke-width="1.7"/>
  <path d="{rounded_path([(434, 336), (452, 336), (452, 329), (470, 329)], 5)}" fill="none" stroke="{NAVY}" stroke-width="1.7"/>
  <path d="{rounded_path([(434, 336), (452, 336), (452, 369), (470, 369)], 5)}" fill="none" stroke="{NAVY}" stroke-width="1.7"/>
  <path d="{rounded_path([(434, 336), (452, 336), (452, 415), (470, 415)], 5)}" fill="none" stroke="{TEAL}" stroke-width="2.0"/>

  <!-- Row 1: FCN -->
  <rect x="470" y="232" width="662" height="34" rx="8" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.2"/>
  <text x="486" y="254" font-size="12.5" font-weight="700" fill="{INK}">FCN (§3.3.1):</text>
  <text x="640" y="254" font-size="12.5" fill="{MUTED}">NaLP, t-NaLP, NeuInfer</text>

  <!-- Row 2: CNN -> HINGE -->
  <rect x="470" y="272" width="662" height="34" rx="8" fill="{WHITE}" stroke="{NAVY_BORDER}" stroke-width="1.4"/>
  <text x="486" y="294" font-size="12.5" font-weight="700" fill="{NAVY_DARK}">CNN (§3.3.2):</text>
  <rect x="638" y="277" width="160" height="24" rx="6" fill="{NAVY}"/>
  <text x="718" y="294" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">★ HINGE (WWW 2020)</text>
  <text x="812" y="294" font-size="12.5" fill="{MUTED}">•  RAM, HyConvE, HyCubE</text>

  <!-- Row 3: Transformer -> GRAN -->
  <rect x="470" y="312" width="662" height="34" rx="8" fill="{WHITE}" stroke="{NAVY_BORDER}" stroke-width="1.4"/>
  <text x="486" y="334" font-size="12.5" font-weight="700" fill="{NAVY_DARK}">Transformer (§3.3.3):</text>
  <rect x="638" y="317" width="174" height="24" rx="6" fill="{NAVY}"/>
  <text x="725" y="334" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">★ GRAN (ACL-F 2021)</text>
  <text x="826" y="334" font-size="12.5" fill="{MUTED}">•  HyTransformer, HyNT, HIST</text>

  <!-- Row 4: GNN General -> StarE -->
  <rect x="470" y="352" width="662" height="34" rx="8" fill="{WHITE}" stroke="{NAVY_BORDER}" stroke-width="1.4"/>
  <text x="486" y="374" font-size="12.5" font-weight="700" fill="{NAVY_DARK}">GNN - General (§3.3.4):</text>
  <rect x="638" y="357" width="166" height="24" rx="6" fill="{NAVY}"/>
  <text x="721" y="374" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">★ StarE (EMNLP 2020)</text>
  <text x="818" y="374" font-size="12.5" fill="{MUTED}">•  HAHE, QUAD, HyperFormer</text>

  <!-- Row 5: GNN Special -> MetaNIR -->
  <rect x="470" y="392" width="662" height="48" rx="8" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.5"/>
  <text x="486" y="413" font-size="12.5" font-weight="700" fill="{TEAL}">GNN - Special (§3.4):</text>
  <text x="640" y="413" font-size="12.5" font-weight="700" fill="{INK}">Inductive (§3.4.2): <tspan font-weight="400" fill="{MUTED}">QBLP •</tspan></text>
  <rect x="794" y="397" width="202" height="24" rx="6" fill="{TEAL}"/>
  <text x="895" y="414" text-anchor="middle" font-size="12" font-weight="700" fill="{WHITE}">★ MetaNIR (COLING 2025)</text>
  <text x="1008" y="414" font-size="12.5" fill="{MUTED}">•  HART</text>
  <text x="640" y="433" font-size="11.5" fill="{MUTED}"><tspan font-weight="700" fill="{BODY}">Temporal (§3.4.1):</tspan> NE-Net, HypeTKG   |   <tspan font-weight="700" fill="{BODY}">Few-shot (§3.4.3):</tspan> HANCL, MetaRH</text>

  <!-- BOTTOM PANEL: Post-Survey UniHR -->
  <rect x="14" y="466" width="1132" height="66" rx="12" fill="{ORANGE_LIGHT}" stroke="{ORANGE}" stroke-width="2.0" stroke-dasharray="8,5"/>
  <rect x="28" y="479" width="194" height="40" rx="8" fill="{ORANGE}"/>
  <text x="125" y="497" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">MỞ RỘNG HẬU-SURVEY</text>
  <text x="125" y="512" text-anchor="middle" font-size="10.5" font-weight="600" fill="#FFE6D5">Chưa có trong EMNLP 2025</text>

  <rect x="236" y="481" width="182" height="36" rx="9" fill="{WHITE}" stroke="{ORANGE}" stroke-width="2.0"/>
  <text x="327" y="504" text-anchor="middle" font-size="14" font-weight="800" fill="{ORANGE}">★ UniHR (AAAI 2026)</text>

  <text x="434" y="495" font-size="13" font-weight="700" fill="{INK}">Unified Hierarchical GNN (HiSL) + Masked Transformer trên biểu diễn không mất mát HiDR</text>
  <text x="434" y="516" font-size="12.5" fill="{BODY}">Thống nhất trực tiếp đa loại đồ thị: <tspan font-weight="700" fill="{ORANGE}">HKG + TKG + Nested KG + HTKG</tspan></text>
</svg>'''
    compile_svg("FIG-02b_taxonomy_tree", svg, png_width=2400)


def build_fig03_roadmap():
    # 1180 x 475 white bg: Taxonomy anchor -> Axis 1 (Transductive) -> Axis 2 (Inductive) & Axis 3 (Unified)
    markers = {
        "arrNavy": NAVY,
        "arrTeal": TEAL,
        "arrOrange": ORANGE,
        "arrSlate": MUTED,
    }
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 475" width="1180" height="475" font-family="{FONT}">
  {defs_block(markers)}
  <rect x="0" y="0" width="1180" height="475" fill="{WHITE}"/>

  <!-- LEFT ANCHOR: Wei et al. (EMNLP 2025 Survey) -->
  {shadow_rect(12, 56, 178, 360, rx=13, fill=WHITE)}
  <rect x="12" y="56" width="178" height="360" rx="13" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1.8"/>
  <text x="101" y="92" text-anchor="middle" font-size="14.5" font-weight="700" fill="{INK}">Wei et al.</text>
  <text x="101" y="112" text-anchor="middle" font-size="12.5" font-weight="600" fill="{MUTED}">EMNLP 2025 Survey</text>
  <line x1="32" y1="126" x2="170" y2="126" stroke="{BORDER}" stroke-width="1.2"/>

  <rect x="26" y="148" width="150" height="50" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.3"/>
  <text x="101" y="178" text-anchor="middle" font-size="12.5" font-weight="600" fill="{MUTED}">Spatial Mapping</text>

  <rect x="26" y="212" width="150" height="50" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.3"/>
  <text x="101" y="242" text-anchor="middle" font-size="12.5" font-weight="600" fill="{MUTED}">Tensor Decomp.</text>

  <rect x="26" y="280" width="150" height="66" rx="10" fill="{NAVY}"/>
  <text x="101" y="309" text-anchor="middle" font-size="13.5" font-weight="700" fill="{WHITE}">Neural Networks</text>
  <text x="101" y="329" text-anchor="middle" font-size="11" fill="#CFE2FF">Hyper-Relational</text>

  <!-- Arrow from Survey Neural Networks to Axis 1 HINGE -->
  <path d="{rounded_path([(176, 313), (198, 313), (198, 232), (228, 232)], 8)}" fill="none" stroke="{NAVY}" stroke-width="2.4" marker-end="url(#arrNavy)"/>

  <!-- CENTER ZONE: Axis 1 (Transductive HKG) -->
  <rect x="210" y="14" width="516" height="444" rx="14" fill="#F4F8FE" stroke="{NAVY_BORDER}" stroke-width="1.8"/>
  <rect x="224" y="26" width="488" height="32" rx="8" fill="{NAVY}"/>
  <text x="468" y="47" text-anchor="middle" font-size="13.5" font-weight="700" fill="{WHITE}">Trục 1: Ngữ cảnh Cục bộ vs. Toàn đồ thị (Transductive HKG)</text>

  <!-- Card 1: HINGE -->
  {shadow_rect(232, 152, 136, 160, rx=11, fill=WHITE)}
  <rect x="232" y="152" width="136" height="160" rx="11" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.8"/>
  <rect x="232" y="152" width="136" height="32" rx="8" fill="{NAVY_LIGHT}"/>
  <text x="300" y="173" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">CNN  |  WWW 2020</text>
  <text x="300" y="206" text-anchor="middle" font-size="15.5" font-weight="800" fill="{INK}">HINGE</text>
  <line x1="248" y1="218" x2="352" y2="218" stroke="{BORDER}" stroke-width="1"/>
  <text x="300" y="241" text-anchor="middle" font-size="12" font-weight="600" fill="{BODY}">Bộ ba gốc +</text>
  <text x="300" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="{BODY}">Bộ năm rời rạc</text>
  <text x="300" y="294" text-anchor="middle" font-size="11" fill="{MUTED}">1-1 Scoring</text>

  <!-- Card 2: StarE -->
  {shadow_rect(400, 152, 138, 160, rx=11, fill=WHITE)}
  <rect x="400" y="152" width="138" height="160" rx="11" fill="{WHITE}" stroke="{NAVY}" stroke-width="1.8"/>
  <rect x="400" y="152" width="138" height="32" rx="8" fill="{NAVY_LIGHT}"/>
  <text x="469" y="173" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">GNN  |  EMNLP 2020</text>
  <text x="469" y="206" text-anchor="middle" font-size="15.5" font-weight="800" fill="{INK}">StarE</text>
  <line x1="416" y1="218" x2="522" y2="218" stroke="{BORDER}" stroke-width="1"/>
  <text x="469" y="241" text-anchor="middle" font-size="12" font-weight="600" fill="{BODY}">Lan truyền toàn cục</text>
  <text x="469" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="{BODY}">+ Chuẩn hóa WD50K</text>
  <text x="469" y="294" text-anchor="middle" font-size="11" fill="{MUTED}">1-N Scoring</text>

  <!-- Card 3: GRAN -->
  {shadow_rect(570, 152, 140, 160, rx=11, fill=WHITE)}
  <rect x="570" y="152" width="140" height="160" rx="11" fill="{WHITE}" stroke="{NAVY}" stroke-width="2.2"/>
  <rect x="570" y="152" width="140" height="32" rx="8" fill="{NAVY}"/>
  <text x="640" y="173" text-anchor="middle" font-size="11" font-weight="700" fill="{WHITE}">Transformer | ACL-F 21</text>
  <text x="640" y="206" text-anchor="middle" font-size="15.5" font-weight="800" fill="{NAVY_DARK}">GRAN</text>
  <line x1="586" y1="218" x2="694" y2="218" stroke="{BORDER}" stroke-width="1"/>
  <text x="640" y="241" text-anchor="middle" font-size="12" font-weight="600" fill="{BODY}">Edge-biased</text>
  <text x="640" y="259" text-anchor="middle" font-size="12" font-weight="600" fill="{BODY}">Attention 4 cạnh</text>
  <text x="640" y="294" text-anchor="middle" font-size="11" fill="{TEAL}" font-weight="700">Nhanh gấp 9-10x</text>

  <!-- Arrows & floating top pill callouts between HINGE -> StarE -> GRAN -->
  <line x1="368" y1="232" x2="394" y2="232" stroke="{NAVY}" stroke-width="2.4" marker-end="url(#arrNavy)"/>
  <line x1="538" y1="232" x2="564" y2="232" stroke="{NAVY}" stroke-width="2.4" marker-end="url(#arrNavy)"/>

  <!-- Floating callout pills above arrows so zero collision with cards -->
  <rect x="316" y="84" width="136" height="36" rx="8" fill="{WHITE}" stroke="{NAVY_BORDER}" stroke-width="1.3"/>
  <text x="384" y="106" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">+ GNN toàn đồ thị</text>
  <line x1="384" y1="120" x2="384" y2="224" stroke="{NAVY_BORDER}" stroke-width="1.3" stroke-dasharray="3,2"/>

  <rect x="478" y="84" width="154" height="36" rx="8" fill="{WHITE}" stroke="{NAVY_BORDER}" stroke-width="1.3"/>
  <text x="555" y="106" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">- GNN nặng, + 4 cạnh</text>
  <line x1="555" y1="120" x2="555" y2="224" stroke="{NAVY_BORDER}" stroke-width="1.3" stroke-dasharray="3,2"/>

  <!-- RIGHT TOP ZONE: Axis 2 (Inductive MetaNIR) -->
  <rect x="826" y="14" width="342" height="212" rx="14" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="2.0"/>
  <rect x="842" y="26" width="310" height="30" rx="8" fill="{TEAL}"/>
  <text x="997" y="46" text-anchor="middle" font-size="13" font-weight="700" fill="{WHITE}">Trục 2: Thế giới mở (Inductive)</text>

  {shadow_rect(868, 74, 282, 134, rx=12, fill=WHITE)}
  <rect x="868" y="74" width="282" height="134" rx="12" fill="{WHITE}" stroke="{TEAL}" stroke-width="2.0"/>
  <rect x="868" y="74" width="282" height="32" rx="9" fill="#D4F0EE"/>
  <text x="1009" y="95" text-anchor="middle" font-size="12" font-weight="700" fill="{TEAL}">GNN + GRAN Scorer  |  COLING 2025</text>
  <text x="1009" y="128" text-anchor="middle" font-size="16" font-weight="800" fill="{INK}">MetaNIR</text>
  <text x="1009" y="154" text-anchor="middle" font-size="12.5" font-weight="600" fill="{BODY}">Role Graph 16 mẫu vị trí</text>
  <text x="1009" y="174" text-anchor="middle" font-size="12.5" font-weight="600" fill="{BODY}">+ Episodic Meta-learning</text>
  <text x="1009" y="196" text-anchor="middle" font-size="11" font-weight="700" fill="{TEAL}">Unseen Entity &amp; Unseen Role</text>

  <!-- Arrow GRAN -> MetaNIR cleanly routed in wide gutter x=726..826 -->
  <path d="{rounded_path([(710, 198), (776, 198), (776, 144), (860, 144)], 10)}" fill="none" stroke="{TEAL}" stroke-width="2.6" marker-end="url(#arrTeal)"/>
  <rect x="734" y="124" width="84" height="38" rx="8" fill="{WHITE}" stroke="{TEAL}" stroke-width="1.3"/>
  <text x="776" y="140" text-anchor="middle" font-size="10.5" font-weight="700" fill="{TEAL}">+ Role Graph</text>
  <text x="776" y="154" text-anchor="middle" font-size="10.5" font-weight="700" fill="{TEAL}">&amp; Meta-learn</text>

  <!-- RIGHT BOTTOM ZONE: Axis 3 (Unified Post-Survey UniHR) -->
  <rect x="826" y="246" width="342" height="212" rx="14" fill="{ORANGE_LIGHT}" stroke="{ORANGE}" stroke-width="2.0" stroke-dasharray="7,4"/>
  <rect x="842" y="258" width="310" height="30" rx="8" fill="{ORANGE}"/>
  <text x="997" y="278" text-anchor="middle" font-size="13" font-weight="700" fill="{WHITE}">Trục 3: Thống nhất Phân tầng (Hậu-Survey)</text>

  {shadow_rect(868, 304, 282, 136, rx=12, fill=WHITE)}
  <rect x="868" y="304" width="282" height="136" rx="12" fill="{WHITE}" stroke="{ORANGE}" stroke-width="2.0"/>
  <rect x="868" y="304" width="282" height="32" rx="9" fill="#FFE8D6"/>
  <text x="1009" y="325" text-anchor="middle" font-size="12" font-weight="700" fill="{ORANGE}">Post-Survey  |  AAAI 2026</text>
  <text x="1009" y="358" text-anchor="middle" font-size="16" font-weight="800" fill="{INK}">UniHR</text>
  <text x="1009" y="384" text-anchor="middle" font-size="12.5" font-weight="600" fill="{BODY}">HiDR lossless (giữ nguyên h, r, t)</text>
  <text x="1009" y="404" text-anchor="middle" font-size="12.5" font-weight="600" fill="{BODY}">+ HiSL (Intra-fact + Inter-fact)</text>
  <text x="1009" y="426" text-anchor="middle" font-size="11" font-weight="700" fill="{ORANGE}">HKG + TKG + Nested KG + HTKG</text>

  <!-- Arrow GRAN -> UniHR cleanly routed in wide gutter x=726..826 -->
  <path d="{rounded_path([(710, 266), (776, 266), (776, 350), (860, 350)], 10)}" fill="none" stroke="{ORANGE}" stroke-width="2.6" marker-end="url(#arrOrange)"/>
  <rect x="734" y="294" width="84" height="38" rx="8" fill="{WHITE}" stroke="{ORANGE}" stroke-width="1.3"/>
  <text x="776" y="310" text-anchor="middle" font-size="10.5" font-weight="700" fill="{ORANGE}">+ HiDR &amp;</text>
  <text x="776" y="324" text-anchor="middle" font-size="10.5" font-weight="700" fill="{ORANGE}">Intra / Inter</text>

  <!-- Dashed route from StarE underneath Trục 1 cards into UniHR -->
  <path d="{rounded_path([(469, 312), (469, 404), (860, 404)], 10)}" fill="none" stroke="{MUTED}" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arrSlate)"/>
  <rect x="506" y="388" width="212" height="28" rx="7" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.2"/>
  <text x="612" y="406" text-anchor="middle" font-size="11.5" font-weight="700" fill="{MUTED}">Kế thừa nhu cầu Inter-fact GNN</text>
</svg>'''
    compile_svg("FIG-03_three_axis_roadmap", svg, png_width=2400)


def build_fig03_mini():
    # 520 x 104 compact corner locator / preview
    markers = {
        "arrN": NAVY,
        "arrT": TEAL,
        "arrO": ORANGE,
    }
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 104" width="520" height="104" font-family="{FONT}">
  {defs_block(markers)}
  <rect x="2" y="2" width="516" height="100" rx="14" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.5"/>

  <!-- HINGE -> StarE -> GRAN -->
  <rect x="14" y="32" width="90" height="40" rx="20" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="1.6"/>
  <text x="59" y="57" text-anchor="middle" font-size="13" font-weight="700" fill="{NAVY_DARK}">HINGE</text>

  <line x1="104" y1="52" x2="128" y2="52" stroke="{NAVY}" stroke-width="2.0" marker-end="url(#arrN)"/>

  <rect x="134" y="32" width="90" height="40" rx="20" fill="{NAVY_LIGHT}" stroke="{NAVY}" stroke-width="1.6"/>
  <text x="179" y="57" text-anchor="middle" font-size="13" font-weight="700" fill="{NAVY_DARK}">StarE</text>

  <line x1="224" y1="52" x2="248" y2="52" stroke="{NAVY}" stroke-width="2.0" marker-end="url(#arrN)"/>

  <rect x="254" y="32" width="90" height="40" rx="20" fill="{NAVY}"/>
  <text x="299" y="57" text-anchor="middle" font-size="13" font-weight="700" fill="{WHITE}">GRAN</text>

  <!-- Branch to MetaNIR (top) & UniHR (bottom) -->
  <path d="{rounded_path([(344, 44), (368, 44), (368, 28), (392, 28)], 6)}" fill="none" stroke="{TEAL}" stroke-width="2.0" marker-end="url(#arrT)"/>
  <path d="{rounded_path([(344, 60), (368, 60), (368, 76), (392, 76)], 6)}" fill="none" stroke="{ORANGE}" stroke-width="2.0" marker-end="url(#arrO)"/>

  <rect x="398" y="10" width="108" height="36" rx="18" fill="{TEAL_LIGHT}" stroke="{TEAL}" stroke-width="1.8"/>
  <text x="452" y="33" text-anchor="middle" font-size="13" font-weight="700" fill="{TEAL}">MetaNIR</text>

  <rect x="398" y="58" width="108" height="36" rx="18" fill="{ORANGE_LIGHT}" stroke="{ORANGE}" stroke-width="1.8" stroke-dasharray="4,2"/>
  <text x="452" y="81" text-anchor="middle" font-size="13" font-weight="700" fill="{ORANGE}">UniHR</text>
</svg>'''
    compile_svg("FIG-03_mini", svg, png_width=1250)


if __name__ == "__main__":
    crop_survey_fig1()
    build_fig00_hero()
    build_fig01_einstein()
    build_fig02_formalizations()
    build_fig02b_taxonomy()
    build_fig03_roadmap()
    build_fig03_mini()
    print("All custom figures generated successfully!")
