"""Generate the vector artwork for the README and the writing desk, without fonts or assets from a CDN."""

import itertools
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compose(cover=False):
    r = random.Random(594)
    w, h = (1360, 426) if cover else (930, 700)
    cx, cy = (1008, 123) if cover else (159, 213)
    output = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<title>诗舟 · 江风入画</title>
<defs>
 <linearGradient id="rice" x2="0" y2="1">
 <stop stop-color="#f9f5e9"/><stop offset=".61" stop-color="#f3edda"/>
 <stop offset=".83" stop-color="#dde6d8"/><stop offset="1" stop-color="#95bdb3"/>
 </linearGradient>
 <linearGradient id="fog" x2="0" y2="1"><stop stop-color="#f8f6ec" stop-opacity="0"/>
 <stop offset="1" stop-color="#f4f1e1" stop-opacity=".89"/></linearGradient>
 <linearGradient id="sun" x2=".35" y2="1"><stop stop-color="#c44530"/><stop offset="1" stop-color="#e78d64"/></linearGradient>
 <pattern id="fiber" width="231" height="161" patternUnits="userSpaceOnUse"><path
  d="M7 12l6 1m24 45l3 -2m4 72l8 1m46-100l2 4m7 46l9 0m14 43l4 3m49 -111l7 -2m-4 115l9 2m25 -40l1 2m-44 -30l4 -3"
  fill="none" stroke="#553d1b" opacity=".075"/></pattern>
</defs>
<rect width="100%" height="100%" fill="url(#rice)"/>
<circle cx="{cx}" cy="{cy}" r="{51 if cover else 49}" fill="url(#sun)" opacity=".95"/>'''
    ]
    add = output.append
    for i in range(19):
        x, y = cx + r.uniform(-100, 75), cy + r.uniform(18, 58)
        add(
            f'<path d="M{x:.1f} {y:.1f}h{r.uniform(16, 100):.1f}" stroke="#fffae9" stroke-opacity=".6" stroke-width="{r.uniform(0.2, 2):.1f}"/>'
        )

    def pine(x, y, size, color):
        add(
            f'<g transform="translate({x:.1f} {y:.1f}) scale({size:.3f})" fill="{color}"><path d="M0 1l-1 -32 2 32z"/>'
        )
        for up, spread in [(29, 4), (25, 7), (18, 10), (11, 12)]:
            add(
                f'<path d="M0 {-up - 7}Q{-spread / 3} {-up} {-spread} {-up + 1}l5 1 -3 1.3Q0 {-up + 2} {spread} {-up + 3}Q{spread / 2} {-up} 0 {-up - 7}Z"/>'
            )
        add("</g>")

    def ridge(points, color, jitter, bottom, trees=False):
        # Displace the midpoint recursively so ridges have several scales of detail.
        def split(x1, y1, x2, y2, a):
            if x2 - x1 < 4:
                return [(x1, y1)]
            x = (x1 + x2) / 2
            y = (y1 + y2) / 2 + r.uniform(-a, a)
            return split(x1, y1, x, y, a * 0.66) + split(x, y, x2, y2, a * 0.66)

        coords = []
        for (x1, y1), (x2, y2) in itertools.pairwise(points):
            coords.extend(split(x1 * w, y1 * h, x2 * w, y2 * h, jitter))
        coords.append((points[-1][0] * w, points[-1][1] * h))
        # A shore ends at the waterline, including where the path dips below it.
        path = " ".join(f"{x:.1f},{min(y, bottom):.1f}" for x, y in coords)
        add(f'<path d="M{path} L{w} {bottom}H0Z" fill="{color}"/>')
        if trees:
            for x, y in coords[::3]:
                if y < bottom - 8 and r.random() < 0.65:
                    pine(x, y + 4, r.uniform(0.18, 0.72), color)
        for x, y in coords[::2]:
            if y < bottom - 24:
                dx = r.uniform(-25, 8)
                add(
                    f'<path d="M{x:.1f} {y:.1f} l{dx:.1f} {r.uniform(9, 24):.1f} 4 -6z" fill="#fff" opacity=".07"/>'
                )

    if cover:
        mountains = [
            [
                (0, 0.84),
                (0.34, 0.79),
                (0.41, 0.61),
                (0.49, 0.67),
                (0.58, 0.39),
                (0.68, 0.54),
                (0.75, 0.43),
                (0.80, 0.54),
                (0.91, 0.19),
                (1, 0.43),
            ],
            [
                (0, 0.8),
                (0.37, 0.84),
                (0.46, 0.76),
                (0.55, 0.62),
                (0.62, 0.68),
                (0.71, 0.53),
                (0.77, 0.67),
                (0.88, 0.49),
                (0.99, 0.26),
                (1, 0.27),
            ],
            [
                (0, 0.83),
                (0.51, 0.84),
                (0.59, 0.70),
                (0.66, 0.72),
                (0.74, 0.79),
                (0.82, 0.60),
                (0.9, 0.65),
                (1, 0.40),
            ],
        ]
    else:
        mountains = [
            [
                (0, 0.38),
                (0.09, 0.50),
                (0.18, 0.47),
                (0.23, 0.53),
                (0.35, 0.61),
                (0.45, 0.57),
                (0.58, 0.64),
                (0.7, 0.54),
                (0.79, 0.58),
                (0.9, 0.44),
                (1, 0.41),
            ],
            [
                (0, 0.43),
                (0.11, 0.53),
                (0.15, 0.56),
                (0.29, 0.63),
                (0.4, 0.69),
                (0.56, 0.66),
                (0.67, 0.72),
                (0.85, 0.55),
                (1, 0.48),
            ],
            [
                (0, 0.54),
                (0.07, 0.59),
                (0.14, 0.63),
                (0.26, 0.68),
                (0.38, 0.76),
                (0.51, 0.78),
                (0.64, 0.70),
                (0.79, 0.69),
                (0.90, 0.62),
                (1, 0.60),
            ],
        ]
    for i, (points, color) in enumerate(zip(mountains, ["#c7d3c7", "#92b4ae", "#5d908c"])):
        bottom = int(h * (0.77 + i * 0.029))
        ridge(points, color, 17 if cover else 12, bottom)
        y = int(h * (0.39 + i * 0.115))
        add(f'<rect y="{y}" width="100%" height="{bottom - y}" fill="url(#fog)"/>')
    if cover:
        near = [
            (0, 0.88),
            (0.31, 0.85),
            (0.44, 0.81),
            (0.53, 0.86),
            (0.70, 0.87),
            (0.83, 0.79),
            (0.9, 0.69),
            (1, 0.57),
        ]
    else:
        near = [
            (0, 0.655),
            (0.09, 0.72),
            (0.20, 0.79),
            (0.32, 0.84),
            (0.59, 0.856),
            (0.74, 0.83),
            (0.92, 0.72),
            (1, 0.65),
        ]
    ridge(near, "#467e78", 6, int(h * 0.847), True)
    add(f'<rect y="{h * 0.742:.0f}" width="100%" height="{h * 0.108:.0f}" fill="url(#fog)"/>')
    for _ in range(170):
        x, y = r.uniform(0, w), r.uniform(h * 0.85, h)
        add(
            f'<path d="M{x:.1f} {y:.1f}h{r.uniform(4, 73):.1f}" stroke="{r.choice(["#fff4d9", "#35625c"])}" stroke-opacity="{r.uniform(0.07, 0.39):.2f}" stroke-width="{r.uniform(0.3, 1.5):.1f}"/>'
        )
    # Near shore, clumps of pine, and the ferry.
    ridge(
        [
            (0, 0.68 if not cover else 0.80),
            (0.07, 0.78 if not cover else 0.87),
            (0.25, 0.906),
            (0.50, 0.939),
            (0.79, 0.91),
            (0.90, 0.823),
            (1, 0.65 if cover else 0.735),
        ],
        "#245654",
        5,
        h * 0.902,
        True,
    )
    add(f"""<g transform="translate({int(w * (0.703 if cover else 0.484))},{int(0.918 * h)})" fill="#173e3c">
<path d="M-55 -11Q-41 -4 54 -12L43 -2Q10 3 -40 0Z"/><path d="M-28 -9Q-26 -29 5 -23L19 -11ZM-27 -10H13L3 -21H-15Z" fill-rule="evenodd"/>
<path d="M21 -10l5 -18 5 1 3 17z"/><circle cx="29" cy="-31" r="3"/><path d="M21 -31l9 -5 6 4z"/>
<path d="M23 -23L61 4M-60 4l98 0" stroke="#173e3c" stroke-width="1.4"/>
<circle cx="-24" cy="-14" r="3.1" fill="#c74d32"/>
<path d="M-39 9H40m-59 4h23" stroke="#204641" opacity=".47"/></g>""")
    for dx, dy, k in [
        (63, -61, 1),
        (98, -75, 0.65),
        (120, -54, 0.8),
        (159, -84, 0.47),
        (48, -79, 0.45),
    ]:
        add(
            f'<path transform="translate({cx + dx} {cy + dy}) scale({k})" d="M-11 -4Q-3 -5 0 0Q6 -7 13 -7Q5 -5 0 2Q-5 -3 -11 -4" fill="#294843"/>'
        )
    if cover:
        add("""<g fill="#163c39">
<text x="82" y="85" font-family="Georgia,serif" font-size="21" letter-spacing="7">VERSEBOAT</text>
<text x="74" y="213" font-family="STKaiti,KaiTi,Songti SC,Noto Serif CJK SC,serif" font-size="119" letter-spacing="17">诗舟</text>
<g fill="#af3f2c" transform="translate(353 141)">
<rect width="38" height="69" rx="5"/>
<text x="19" y="27" text-anchor="middle" font-family="serif" fill="#fcf2df" font-size="21">唐<tspan x="19" dy="27">宋</tspan></text></g>
<text x="85" y="276" font-size="26" letter-spacing="4" font-family="Songti SC,SimSun,serif">从零训练的中文古诗生成器</text>
</g>""")
    add('<rect width="100%" height="100%" fill="url(#fiber)"/></svg>')
    return "\n".join(output)


if __name__ == "__main__":
    for name, cover in [("docs/cover.svg", True), ("verseboat/static/ink.svg", False)]:
        dest = ROOT / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(compose(cover), encoding="utf-8")
