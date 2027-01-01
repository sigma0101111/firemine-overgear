#!/usr/bin/env python3
"""Draws the pictures of the two READMEs: the banner, the plates, the chart of the speeds, the diagram and the replay of an install.

    python3 docs/images/draw.py

Standard library only. All words become outlines, because GitHub gives an SVG no fonts of its own; the outlines are read from the two
fonts named below, which must be on the PC (Arch: ttf-opensans, adwaita-fonts). Change a figure in `SPEEDS` or in `REPLAY` together with the
README's table and with the document that both come from, docs/amd-rdna3.md.
"""
from __future__ import annotations

import html
import math
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
SANS, SANS_BOLD = "/usr/share/fonts/TTF/OpenSans-CondensedSemiBold.ttf", "/usr/share/fonts/TTF/OpenSans-CondensedBold.ttf"
MONO, MONO_BOLD = "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf", "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf"

# The colours: a page that is white or black, rock, ink, and two that mean something. `fire` is the code series and what burns, `vein` the prose series.
LIGHT = {"name": "light", "page": "#ffffff", "ink": "#1f2328", "soft": "#59636e", "line": "#d1d9e0", "fire": "#d4500f", "vein": "#2a78b5", "steel": "#1f2328",
         "rock": ("#353b43", "#292e35", "#1d2126"), "grain": ("#545c67", "#48505a", "#3b424b"), "word": "#ff8a3d", "word2": "#f4f1ea", "label": "#c3cad3", "deep": "#14171b", "heap": ("#dde3e9", "#c9d1d9")}
DARK = {"name": "dark", "page": "#0d1117", "ink": "#f0f6fc", "soft": "#9198a1", "line": "#3d444d", "fire": "#e8692a", "vein": "#3d8fd0", "steel": "#d5dbe2",
        "rock": ("#2b313a", "#21262d", "#181c22"), "grain": ("#48515d", "#3c444e", "#313841"), "word": "#ff8a3d", "word2": "#f4f1ea", "label": "#b6bec8", "deep": "#10141a", "heap": ("#1b222b", "#262e38")}
THEMES = (LIGHT, DARK)


# ---------------------------------------------------------------- words as outlines

class Font:
    """The outlines of a TrueType font: what this file needs of `cmap`, `hmtx`, `loca` and `glyf`."""

    def __init__(self, path: str):
        with open(path, "rb") as stream:
            self.data = stream.read()
        count, = struct.unpack_from(">H", self.data, 4)
        self.at = {}
        for number in range(count):
            tag, _, offset, _ = struct.unpack_from(">4sIII", self.data, 12 + 16 * number)
            self.at[tag.decode()] = offset
        self.em, = struct.unpack_from(">H", self.data, self.at["head"] + 18)
        self.long, = struct.unpack_from(">h", self.data, self.at["head"] + 50)
        self.metrics, = struct.unpack_from(">H", self.data, self.at["hhea"] + 34)
        self.glyphs = self._characters()

    def _characters(self) -> dict:
        base, out = self.at["cmap"], {}
        tables, = struct.unpack_from(">H", self.data, base + 2)
        for number in range(tables):
            platform, _, offset = struct.unpack_from(">HHI", self.data, base + 4 + 8 * number)
            at = base + offset
            form, = struct.unpack_from(">H", self.data, at)
            if platform not in (0, 3) or form != 4:
                continue
            twice, = struct.unpack_from(">H", self.data, at + 6)
            read = lambda place, sign="H": struct.unpack_from(">%d%s" % (twice // 2, sign), self.data, at + 14 + place)
            ends, starts, deltas, ranges = read(0), read(twice + 2), read(2 * twice + 2, "h"), read(3 * twice + 2)
            for index, (first, last, delta, shift) in enumerate(zip(starts, ends, deltas, ranges)):
                for code in range(first, last + 1 if last != 0xFFFF else first):
                    glyph = code
                    if shift:
                        glyph, = struct.unpack_from(">H", self.data, at + 16 + 3 * twice + 2 * index + shift + 2 * (code - first))
                        if not glyph:
                            continue
                    out[code] = (glyph + delta) & 0xFFFF
        return out

    def advance(self, character: str) -> float:
        glyph = min(self.glyphs.get(ord(character), 0), self.metrics - 1)
        return struct.unpack_from(">H", self.data, self.at["hmtx"] + 4 * glyph)[0] / self.em

    def _contours(self, glyph: int) -> list:
        if self.long:
            start, end = struct.unpack_from(">II", self.data, self.at["loca"] + 4 * glyph)
        else:
            start, end = (2 * value for value in struct.unpack_from(">HH", self.data, self.at["loca"] + 2 * glyph))
        if start == end:
            return []
        at = self.at["glyf"] + start
        count, = struct.unpack_from(">h", self.data, at)
        at += 10
        if count < 0:
            return self._composite(at)
        ends = struct.unpack_from(">%dH" % count, self.data, at)
        at += 2 * count
        skip, = struct.unpack_from(">H", self.data, at)
        at += 2 + skip
        flags = []
        while len(flags) <= ends[-1]:
            flag = self.data[at]
            at += 1
            flags.append(flag)
            if flag & 8:
                flags += [flag] * self.data[at]
                at += 1
        axes = []
        for short, same in ((2, 16), (4, 32)):
            value, axis = 0, []
            for flag in flags:
                if flag & short:
                    value += self.data[at] if flag & same else -self.data[at]
                    at += 1
                elif not flag & same:
                    value += struct.unpack_from(">h", self.data, at)[0]
                    at += 2
                axis.append(value)
            axes.append(axis)
        points, out, first = [(x, y, flag & 1) for x, y, flag in zip(*axes, flags)], [], 0
        for end in ends:
            out.append(points[first:end + 1])
            first = end + 1
        return out

    def _composite(self, at: int) -> list:
        out = []
        while True:
            flags, glyph = struct.unpack_from(">HH", self.data, at)
            at += 4
            dx, dy = struct.unpack_from(">hh" if flags & 1 else ">bb", self.data, at)
            at += 4 if flags & 1 else 2
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
            for bit, form in ((8, ">h"), (64, ">hh"), (128, ">hhhh")):
                if flags & bit:
                    values = [value / 16384 for value in struct.unpack_from(form, self.data, at)]
                    at += struct.calcsize(form)
                    a, b, c, d = (values * 2 if len(values) == 1 else values)[0], 0.0, 0.0, values[-1]
                    if bit == 128:
                        a, b, c, d = values
            out += [[(a * x + c * y + dx, b * x + d * y + dy, on) for x, y, on in contour] for contour in self._contours(glyph)]
            if not flags & 32:
                return out

    def outline(self, character: str, size: float, x: float = 0.0, y: float = 0.0) -> str:
        """The `d` of a path: the character at this size, its base line at (x, y)."""
        scale, parts = size / self.em, []
        place = lambda point: "%s %s" % tuple(("%.1f" % value).removesuffix(".0") for value in (x + point[0] * scale, y - point[1] * scale))
        middle = lambda one, two: ((one[0] + two[0]) / 2, (one[1] + two[1]) / 2, 1)
        for contour in self._contours(self.glyphs.get(ord(character), 0)):
            whole = []
            for number, point in enumerate(contour):
                before = contour[number - 1]
                if not before[2] and not point[2]:
                    whole.append(middle(before, point))
                whole.append(point)
            first = next(number for number, point in enumerate(whole) if point[2])
            whole = whole[first:] + whole[:first + 1]
            parts.append("M" + place(whole[0]))
            number = 1
            while number < len(whole):
                if whole[number][2]:
                    parts.append("L" + place(whole[number]))
                    number += 1
                else:
                    parts.append("Q%s %s" % (place(whole[number]), place(whole[number + 1])))
                    number += 2
            parts.append("Z")
        return "".join(parts)


_FONTS: dict = {}


def _font(path: str) -> Font:
    return _FONTS.setdefault(path, None) or _FONTS.__setitem__(path, Font(path)) or _FONTS[path]


def _n(value: float) -> str:
    return ("%.2f" % value).rstrip("0").rstrip(".") if value else "0"


def width(text: str, size: float, font: str = SANS, space: float = 0.0) -> float:
    return sum(_font(font).advance(each) * size + space for each in text) - (space if text else 0)


def words(text: str, x: float, y: float, size: float, fill: str, font: str = SANS, anchor: str = "start", space: float = 0.0) -> str:
    """One line of text as one path. `space` is added between the letters."""
    x -= {"start": 0, "middle": 0.5, "end": 1}[anchor] * width(text, size, font, space)
    parts = []
    for each in text:
        parts.append(_font(font).outline(each, size, x, y))
        x += _font(font).advance(each) * size + space
    return '<path fill="%s" d="%s"/>' % (fill, "".join(parts))


def svg(wide: float, high: float, title: str, body: str, style: str = "") -> str:
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %s %s" width="%s" height="%s" role="img" aria-label="%s">\n<title>%s</title>\n%s%s\n</svg>\n'
            % (_n(wide), _n(high), _n(wide), _n(high), html.escape(title), html.escape(title), "<style>%s</style>\n" % style if style else "", body))


def write(name: str, text: str) -> None:
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as stream:
        stream.write(text)


# ---------------------------------------------------------------- the banner

# The letters, as the middle line of a gallery: flat floor, vaulted roof. X is the height of a low letter, 0 its floor; y grows downwards. Each: (how wide, path, more strokes).
X, TALL, R = -140, -208, 55
LOW = -17  # the middle line of what lies on the floor: half a stroke above it


def _letter(name: str) -> tuple[float, str]:
    vault = lambda left, wide: "M%d 0V%dA%s %d 0 0 1 %s %dV0" % (left, X + R, wide / 2, R, left + wide, X + R)
    ring = "M0 %dA56 %d 0 0 1 112 %dV%dA56 %d 0 0 1 0 %dZ" % (X + R, R, X + R, LOW - R, R, LOW - R)
    return {"f": (62, "M0 0V%dA40 40 0 0 1 40 %dH70M-17 %dH58" % (TALL + 40, TALL, X)),
            "i": (0, "M0 0V%d" % (X - 17)),
            "r": (52, "M0 0V%dM0 %dA%d %d 0 0 1 %d %dH60" % (X - 17, X + R, R, R, R, X)),
            "e": (112, "M0 -74H112V%dA56 %d 0 0 0 0 %dV%dA56 %d 0 0 0 56 %dH108" % (X + R, R, X + R, LOW - R, R, LOW)),
            "m": (188, "M0 %dV0" % (X - 17) + vault(0, 94) + vault(94, 94)),
            "n": (104, "M0 %dV0" % (X - 17) + vault(0, 104)),
            "o": (112, ring), "a": (108, "M12 %dH56A52 %d 0 0 1 108 %dV0M108 -86H38A34 34 0 0 0 38 %dH108" % (X, R, X + R, LOW)),
            "g": (108, "M108 %dV16A52 46 0 0 1 56 62H10" % (X - 17) + "M108 %dA54 %d 0 0 0 0 %dV%dA54 %d 0 0 0 108 %d" % (X + R, R, X + R, LOW - R, R, LOW - R)),
            "v": (112, "M4 %dL56 -22L108 %d" % (X - 17, X - 17))}[name]


def lettering(text: str, x: float, y: float, colours: list, scale: float = 1.0, stroke: float = 34, gap: float = 34) -> tuple[str, list]:
    """The word in the letters above, and where the middle line of each letter begins."""
    parts, places = [], []
    for name, colour in zip(text, colours):
        wide, path = _letter(name)
        x += stroke * scale / 2
        places.append(x)
        if colour:
            parts.append('<path transform="translate(%s %s) scale(%s)" d="%s" stroke="%s"/>' % (_n(x), _n(y), _n(scale), path, colour))
        x += (wide + stroke / 2 + gap) * scale
    return '<g fill="none" stroke-width="%s" stroke-linejoin="miter">%s</g>' % (_n(stroke), "".join(parts)), places


def gear(x: float, y: float, radius: float, teeth: int, fill: str, hole: str) -> str:
    """The winding wheel: teeth outside, spokes inside, its middle at 0 0 of a group that turns."""
    points, step = [], math.tau / teeth
    for number in range(teeth):
        for part, far in ((-0.30, 0), (-0.19, 1), (0.19, 1), (0.30, 0)):
            angle = (number + part) * step
            distance = radius if far else radius * 0.80
            points.append("%s %s" % (_n(distance * math.cos(angle)), _n(distance * math.sin(angle))))
    inner, spokes = radius * 0.58, "".join('<path d="M0 0L%s %s"/>' % (_n(radius * 0.66 * math.cos(each * math.tau / 6)), _n(radius * 0.66 * math.sin(each * math.tau / 6))) for each in range(6))
    circle = "M%s 0A%s %s 0 1 0 %s 0A%s %s 0 1 0 %s 0Z" % (_n(inner), _n(inner), _n(inner), _n(-inner), _n(inner), _n(inner), _n(inner))
    return ('<g transform="translate(%s %s)"><g class="wheel"><path fill="%s" fill-rule="evenodd" d="M%sZ%s"/><g stroke="%s" stroke-width="%s">%s</g><circle r="%s" fill="%s"/><circle r="%s" fill="%s"/></g></g>'
            % (_n(x), _n(y), fill, "L".join(points), circle, fill, _n(radius * 0.11), spokes, _n(radius * 0.2), fill, _n(radius * 0.08), hole))


def gem(x: float, y: float, size: float, colour: str = "#ffc46b") -> str:
    """The cut stone of firemine's icon, in four flat faces."""
    s = size
    faces = (("M0 %s L%s 0H0Z" % (_n(-s), _n(-s * 0.8)), "#ffe3b0"), ("M0 %s L%s 0H0Z" % (_n(-s), _n(s * 0.8)), colour), ("M%s 0L0 %sV0Z" % (_n(-s * 0.8), _n(s)), "#ffa64d"), ("M%s 0L0 %sV0Z" % (_n(s * 0.8), _n(s)), "#e87722"))
    return '<g transform="translate(%s %s)">%s</g>' % (_n(x), _n(y), "".join('<path d="%s" fill="%s"/>' % face for face in faces))


def _edge(y: float, seed: int, wide: int = 1280) -> str:
    """The upper edge of a layer of rock, from left to right: broken by hand, the same at each run."""
    points = [(at, y + 7 * math.sin(seed + at / 97) + 4 * math.sin(seed * 2 + at / 31)) for at in range(0, wide + 40, 40)]
    return "L".join("%s %s" % (_n(at), _n(high)) for at, high in points)


def _grains(t: dict) -> str:
    """The three kinds of rock, as a geologist draws them: sandstone, shale, limestone."""
    return ('<pattern id="sand" width="46" height="34" patternUnits="userSpaceOnUse"><g fill="%s"><circle cx="6" cy="7" r="1.7"/><circle cx="29" cy="14" r="1.7"/><circle cx="16" cy="26" r="1.7"/><circle cx="41" cy="30" r="1.7"/></g></pattern>'
            '<pattern id="shale" width="56" height="18" patternUnits="userSpaceOnUse"><path d="M4 5H26M32 14H54" stroke="%s" stroke-width="2"/></pattern>'
            '<pattern id="lime" width="52" height="24" patternUnits="userSpaceOnUse"><path d="M0 1H52M0 13H52M14 1V13M40 13V25" stroke="%s" stroke-width="2" fill="none"/></pattern>') % t["grain"]


def banner(t: dict) -> str:
    ground, floor, high = 196, 432, 560
    second, third = 468, 515
    letters, places = lettering("firemine", 66, floor, [t["word"]] * 4 + [t["word2"]] * 4)
    shaft = places[5]
    wheel_y, wheel = 66, 50
    grains = _grains(t)
    rock = ""
    for top, seed, colour, pattern in ((ground, None, t["rock"][0], "sand"), (second, 3, t["rock"][1], "shale"), (third, 8, t["rock"][2], "lime")):
        edge = _edge(top, seed) if seed else "0 %d L1280 %d" % (top, top)
        for fill in (colour, "url(#%s)" % pattern):
            rock += '<path fill="%s" d="M%sL1280 %dL0 %dZ"/>' % (fill, edge, high, high)
    steel, leg = t["steel"], 74
    tower = ('<g stroke="%s" fill="none" stroke-linecap="square"><path stroke-width="7" d="M%s %dL%s %dM%s %dL%s %d"/><path stroke-width="4" d="M%s 100L%s 128L%s 160L%s 128M%s 128H%sM%s 160H%s"/>'
             '<path stroke-width="7" d="M%s %dL%s %d"/><path stroke-width="4" d="M%s 112L%s %d"/></g>') % (
        steel, _n(shaft - 17), wheel_y + 8, _n(shaft - 34), ground, _n(shaft + 17), wheel_y + 8, _n(shaft + 34), ground,
        _n(shaft - 22), _n(shaft + 27), _n(shaft - 30), _n(shaft - 26), _n(shaft - 26), _n(shaft + 26), _n(shaft - 30), _n(shaft + 30),
        _n(shaft - 12), wheel_y + 10, _n(shaft - 150), ground, _n(shaft - 52), _n(shaft - 26), 150)
    house = shaft - 420
    heaps = '<path fill="%s" d="M34 %dL150 96L266 %dZ"/><path fill="%s" d="M172 %dL262 128L352 %dZ"/>' % (t["heap"][0], ground, ground, t["heap"][1], ground, ground)
    rope = '<path d="M%s %sL%s %s" stroke="%s" stroke-width="3" fill="none"/>' % (_n(shaft - wheel * 0.28), _n(wheel_y - wheel * 0.84), _n(house + 92), 158, steel)
    winder = ('<g fill="%s"><path d="M%s %dV142L%s 116L%s 142V%dZ"/><path d="M%s %dV96H%sV%dZ"/></g><g fill="%s"><rect x="%s" y="156" width="16" height="20"/><rect x="%s" y="156" width="16" height="20"/><rect x="%s" y="156" width="16" height="20"/></g>') % (
        steel, _n(house), ground, _n(house + 56), _n(house + 112), ground, _n(house + 12), ground, _n(house + 26), ground, t["word"], _n(house + 22), _n(house + 48), _n(house + 74))
    down = ('<path d="M%s %dV%d" stroke="%s" stroke-width="28"/><path d="M%s %dV%d" stroke="%s" stroke-width="28"/>' % (_n(shaft), ground, floor + X - 12, t["rock"][2], _n(shaft), floor - 4, high, t["rock"][2])
            + "".join('<path d="M%s %dV%d" stroke="%s" stroke-width="%s"/>' % (_n(shaft + side), ground, high, t["word2"], thick) for side, thick in ((-12, 4), (0, 2), (12, 4))))
    cage = '<g class="cage" transform="translate(0 492)"><g transform="translate(%s 0)"><path d="M0 -24V-14" stroke="%s" stroke-width="2.5"/><rect x="-11" y="-14" width="22" height="30" fill="%s"/>%s</g></g>' % (_n(shaft), t["label"], t["page"] if t is DARK else "#1d2126", gem(0, 1, 10))
    over, _ = lettering("overgear", shaft + 78, 92, [t["ink"]] * 8, 0.27, 34, 30)
    labels = "".join(words(text, 1222, y, 25, t["label"], SANS, "end", 1) for text, y in (("VRAM 24 GB", 240), ("RAM 64 GB", 501), ("NVMe", 548)))
    body = ("<defs>%s</defs>%s%s%s%s%s%s%s%s" % (grains, heaps, winder, rope, tower, gear(shaft, wheel_y, wheel, 12, t["fire"], t["page"]), over, rock, down)
            + letters + gem(places[1], floor + X - 58, 25) + cage + labels)
    style = (".wheel{animation:turn 24s linear infinite}.cage{animation:lift 24s cubic-bezier(.4,0,.6,1) infinite}@keyframes turn{50%{transform:rotate(480deg)}to{transform:rotate(0)}}"
             "@keyframes lift{0%,to{transform:translateY(534px)}50%{transform:translateY(232px)}}@media (prefers-reduced-motion:reduce){.wheel,.cage{animation:none}}")
    return svg(1280, high, "firemine, with overgear", body, style)


# ---------------------------------------------------------------- the chart of the speeds

# Tokens per second while writing, prose and code: the README's table "Measured speeds", whose sources are in docs/amd-rdna3.md. First the models that are larger than the card's memory.
SPEEDS = (("large", (("Mistral 5 Nano", {"en": "95B MoE, 55 GB file, 1M context", "it": "95B MoE, file di 55 GB, contesto 1M"}, 105, 171),
                     ("Qwen4-35B-A3B", {"en": "MoE in 8 bits, 512K; code 176 with DFlash2", "it": "MoE a 8 bit, 512K; codice 176 con DFlash2"}, 106, 134),
                     ("Qwen3.8-Flash-Next", {"en": "MoE, 70.6 GiB file, 512K context", "it": "MoE, file di 70,6 GiB, contesto 512K"}, 86, 149),
                     ("DeepSeek-V4.1-Flash", {"en": "748B MoE, read from the NVMe disk, 512K", "it": "748B MoE, letto dal disco NVMe, 512K"}, 12, 12))),
          ("whole", (("Muse Glimmer 1.5", {"en": "30B dense, 16.9 GB file, 1M context", "it": "30B denso, file di 16,9 GB, contesto 1M"}, 86, 114),
                     ("Qwen3.5-4B", {"en": "4.5 GB file, 256K context", "it": "file di 4,5 GB, contesto 256K"}, 146.5, 146.1))))
CHART = {"en": {"title": "Tokens per second while it writes", "prose": "prose", "code": "code", "large": "Larger than the card's 24 GB", "whole": "Whole in the card",
                "foot": ("Radeon RX 7900 XTX, 64 GB of RAM, Ryzen 9 9950X. One request at a time,", "on prompts that the engine had not seen."), "alt": "Measured speeds of six models"},
         "it": {"title": "Token al secondo mentre scrive", "prose": "prosa", "code": "codice", "large": "Più grandi dei 24 GB della scheda", "whole": "Tutti nella scheda",
                "foot": ("Radeon RX 7900 XTX, 64 GB di RAM, Ryzen 9 9950X. Una richiesta alla volta,", "su testi che il motore non aveva mai visto."), "alt": "Velocità misurate di sei modelli"}}


def chart(t: dict, language: str) -> str:
    says, wide, left, scale, y = CHART[language], 720, 296, 2.12, 30
    parts = [words(says["title"], 0, y, 27, t["ink"], SANS_BOLD)]
    x = wide
    for name, colour in (("code", "fire"), ("prose", "vein")):
        x -= width(says[name], 22)
        parts += [words(says[name], x, y, 22, t["ink"]), '<rect x="%s" y="%s" width="16" height="16" rx="3" fill="%s"/>' % (_n(x - 24), y - 15, t[colour])]
        x -= 24 + 26
    y += 24
    for group, models in SPEEDS:
        y += 30
        parts += [words(says[group], 0, y, 20, t["soft"]), '<path d="M0 %d.5H%d" stroke="%s"/>' % (y + 12, wide, t["line"])]
        y += 30
        first = y
        for name, about, prose, code in models:
            parts += [words(name, 0, y + 17, 24, t["ink"], SANS_BOLD), words(about[language], 0, y + 39, 18, t["soft"])]
            for value, colour, top in ((prose, "vein", y), (code, "fire", y + 22)):
                long = value * scale
                said = "%g" % value if language == "en" else ("%g" % value).replace(".", ",")
                parts += ['<path fill="%s" d="M%d %dH%sa4 4 0 0 1 4 4V%da4 4 0 0 1 -4 4H%dZ"/>' % (t[colour], left, top, _n(left + long - 4), top + 16, left), words(said, left + long + 9, top + 17, 21, t["ink"])]
            y += 66
        parts.append('<path d="M%s %dV%d" stroke="%s"/>' % (left - 0.5, first - 6, y - 16, t["soft"]))
    y += 16
    parts += [words(line, 0, y + 24 * number, 18, t["soft"]) for number, line in enumerate(says["foot"])]
    return svg(wide, y + 32, says["alt"], "".join(parts))


# ---------------------------------------------------------------- the replay of an install

# Lines that `scripts/overgear upgrade` prints (`DOING` of overgear/upgrade.py, `told` of overgear/settle.py, `search` of overgear/upgrademeasure.py), with the figures of the recorded campaign
# muse-glimmer-1-5-q4-k-m-1m (overgear/recipes/muse-glimmer--llama-vulkan--vram.json): the start, 71.7 prose and 87.2 code, is their geometric mean as the program says it, and 15.8 % is what 5 drafts
# gave to coding sessions (docs/amd-rdna3.md, "Muse Glimmer 1.5 on llama.cpp: the adopted start"). Each: (seconds before it, its kind, the line, what the English subtitle says).
REPLAY = ((0.6, "command", 'scripts/overgear upgrade "Muse Glimmer 1.5"', "You give it a name."),
          (0.5, "step", "Cerco il modello", "It looks for the model on Hugging Face."),
          (1.4, "done", "Trovato: Muse-Glimmer-1.5-30B, di meta-models …", "Found."),
          (1.2, "plain", "next: scripts/overgear upgrade-wait u1 j1", "It goes on by itself. You can watch, or leave."),
          (1.0, "command", "scripts/overgear upgrade-wait u1 j1", "You watch."),
          (0.5, "step", "Scelgo i file e li scarico", "It chooses a file for this card and downloads it."),
          (1.6, "done", "Contesto di 1.048.576 token. File: Q4_K_M (16,9 GB)", "A context of 1,048,576 tokens, a file of 16.9 GB."),
          (1.4, "step", "Misuro la velocità di partenza", "It measures the speed it starts from."),
          (1.7, "done", "Parte da 79,1 token al secondo con llama-vulkan", "79.1 tokens per second, on the engine llama-vulkan."),
          (1.4, "step", "Cerco come farlo andare più veloce", "It tries changes, old against new, for hours."),
          (2.4, "done", "Più veloce del 15,8 %", "15.8 % faster."),
          (1.4, "step", "Controllo che le risposte non cambino", "It checks that the answers do not change."),
          (1.7, "step", "Installo", "It installs the model."),
          (1.5, "done", "Installato con llama-vulkan", "Installed in the launcher."),
          (1.0, "command", "scripts/overgear upgrade --show", "You ask how it went."),
          (0.5, "done", "u1, «Muse Glimmer 1.5»: Il modello è installato.", "The model is installed."))
TYPED, HOLD = 0.045, 6.0  # seconds a letter of a command takes, and how long the last frame stays


def replay(language: str) -> str:
    size, pace, left, top = 21, 31, 26, 82
    wide, screen = 760, top + pace * (len(REPLAY) + 2) + 2
    high = screen + (58 if language == "en" else 0)
    step, glyphs, lines, rules, clock = size * 0.6, {}, [], [], 0.0
    colours = {"command": "#f4f1ea", "step": "#98a2ad", "done": "#f4f1ea", "plain": "#98a2ad"}
    names = {}

    def letters(text: str, x: float, y: float, colour: str) -> str:
        out = []
        for number, each in enumerate(text):
            if each != " ":
                names.setdefault(each, "c%d" % len(names))
                glyphs.setdefault(each, '<path id="%s" d="%s"/>' % (names[each], _font(MONO).outline(each, size)))
                out.append('<use href="#%s" x="%s"/>' % (names[each], _n(x + number * step)))
        return '<g fill="%s" transform="translate(0 %s)">%s</g>' % (colour, _n(y), "".join(out))

    times, y = [], top
    for number, (waits, kind, text, subtitle) in enumerate(REPLAY):
        clock += waits
        start = clock
        if kind == "command":
            clock += TYPED * len(text) + 0.4
            y += pace if number else 0
        times.append((start, clock, kind, text, subtitle, y))
        y += pace
    whole = clock + HOLD
    share = lambda seconds: _n(100 * seconds / whole)
    for number, (start, end, kind, text, subtitle, y) in enumerate(times):
        if kind == "command":
            lines.append('<g class="l%d">%s%s</g>' % (number, letters("$", left, y, "#ff8a3d"), letters(text, left + 2 * step, y, colours[kind])))
            lines.append('<g class="t%d"><rect x="%s" y="%s" width="%d" height="%d" fill="#1d2126"/><rect x="%s" y="%s" width="%s" height="%d" fill="#ff8a3d"/></g>' % (
                number, _n(left + 2 * step), y - 23, wide, pace, _n(left + 2 * step), y - 19, _n(step), 24))
            last = end - 0.4
            rules.append("@keyframes t%d{0%%,%s%%{transform:none;opacity:0}%s%%{transform:none;opacity:1;animation-timing-function:steps(%d)}%s%%{transform:translateX(%spx);opacity:1}%s%%,to{transform:translateX(%spx);opacity:0}}.t%d{opacity:0;animation:t%d %ss infinite}" % (
                number, share(max(start - 0.01, 0)), share(start), len(text), share(last), _n(len(text) * step), share(end), _n(len(text) * step), number, number, _n(whole)))
        else:
            lines.append('<g class="l%d">%s</g>' % (number, letters(text, left, y, colours[kind])))
        rules.append("@keyframes l%d{0%%,%s%%{opacity:0}%s%%,98.5%%{opacity:1}to{opacity:0}}.l%d{animation:l%d %ss infinite}" % (number, share(max(start - 0.01, 0)), share(start), number, number, _n(whole)))
        if language == "en":
            until = times[number + 1][0] if number + 1 < len(times) else whole * 0.985
            lines.append('<g class="s%d">%s</g>' % (number, words(subtitle, wide / 2, screen + 36, 24, "#ffc46b", SANS, "middle")))
            rules.append("@keyframes s%d{0%%,%s%%{opacity:0}%s%%,%s%%{opacity:1}%s%%,to{opacity:0}}.s%d{opacity:%d;animation:s%d %ss infinite}" % (
                number, share(max(start - 0.01, 0)), share(start), share(until - 0.02), share(until), number, number + 1 == len(times), number, _n(whole)))
    title = {"en": "a shortened replay", "it": "una replica accorciata"}[language]
    frame = ('<clipPath id="in"><rect width="%d" height="%d" rx="10"/></clipPath><g clip-path="url(#in)"><rect width="%d" height="%d" fill="#1d2126"/><rect width="%d" height="46" fill="#292e35"/>%s%s%s%s' % (
        wide, high, wide, high, wide, gear(34, 23, 14, 10, "#ff8a3d", "#292e35"), words("overgear", 58, 31, 22, "#f4f1ea", SANS_BOLD), words(title, wide - 22, 31, 20, "#98a2ad", SANS, "end"),
        '<path d="M0 %d.5H%d" stroke="#3b424b"/>' % (screen, wide) if language == "en" else ""))
    style = "".join(rules) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(wide, high, {"en": "A shortened replay of an install by overgear", "it": "Ripresa accorciata di un'installazione fatta da overgear"}[language],
               "<defs>%s</defs>%s%s</g>" % ("".join(glyphs.values()), frame, "".join(lines)), style)


# ---------------------------------------------------------------- how it works, as a section of the mine

SECTION = {"en": {"alt": "How it works: a name goes to overgear, a file goes to the launcher, the launcher starts an engine, and your programs speak to it at /v1",
                  "above": ("a name", "a file", "/v1"),
                  "layers": (("overgear", ("finds the file, then changes one thing at a time", "and keeps what measures faster and passes the checks")),
                             ("the launcher and its web page", ("reads what the file is, measures every engine", "that can run it here, starts the fastest")),
                             ("the engines", ("llama.cpp, Strata, ComfyUI, stable-diffusion.cpp,", "patched and compiled on your PC")),
                             ("the memory", ("a model larger than the card goes on into the RAM,", "and from there to the NVMe disk")))},
           "it": {"alt": "Come funziona: un nome va a overgear, un file va al launcher, il launcher avvia un motore, e i tuoi programmi gli parlano su /v1",
                  "above": ("un nome", "un file", "/v1"),
                  "layers": (("overgear", ("trova il file, poi cambia una cosa alla volta", "e tiene ciò che è più veloce e supera i controlli")),
                             ("il launcher e la sua pagina web", ("legge che cos'è il file, misura ogni motore", "che lo può eseguire qui, avvia il più veloce")),
                             ("i motori", ("llama.cpp, Strata, ComfyUI, stable-diffusion.cpp,", "con le patch, compilati sul tuo PC")),
                             ("la memoria", ("un modello più grande della scheda prosegue", "nella RAM, e da lì sul disco NVMe")))}}


def section(t: dict, language: str) -> str:
    says, wide, ground, deep = SECTION[language], 760, 62, 112
    high = ground + deep * 4
    shafts = (506, 604, 702)
    parts = ['<defs>%s<linearGradient id="fade"><stop offset=".56" stop-color="#000"/><stop offset=".68" stop-color="#fff"/></linearGradient><mask id="right"><rect width="%d" height="%d" fill="url(#fade)"/></mask></defs>' % (_grains(t), wide, high)]
    grain = []
    for number, (colour, pattern) in enumerate(zip((*t["rock"], t["deep"]), ("sand", "shale", "lime", None))):
        top = ground + deep * number
        edge = _edge(top, 3 * number, wide) if number else "0 %d L%d %d" % (top, wide, top)
        parts.append('<path fill="%s" d="M%sL%d %dL0 %dZ"/>' % (colour, edge, wide, high, high))
        below = _edge(top + deep, 3 * number + 3, wide).split("L")
        if pattern:
            grain.append('<path fill="url(#%s)" d="M%sL%sZ"/>' % (pattern, edge, "L".join(below[::-1])))
    parts.append('<g mask="url(#right)">%s</g>' % "".join(grain))
    for number, (title, lines) in enumerate(says["layers"]):
        top = ground + deep * number + (8 if number else 0)
        parts.append(words(title, 24, top + 36, 25, t["word"] if number < 2 else t["word2"], SANS_BOLD))
        parts += [words(line, 24, top + 62 + 23 * at, 19, t["label"]) for at, line in enumerate(lines)]
    return svg(wide, high, says["alt"], "".join(parts) + _shafts(t, says["above"], shafts, ground, deep, high))


def _shafts(t: dict, names: tuple, shafts: tuple, ground: int, deep: int, high: int) -> str:
    """The three ways between the surface and what is below it: lit shafts, with a station in each layer that they serve and an arrow where they lead."""
    name, file, calls = shafts
    lit, dark = t["word2"], "#0b0d10"
    middle = lambda layer: ground + deep * layer + deep // 2 + 4
    parts = []

    def way(points: str, colour: str) -> None:
        parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="20" stroke-linejoin="miter"/><path d="%s" fill="none" stroke="%s" stroke-width="3"/>' % (points, dark, points, colour))

    way("M%d %dV%d" % (calls, ground, middle(3) + 22), t["word"])
    way("M%d %dV%dH%d" % (file, ground, middle(1), calls), lit)
    way("M%d %dV%dH%d" % (name, ground, middle(0), file), lit)
    tip = lambda x, y, turn, colour: '<path transform="translate(%d %d) rotate(%d)" d="M-9 -8L7 0L-9 8Z" fill="%s"/>' % (x, y, turn, colour)
    parts += [tip(name, ground + 18, 90, lit), tip(file, ground + 18, 90, lit), tip(file - 22, middle(0), 0, lit), tip(calls - 30, middle(1), 0, lit), tip(calls, ground + 16, -90, t["word"])]
    parts += ['<g transform="translate(%d %d)"><rect x="-17" y="-17" width="34" height="34" fill="%s"/>%s</g>' % (x, y, dark, mark) for x, y, mark in (
        (name, middle(0), gear(0, 0, 14, 10, t["fire"], dark)), (calls, middle(1), gem(0, 0, 13)), (calls, middle(2), '<circle r="6" fill="%s"/>' % t["word"]), (calls, middle(3), '<circle r="6" fill="%s"/>' % t["word"]))]
    parts += [words(text, x, ground - 18, 23, t["ink"], SANS_BOLD, "middle") for text, x in zip(names, shafts)]
    return "".join(parts)


# ---------------------------------------------------------------- the plates

PLATES = {"linux": ("Linux", None), "card": ("AMD Radeon", "ROCm and Vulkan"), "python": ("Python", "standard library only"), "licence": ("source available", "noncommercial use"), "tested": ("tested on", "RX 7900 XTX")}


def plate(first: str, second: str | None) -> str:
    """A small sign of two fields, the same on a white and on a black page."""
    size, high, room = 13, 24, 8
    one, two = width(first, size, SANS_BOLD) + 2 * room, width(second, size, SANS) + 2 * room if second else 0
    body = '<clipPath id="in"><rect width="%s" height="%d" rx="4"/></clipPath><g clip-path="url(#in)"><rect width="%s" height="%d" fill="#353b43"/>%s</g>%s%s' % (
        _n(one + two), high, _n(one + two), high, '<rect x="%s" width="%s" height="%d" fill="#b8440c"/>' % (_n(one), _n(two), high) if second else "",
        words(first, room, 16.7, size, "#f4f1ea", SANS_BOLD), words(second, one + room, 16.7, size, "#ffffff", SANS) if second else "")
    return svg(one + two, high, " ".join(filter(None, (first, second))), body)


if __name__ == "__main__":
    for theme in THEMES:
        write("banner-%s.svg" % theme["name"], banner(theme))
        for language, mark in (("en", ""), ("it", "-it")):
            write("speeds%s-%s.svg" % (mark, theme["name"]), chart(theme, language))
            write("section%s-%s.svg" % (mark, theme["name"]), section(theme, language))
    write("replay.svg", replay("en"))
    write("replay-it.svg", replay("it"))
    for name, (first, second) in PLATES.items():
        write("plate-%s.svg" % name, plate(first, second))
