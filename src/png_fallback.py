"""Tiny standard-library PNG line plot, used only if matplotlib is missing.

Part of a toy illustration on synthetic data. It draws a grayscale line
chart with a 5x7 bitmap font (text is shown in capitals) and writes a PNG
file with zlib. It exists so the demo always produces a figure.
"""

import struct
import zlib

# 5x7 glyphs. Each glyph is 7 rows, each row two hex digits (5 bits used).
FONT = {
    " ": "00000000000000", "A": "0E11111F111111", "B": "1E11111E11111E",
    "C": "0E111010101 10E".replace(" ", ""), "D": "1C121111111 21C".replace(" ", ""),
    "E": "1F10101E10101F", "F": "1F10101E101010", "G": "0E111017111 10F".replace(" ", ""),
    "H": "1111111F111111", "I": "0E04040404040E", "J": "0702020202120C",
    "K": "11121418141211", "L": "1010101010101F", "M": "111B1515111111",
    "N": "11111915131111", "O": "0E11111111110E", "P": "1E11111E101010",
    "Q": "0E11111115120D", "R": "1E11111E141211", "S": "0F10100E01011E",
    "T": "1F040404040404", "U": "1111111111110E", "V": "11111111110A04",
    "W": "1111111515150A", "X": "11110A040A1111", "Y": "11110A04040404",
    "Z": "1F01020408101F", "0": "0E111315191 10E".replace(" ", ""),
    "1": "040C040404040E", "2": "0E110102040 81F".replace(" ", ""),
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C", ".": "00000000000C0C", ",": "000000000C0408",
    "(": "02040808080402", ")": "08040202020408", "-": "0000001F000000",
    "=": "00001F001F0000", "/": "00010204081000", ":": "000C0C000C0C00",
}


class Canvas:
    """Grayscale pixel buffer, 0 is black and 255 is white."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def put(self, x, y, v):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def block(self, x, y, size, v):
        for dy in range(size):
            for dx in range(size):
                self.put(x + dx, y + dy, v)

    def line(self, x0, y0, x1, y1, v=0, width=2, dash=0):
        """Bresenham line. dash > 0 alternates dash pixels on and off."""
        x0, y0 = int(round(x0)), int(round(y0))
        x1, y1 = int(round(x1)), int(round(y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        step = 0
        while True:
            if dash == 0 or (step // dash) % 2 == 0:
                self.block(x0 - width // 2, y0 - width // 2, width, v)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1

    def text(self, x, y, s, scale=2, v=0, vertical=False):
        """Draw text with the 5x7 font. Vertical text reads bottom to top."""
        for i, ch in enumerate(s.upper()):
            glyph = FONT.get(ch, FONT[" "])
            for row in range(7):
                bits = int(glyph[2 * row:2 * row + 2], 16)
                for col in range(5):
                    if bits & (1 << (4 - col)):
                        g = i * 6 + col
                        if vertical:
                            self.block(x + row * scale, y - (g + 1) * scale, scale, v)
                        else:
                            self.block(x + g * scale, y + row * scale, scale, v)

    def save_png(self, path):
        """Write an 8-bit grayscale PNG using only struct and zlib."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            body = tag + data
            crc = zlib.crc32(body) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                    + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _marker(c, x, y, kind, v):
    """Filled square for 'o', hollow square for 's', cross for anything else."""
    x, y = int(round(x)), int(round(y))
    if kind == "o":
        c.block(x - 4, y - 4, 9, v)
    elif kind == "s":
        for d in range(-5, 6):
            c.block(x + d, y - 5, 2, v)
            c.block(x + d, y + 4, 2, v)
            c.block(x - 5, y + d, 2, v)
            c.block(x + 4, y + d, 2, v)
    else:
        c.line(x - 5, y - 5, x + 5, y + 5, v, 2)
        c.line(x - 5, y + 5, x + 5, y - 5, v, 2)


def line_plot(path, xs, series, title, xlabel, ylabel, ylim):
    """Draw a 900x600 line chart.

    series is a list of (label, ys, gray level, dashed flag, marker kind).
    """
    w, h = 900, 600
    c = Canvas(w, h)
    left, right, top, bottom = 120, 860, 60, 410
    x0, x1 = min(xs), max(xs)
    y0, y1 = ylim

    def px(x):
        return left + (x - x0) / (x1 - x0) * (right - left)

    def py(y):
        return bottom - (y - y0) / (y1 - y0) * (bottom - top)

    c.line(left, bottom, right, bottom, 0, 2)
    c.line(left, bottom, left, top, 0, 2)
    for x in xs:
        c.line(px(x), bottom, px(x), bottom + 6, 0, 2)
        lab = "%.1f" % x
        c.text(int(px(x)) - len(lab) * 6, bottom + 12, lab)
    for k in range(6):
        y = y0 + k * (y1 - y0) / 5.0
        c.line(left - 6, py(y), left, py(y), 0, 2)
        lab = "%.1f" % y
        c.text(left - 14 - len(lab) * 12, int(py(y)) - 7, lab)
    c.text(w // 2 - len(title) * 6, 20, title)
    c.text((left + right) // 2 - len(xlabel) * 6, bottom + 36, xlabel)
    c.text(40, (top + bottom) // 2 + len(ylabel) * 6, ylabel, vertical=True)
    for label, ys, gray, dashed, marker in series:
        pts = [(px(x), py(y)) for x, y in zip(xs, ys)]
        for (ax0, ay0), (ax1, ay1) in zip(pts, pts[1:]):
            c.line(ax0, ay0, ax1, ay1, gray, 2, 8 if dashed else 0)
        for qx, qy in pts:
            _marker(c, qx, qy, marker, gray)
    for i, (label, ys, gray, dashed, marker) in enumerate(series):
        lx = 60 + (i % 2) * 420
        ly = 480 + (i // 2) * 34
        c.line(lx, ly + 7, lx + 40, ly + 7, gray, 2, 8 if dashed else 0)
        _marker(c, lx + 20, ly + 7, marker, gray)
        c.text(lx + 52, ly, label)
    c.save_png(path)
