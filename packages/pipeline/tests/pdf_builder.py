"""Build tiny PDFs by hand for the legacy-font probe tests.

No font files, no binary fixtures: the pages use the standard Type1 fonts
(Helvetica for a usable Unicode text layer) and a custom Type1 name for the
legacy page, so the probe reads exactly the metadata the test controls.
"""

from __future__ import annotations

from dataclasses import dataclass


def _pdf_bytes(objects: list[bytes]) -> bytes:
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


@dataclass
class Page:
    base_font: str
    text: bytes
    font_extra: bytes = b""


def _content(font_resource: str, text: bytes, font_size: int = 12) -> bytes:
    return (
        b"BT /" + font_resource.encode() + b" " + str(font_size).encode() + b" Tf "
        b"72 720 Td (" + text + b") Tj ET"
    )


def build_pdf(pages: list[Page]) -> bytes:
    """A PDF with one page per entry; each page draws one text run.

    ``text`` is the raw content-stream string body (escape parentheses and
    non-ASCII bytes with octal escapes yourself).
    """
    objects: list[bytes] = []
    page_ids: list[int] = []
    # 1 catalog, 2 pages tree; fonts and content follow.
    next_id = 3
    font_objects: dict[str, int] = {}
    for page in pages:
        font_id = font_objects.get(page.base_font)
        if font_id is None:
            font_id = next_id
            next_id += 1
            font_objects[page.base_font] = font_id
            objects.append(
                (
                    font_id,
                    b"<< /Type /Font /Subtype /Type1 /BaseFont /"
                    + page.base_font.encode()
                    + b" /Encoding /WinAnsiEncoding "
                    + page.font_extra
                    + b">>",
                )
            )
        content_id = next_id
        next_id += 1
        stream = _content("F1", page.text)
        objects.append(
            (
                content_id,
                b"<< /Length "
                + str(len(stream)).encode()
                + b" >>\nstream\n"
                + stream
                + b"\nendstream",
            )
        )
        page_id = next_id
        next_id += 1
        page_ids.append(page_id)
        objects.append(
            (
                page_id,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 "
                + str(font_id).encode()
                + b" 0 R >> >> /Contents "
                + str(content_id).encode()
                + b" 0 R >>",
            )
        )
    kids = b" ".join(str(pid).encode() + b" 0 R" for pid in page_ids)
    objects.insert(
        0,
        (
            2,
            b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(page_ids)).encode() + b" >>",
        ),
    )
    objects.insert(0, (1, b"<< /Type /Catalog /Pages 2 0 R >>"))
    objects.sort(key=lambda item: item[0])
    return _pdf_bytes([body for _id, body in objects])


__all__ = ["build_pdf"]
