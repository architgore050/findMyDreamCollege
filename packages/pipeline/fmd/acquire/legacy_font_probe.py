"""Pre-OCR legacy-font probe: a font/encoding check on the PDF text layer.

Why this exists. A legacy-font Indic PDF (Kruti Dev, DevLys, Chanakya, Nudi,
...) typesets Devanagari glyphs through an 8-bit custom encoding: the text
layer extracts as Latin mojibake and carries no Devanagari codepoints. The
tiers route such a document to OCR (``legacy_font_indic``) because OCR reads
the *rendered* glyphs. When OCR cannot decode it either, the document is
parked ``legacy_font_undecodable`` - but only after every page was converted,
which is exactly what this probe avoids: the same verdict is decided from the
text layer's fonts before the expensive conversion starts.

What is measured (all cheap pdfium calls, no OCR, no model):

* the text layer's characters, their Devanagari count and the existing
  legacy-font fingerprint (:func:`fmd.acquire.legacy_font.legacy_indic_evidence`);
* the fonts that render those characters (``FPDFText_GetFontInfo`` per char);
* per font, the embedded font program's ``cmap`` and ``OS/2`` tables: which
  characters the font actually maps, and which Unicode ranges it declares.

A font is **legacy** only with positive encoding evidence:

* ``ascii_only_unicode_cmap_without_unicode_ranges``: it has a Unicode cmap
  but maps nothing above U+00FF *and* its OS/2 table declares no Unicode range
  at all - a font that claims Unicode while knowing only the 8-bit Latin codes
  is a legacy font wearing a Unicode cmap (Kruti Dev is exactly this);
* ``legacy_font_family``: its family name matches the registry's known legacy
  families (a Type1 legacy font has no cmap to inspect at all).

A font is **unicode** when its cmap maps codes above U+00FF or Indic
codepoints, or when it is a non-embedded standard font. Everything else is
**neutral**: no proof either way. A missing cmap alone is NOT proof - embedded
subset fonts routinely strip it - so it never parks a document.

The verdict is conservative by construction: ``legacy_font_only`` requires the
fingerprint at or above ``legacy_font_probe_min_score`` (double the routing
floor: parking is not routing), the legacy-font share of measured characters at
or above ``legacy_font_probe_min_legacy_share``, less than
``legacy_font_probe_min_unicode_share`` of them rendered by Unicode fonts, no
Devanagari/Indic text, and at least one font with positive legacy evidence.
Anything less converts (``mixed`` or ``unicode_text_layer``) and the verdict is
recorded on the parse. The probe never drops a document: ``legacy_font_only``
parks it with the same ``legacy_font_undecodable`` reason the post-OCR path
uses.
"""

from __future__ import annotations

import ctypes
import io
import struct
from dataclasses import dataclass
from typing import Any

#: Verdicts. ``legacy_font_only`` is the only one that parks.
LEGACY_FONT_ONLY = "legacy_font_only"
MIXED = "mixed"
UNICODE_TEXT_LAYER = "unicode_text_layer"
NO_TEXT_LAYER = "no_text_layer"

#: Font classes.
LEGACY = "legacy"
UNICODE = "unicode"
NEUTRAL = "neutral"

#: Indic codepoint ranges the probe treats as real Unicode Indic text
#: (Devanagari .. Malayalam), matching what the tiers' Indic self-check reads.
_INDIC_RANGES = ((0x0900, 0x0D7F),)

#: Every Nth character is attributed to its font for the tally: a font name
#: call per char is cheap, but a 1,000-page scan does not need per-glyph
#: precision to classify its fonts.
_CHAR_STRIDE = 4

#: Sanity cap on how much of a huge font program is parsed (tables are
#: addressed, not scanned, so this only bounds a malformed file).
_MAX_FONT_PROGRAM = 32 * 1024 * 1024


@dataclass(frozen=True)
class FontCmapRecord:
    """One ``cmap`` encoding record: platform, encoding and subtable format."""

    platform: int
    encoding: int
    format: int

    @property
    def is_unicode(self) -> bool:
        return self.platform == 0 or (self.platform == 3 and self.encoding in (1, 10))

    @property
    def is_standard_latin(self) -> bool:
        # Mac Roman / Windows symbol are decodable 8-bit Latin encodings, not
        # evidence of an Indic legacy encoding.
        return (self.platform, self.encoding) in {(1, 0), (3, 0)}


@dataclass(frozen=True)
class FontFacts:
    """What the probe measured about one font used by the text layer."""

    name: str
    family: str
    embedded: bool
    cmap_records: tuple[FontCmapRecord, ...]
    #: Distinct codepoints mapped by the font's Unicode cmap subtables.
    unicode_codes: int
    #: Highest codepoint mapped by a Unicode cmap (0 when none).
    unicode_max: int
    #: Codepoints in the Indic ranges mapped by a Unicode cmap.
    indic_codes: int
    #: Number of Unicode ranges declared in OS/2 (0 when absent/undeclared).
    os2_unicode_ranges: int
    #: OS/2 declares at least one Indic range (Devanagari..Malayalam).
    os2_indic: bool


@dataclass(frozen=True)
class FontVerdict:
    """The probe's classification of one font, with the reason it decided."""

    name: str
    font_class: str
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "class": self.font_class, "reason": self.reason}


@dataclass(frozen=True)
class LegacyFontProbe:
    """The measured verdict for one document (recorded, never guessed)."""

    verdict: str
    pages: int
    text_chars: int
    devanagari_chars: int
    legacy_score: int
    legacy_char_share: float
    fonts: tuple[FontVerdict, ...]
    detail: str
    #: 1-based pages a pre-OCR decode sample would read: spread evenly over the
    #: pages that carry text. Empty when the sample is disabled or the layer
    #: has no text.
    sample_pages: tuple[int, ...] = ()

    @property
    def parks(self) -> bool:
        return self.verdict == LEGACY_FONT_ONLY

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "pages": self.pages,
            "text_chars": self.text_chars,
            "devanagari_chars": self.devanagari_chars,
            "legacy_score": self.legacy_score,
            "legacy_char_share": round(self.legacy_char_share, 3),
            "fonts": [font.as_dict() for font in self.fonts],
            "detail": self.detail,
            "sample_pages": list(self.sample_pages),
        }

    def summary(self) -> str:
        legacy = [font.name for font in self.fonts if font.font_class == LEGACY]
        return (
            f"verdict={self.verdict} pages={self.pages} chars={self.text_chars} "
            f"devanagari={self.devanagari_chars} legacy_score={self.legacy_score} "
            f"legacy_share={self.legacy_char_share:.2f} legacy_fonts={legacy or 'none'}"
        )


# --------------------------------------------------------------------- sfnt


def _sfnt_tables(data: bytes) -> dict[str, bytes]:
    """Table directory of a TrueType/OpenType font program (empty otherwise)."""
    offset = 0
    if data[:4] == b"ttcf" and len(data) >= 16:
        offset = struct.unpack(">I", data[12:16])[0]
    if data[offset : offset + 4] not in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"typ1"):
        return {}
    if len(data) < offset + 12:
        return {}
    num_tables = struct.unpack(">H", data[offset + 4 : offset + 6])[0]
    tables: dict[str, bytes] = {}
    for index in range(num_tables):
        record = offset + 12 + 16 * index
        if record + 16 > len(data):
            break
        tag = data[record : record + 4].decode("latin-1")
        table_offset, length = struct.unpack(">II", data[record + 8 : record + 16])
        tables[tag] = data[table_offset : table_offset + length]
    return tables


def _cmap_records(cmap: bytes) -> list[tuple[FontCmapRecord, int]]:
    """``(record, subtable offset)`` for every encoding record in ``cmap``."""
    if len(cmap) < 4:
        return []
    count = struct.unpack(">H", cmap[2:4])[0]
    records: list[tuple[FontCmapRecord, int]] = []
    for index in range(count):
        start = 4 + 8 * index
        if start + 8 > len(cmap):
            break
        platform, encoding, offset = struct.unpack(">HHI", cmap[start : start + 8])
        if offset + 2 > len(cmap):
            continue
        fmt = struct.unpack(">H", cmap[offset : offset + 2])[0]
        records.append((FontCmapRecord(platform, encoding, fmt), offset))
    return records


def _cmap_codes(cmap: bytes, offset: int, fmt: int, *, limit: int = 4096) -> set[int]:
    """Codepoints mapped by one cmap subtable (bounded; formats 0/4/6/12)."""
    codes: set[int] = set()
    try:
        if fmt == 0:
            glyphs = cmap[offset + 6 : offset + 6 + 256]
            return {code for code, glyph in enumerate(glyphs) if glyph}
        if fmt == 4:
            seg_x2 = struct.unpack(">H", cmap[offset + 6 : offset + 8])[0]
            segments = seg_x2 // 2
            ends = struct.unpack(f">{segments}H", cmap[offset + 14 : offset + 14 + seg_x2])
            starts_offset = offset + 16 + seg_x2
            starts = struct.unpack(f">{segments}H", cmap[starts_offset : starts_offset + seg_x2])
            for start, end in zip(starts, ends, strict=False):
                if start == 0xFFFF:
                    continue
                for code in range(start, min(end, start + limit) + 1):
                    codes.add(code)
                    if len(codes) >= limit:
                        return codes
        elif fmt == 6:
            first, count = struct.unpack(">HH", cmap[offset + 6 : offset + 10])
            codes = set(range(first, first + min(count, limit)))
        elif fmt == 12:
            groups = struct.unpack(">I", cmap[offset + 12 : offset + 16])[0]
            for index in range(min(groups, limit)):
                start, end, _glyph = struct.unpack(
                    ">III", cmap[offset + 16 + 12 * index : offset + 28 + 12 * index]
                )
                for code in range(start, min(end, start + limit) + 1):
                    codes.add(code)
                    if len(codes) >= limit:
                        return codes
    except (struct.error, IndexError):
        # A malformed table maps what it mapped so far: the verdict stays
        # conservative (fewer codes = less Unicode evidence, never more).
        return codes
    return codes


def _os2_ranges(os2: bytes) -> tuple[int, bool]:
    """``(declared Unicode ranges, declares Indic)`` from an OS/2 table."""
    if len(os2) < 58:
        return 0, False
    bits = struct.unpack(">IIII", os2[42:58])
    declared = sum(bin(word).count("1") for word in bits)
    # Unicode range bits 16..24 are Devanagari..Malayalam (pdfium/OpenType order).
    indic = any(bits[bit // 32] & (1 << (bit % 32)) for bit in range(16, 25))
    return declared, indic


def font_facts(name: str, family: str, embedded: bool, program: bytes) -> FontFacts:
    """Measure one font program (pure: bytes in, facts out)."""
    tables = _sfnt_tables(program)
    cmap = tables.get("cmap")
    records: list[FontCmapRecord] = []
    unicode_codes: set[int] = set()
    for record, offset in _cmap_records(cmap) if cmap else ():
        records.append(record)
        if record.is_unicode:
            unicode_codes |= _cmap_codes(cmap, offset, record.format)
    os2_ranges, os2_indic = _os2_ranges(tables.get("OS/2", b""))
    indic = sum(
        1 for code in unicode_codes if any(low <= code <= high for low, high in _INDIC_RANGES)
    )
    return FontFacts(
        name=name,
        family=family,
        embedded=embedded,
        cmap_records=tuple(records),
        unicode_codes=len(unicode_codes),
        unicode_max=max(unicode_codes) if unicode_codes else 0,
        indic_codes=indic,
        os2_unicode_ranges=os2_ranges,
        os2_indic=os2_indic,
    )


def classify_font(facts: FontFacts, *, legacy_families: tuple[str, ...]) -> FontVerdict:
    """Classify one font with positive evidence only (see the module docstring)."""
    name = facts.name or facts.family
    lowered = f"{facts.name} {facts.family}".lower()
    for family in legacy_families:
        if family and family in lowered:
            return FontVerdict(name, LEGACY, "legacy_font_family")
    if facts.indic_codes:
        return FontVerdict(name, UNICODE, "maps_indic_codepoints")
    if facts.unicode_max > 0xFF:
        return FontVerdict(name, UNICODE, "maps_unicode_above_latin1")
    if facts.unicode_codes and facts.os2_unicode_ranges == 0:
        # (Only the 8-bit Latin codes got this far.) A font that claims Unicode
        # while declaring no Unicode range at all: a legacy font wearing a
        # Unicode cmap (Kruti Dev is exactly this). A font that declares Latin
        # or Indic ranges keeps its 8-bit subset honest - a subset, not evidence.
        return FontVerdict(name, LEGACY, "ascii_only_unicode_cmap_without_unicode_ranges")
    if facts.os2_indic:
        # It declares Indic Unicode ranges: an Indic-capable Unicode font even
        # when this embedded subset stripped its cmap (conservative: converts).
        return FontVerdict(name, UNICODE, "declares_indic_unicode_ranges")
    if not facts.embedded:
        return FontVerdict(name, UNICODE, "standard_non_embedded_font")
    if facts.cmap_records and all(record.is_standard_latin for record in facts.cmap_records):
        return FontVerdict(name, NEUTRAL, "standard_latin_encoding")
    return FontVerdict(name, NEUTRAL, None)


# --------------------------------------------------------------------- probe


def _font_program(font: Any) -> bytes:
    import pypdfium2.raw as raw

    out = ctypes.c_size_t()
    raw.FPDFFont_GetFontData(font.raw, None, 0, ctypes.byref(out))
    size = int(out.value)
    if not size or size > _MAX_FONT_PROGRAM:
        return b""
    buffer = (ctypes.c_ubyte * size)()
    if not raw.FPDFFont_GetFontData(font.raw, buffer, size, ctypes.byref(out)):
        return b""
    return bytes(buffer[: out.value])


def _strip_subset_prefix(name: str) -> str:
    """``ABCDEE+Calibri`` -> ``Calibri``: the tally and objects share a key."""
    prefix, sep, rest = name.partition("+")
    if sep and len(prefix) == 6 and prefix.isalnum() and prefix.upper() == prefix:
        return rest
    return name


def _font_name(font: Any) -> str:
    return _strip_subset_prefix(font.get_base_name() or "")


def _font_family(font: Any) -> str:
    return font.get_family_name() or ""


def _text_chars(text: str) -> int:
    return sum(1 for char in text if not char.isspace())


def select_sample_pages(page_chars: list[int], *, max_pages: int) -> tuple[int, ...]:
    """1-based pages to decode for the pre-OCR sample, spread over the text.

    Pages without text cannot be judged by a text sample, so only text-bearing
    pages are candidates. The picks are evenly spaced across the document
    (both ends included) instead of clustered on the densest pages: a sample
    must represent the document, and a decodable section anywhere in it has to
    be able to veto the park.
    """
    candidates = [index for index, chars in enumerate(page_chars) if chars > 0]
    if not candidates or max_pages <= 0:
        return ()
    if len(candidates) <= max_pages:
        return tuple(index + 1 for index in candidates)
    if max_pages == 1:
        # One page: the one carrying the most text, not an arbitrary edge.
        return (max(candidates, key=lambda index: page_chars[index]) + 1,)
    picks = [
        candidates[round(slot * (len(candidates) - 1) / (max_pages - 1))]
        for slot in range(max_pages)
    ]
    return tuple(dict.fromkeys(index + 1 for index in picks))


def slice_pdf_pages(data: bytes, pages: list[int]) -> bytes:
    """A PDF holding only ``pages`` (0-based), with their fonts and resources.

    Used to feed the pre-OCR sample to the ordinary OCR tier without touching
    the rest of the document: the pages are imported into a new pdfium
    document, so the sample is the same rendered glyphs the full conversion
    would see.
    """
    import pypdfium2 as pdfium  # lazy: the extract extra owns the PDF reader

    source = pdfium.PdfDocument(data)
    try:
        valid = [page for page in pages if 0 <= page < len(source)]
        if len(valid) != len(pages) or not valid:
            raise ValueError("the sample names a page that does not exist in the document")
        target = pdfium.PdfDocument.new()
        try:
            target.import_pages(source, pages=valid)
            buffer = io.BytesIO()
            target.save(buffer)
            return buffer.getvalue()
        finally:
            target.close()
    finally:
        source.close()


def probe_legacy_fonts(data: bytes, *, policy: Any) -> LegacyFontProbe:
    """Measure the text layer's fonts and decide whether to park before OCR.

    ``policy`` is an :class:`fmd.acquire.tiers.AcquirePolicy`; every threshold
    and the legacy family list come from the registry.
    """
    import pypdfium2 as pdfium  # lazy: the extract extra owns the PDF reader

    from fmd.acquire.legacy_font import legacy_indic_evidence

    measure = legacy_indic_evidence
    pdf = pdfium.PdfDocument(data)
    try:
        pages = len(pdf)
        texts: list[str] = []
        page_chars: list[int] = []
        font_class: dict[str, FontVerdict] = {}
        tally: dict[str, int] = {}
        for page_index in range(pages):
            page = pdf[page_index]
            try:
                textpage = page.get_textpage()
                try:
                    count = textpage.count_chars()
                    page_chars.append(count)
                    if count:
                        texts.append(textpage.get_text_range(0, count))
                    for index in range(0, count, _CHAR_STRIDE):
                        char = textpage.get_text_range(index, 1)
                        if not char or char.isspace():
                            continue
                        name = _strip_subset_prefix(_font_info_name(textpage.raw, index))
                        tally[name] = tally.get(name, 0) + 1
                finally:
                    textpage.close()
                for obj in page.get_objects():
                    if not isinstance(obj, pdfium.PdfTextObj):
                        continue
                    try:
                        font = obj.get_font()
                        try:
                            name = _font_name(font)
                            if name and name not in font_class:
                                font_class[name] = classify_font(
                                    font_facts(
                                        name,
                                        _font_family(font),
                                        bool(font.is_embedded),
                                        _font_program(font),
                                    ),
                                    legacy_families=policy.legacy_font_families,
                                )
                        finally:
                            font.close()
                    finally:
                        obj.close()
            finally:
                page.close()
    finally:
        pdf.close()

    text = "\n".join(texts)
    evidence = measure(text)
    devanagari = sum(1 for char in text if 0x0900 <= ord(char) <= 0x097F)
    legacy_names = {name for name, verdict in font_class.items() if verdict.font_class == LEGACY}
    legacy_chars = sum(count for name, count in tally.items() if name in legacy_names)
    unicode_chars = sum(
        count
        for name, count in tally.items()
        if font_class.get(name) is not None and font_class[name].font_class == UNICODE
    )
    measured_chars = legacy_chars + unicode_chars
    legacy_share = (legacy_chars / measured_chars) if measured_chars else 0.0
    unicode_share = (unicode_chars / measured_chars) if measured_chars else 0.0
    min_score = int(policy.legacy_indic_min_score)

    if not text.strip():
        verdict = NO_TEXT_LAYER
        detail = "no text layer: OCR is the only reader, nothing to probe"
    elif evidence.score < min_score:
        verdict = UNICODE_TEXT_LAYER
        detail = f"legacy fingerprint {evidence.score} below the floor {min_score}: converts"
    elif devanagari and legacy_names:
        verdict = MIXED
        detail = (
            f"mixed text layer: {devanagari} Devanagari codepoints plus legacy-font "
            f"fonts {sorted(legacy_names)}; converts and records the verdict"
        )
    elif devanagari:
        verdict = UNICODE_TEXT_LAYER
        detail = f"Unicode Devanagari text layer ({devanagari} codepoints): converts"
    elif not legacy_names:
        verdict = UNICODE_TEXT_LAYER
        detail = (
            f"legacy fingerprint {evidence.score} but no font carries legacy encoding "
            "evidence: the text layer's fonts are Unicode, converts"
        )
    elif (
        evidence.score >= policy.legacy_font_probe_min_score
        and legacy_share >= policy.legacy_font_probe_min_legacy_share
        and unicode_share < policy.legacy_font_probe_min_unicode_share
    ):
        verdict = LEGACY_FONT_ONLY
        detail = (
            f"legacy-font-only text layer: fingerprint {evidence.score} "
            f"(>= {policy.legacy_font_probe_min_score}), legacy-font share {legacy_share:.2f} "
            f"(>= {policy.legacy_font_probe_min_legacy_share}), "
            f"Unicode-font share {unicode_share:.2f} "
            f"(< {policy.legacy_font_probe_min_unicode_share}), no Devanagari; "
            f"fonts {sorted(legacy_names)}"
        )
    else:
        verdict = MIXED
        detail = (
            f"mixed text layer: fingerprint {evidence.score}, legacy-font share "
            f"{legacy_share:.2f}, Unicode-font share {unicode_share:.2f}; converts "
            "and records the verdict"
        )
    return LegacyFontProbe(
        verdict=verdict,
        pages=pages,
        text_chars=_text_chars(text),
        devanagari_chars=devanagari,
        legacy_score=evidence.score,
        legacy_char_share=legacy_share,
        fonts=tuple(font_class.values()),
        detail=detail,
        sample_pages=(
            select_sample_pages(page_chars, max_pages=int(policy.legacy_font_sample_pages))
            if policy.legacy_font_sample
            else ()
        ),
    )


def _font_info_name(raw_textpage: Any, index: int) -> str:
    """Font name pdfium reports for one character (``""`` when unknown).

    ``raw_textpage`` is the FPDF_TEXTPAGE handle (``textpage.raw``).
    """
    import pypdfium2.raw as raw

    length = raw.FPDFText_GetFontInfo(raw_textpage, index, None, 0, None)
    if length <= 0:
        return ""
    buffer = ctypes.create_string_buffer(length)
    flags = ctypes.c_int()
    raw.FPDFText_GetFontInfo(raw_textpage, index, buffer, length, ctypes.byref(flags))
    return buffer.value.decode("utf-8", "replace")


__all__ = [
    "LEGACY",
    "LEGACY_FONT_ONLY",
    "MIXED",
    "NEUTRAL",
    "NO_TEXT_LAYER",
    "UNICODE",
    "UNICODE_TEXT_LAYER",
    "FontCmapRecord",
    "FontFacts",
    "FontVerdict",
    "LegacyFontProbe",
    "classify_font",
    "font_facts",
    "probe_legacy_fonts",
    "select_sample_pages",
    "slice_pdf_pages",
]
