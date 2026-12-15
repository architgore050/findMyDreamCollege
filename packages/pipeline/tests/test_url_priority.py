"""The shared registry-driven URL priority (frontier claim order + BFS order)."""

from __future__ import annotations

from fmd.adapters.links import url_priority, url_priority_band
from fmd.config.models import UrlPriorityConfig


def _config(**overrides) -> UrlPriorityConfig:
    values = {
        "high_weight": 20,
        "low_weight": -20,
        "high_tokens": ["admission", "seat", "fee"],
        "low_tokens": ["hostel", "grievance"],
    }
    values.update(overrides)
    return UrlPriorityConfig(**values)


def test_config_weights_are_respected() -> None:
    config = _config(high_weight=7, low_weight=-3)
    assert url_priority("https://college.ac.in/admission/seat-matrix.pdf", config) == 7
    assert url_priority("https://college.ac.in/hostel-rules.pdf", config) == -3
    assert url_priority("https://college.ac.in/about-us", config) == 0


def test_each_band_contributes_at_most_once() -> None:
    config = _config()
    # Two high tokens still score one high band.
    assert url_priority("https://college.ac.in/admission/seat-intake", config) == 20


def test_mixed_signal_sums_to_neutral() -> None:
    config = _config()
    assert url_priority("https://college.ac.in/hostel-fee-structure.pdf", config) == 0
    assert url_priority_band(url_priority("https://college.ac.in/hostel-fee.pdf", config)) == (
        "neutral"
    )


def test_tokens_match_case_and_separator_insensitively() -> None:
    config = _config(high_tokens=["medical-lab"], low_tokens=["anti-ragging"])
    assert url_priority("https://college.ac.in/MEDICAL_LAB/notice.pdf", config) == 20
    assert url_priority("https://college.ac.in/anti_ragging/committee", config) == -20


def test_tokens_match_whole_words_only() -> None:
    config = _config(high_tokens=["fee", "mlt"])
    assert url_priority("https://college.ac.in/fee-structure.pdf", config) == 20
    assert url_priority("https://college.ac.in/mlt/course.pdf", config) == 20
    # Variants are registry data, never guessed in code.
    assert url_priority("https://college.ac.in/fees/structure.pdf", config) == 0
    assert url_priority("https://college.ac.in/courses/bmlt.pdf", config) == 0
    # "fee" inside "feedback" is not a fee document.
    assert url_priority("https://college.ac.in/feedback-form", config) == 0


def test_only_the_path_is_scored() -> None:
    config = _config()
    # The token in the host or query is not a path signal.
    assert url_priority("https://hostel.example.ac.in/page?next=grievance", config) == 0
    assert url_priority("https://college.ac.in/page?next=hostel", config) == 0


def test_malformed_url_has_no_signal() -> None:
    config = _config()
    assert url_priority("http://[::1/files/seat.pdf", config) == 0


def test_bands_are_signed() -> None:
    assert url_priority_band(20) == "high"
    assert url_priority_band(0) == "neutral"
    assert url_priority_band(-20) == "low"


def test_registry_block_drives_the_default(registry) -> None:
    """config/sources.yaml is the real input for the shared score."""
    block = registry.sources.url_priority
    assert block.high_tokens and block.low_tokens
    assert block.high_weight > 0 > block.low_weight
    assert url_priority("https://college.ac.in/admissions/seat-matrix.pdf", block) > 0
    assert url_priority("https://college.ac.in/hostel/pay-matrix.pdf", block) < 0
