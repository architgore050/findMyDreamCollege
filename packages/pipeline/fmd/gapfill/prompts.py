"""Versioned prompts for the gap-fill planner (files, never inline strings)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_VERSION_RE = re.compile(r"^(v\d+)\.md$")


class GapfillPromptNotFound(LookupError):
    pass


@dataclass(frozen=True)
class GapfillPrompt:
    name: str
    version: str
    text: str
    path: Path

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"


def prompt_versions(name: str) -> list[str]:
    directory = PROMPTS_DIR / name
    if not directory.is_dir():
        return []
    versions = [
        match.group(1) for path in directory.iterdir() if (match := _VERSION_RE.match(path.name))
    ]
    return sorted(versions, key=lambda version: int(version[1:]))


def load_prompt(name: str = "gapfill", version: str | None = None) -> GapfillPrompt:
    versions = prompt_versions(name)
    if not versions:
        raise GapfillPromptNotFound(
            f"no gap-fill prompts for {name!r} under {PROMPTS_DIR}; "
            f"expected {PROMPTS_DIR / name}/<version>.md"
        )
    chosen = version or versions[-1]
    if chosen not in versions:
        raise GapfillPromptNotFound(
            f"gap-fill prompt {name!r} has no version {chosen!r}; available: {', '.join(versions)}"
        )
    path = PROMPTS_DIR / name / f"{chosen}.md"
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise GapfillPromptNotFound(f"prompt file {path} is empty")
    return GapfillPrompt(name=name, version=chosen, text=text, path=path)


__all__ = ["GapfillPrompt", "GapfillPromptNotFound", "load_prompt", "prompt_versions"]
