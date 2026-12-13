"""Bounded gap-fill: close UNKNOWN fields by finding their missing source.

The stage never writes a claim value. It either queues a candidate URL on the
crawl frontier or emits a targeted re-extraction request for a document we
already hold; the normal extract -> validate -> claim path does the rest.
"""

from fmd.gapfill.config import (
    GapfillBudgets,
    GapfillConfig,
    GapfillConfigError,
    GapfillPolicy,
    load_gapfill_config,
)
from fmd.gapfill.types import (
    AgentDecision,
    Gap,
    GapfillUnavailable,
    GapResult,
    GapState,
    ReextractionRequest,
)

__all__ = [
    "AgentDecision",
    "Gap",
    "GapResult",
    "GapState",
    "GapfillBudgets",
    "GapfillConfig",
    "GapfillConfigError",
    "GapfillPolicy",
    "GapfillUnavailable",
    "ReextractionRequest",
    "load_gapfill_config",
]
