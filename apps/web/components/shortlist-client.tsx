"use client";

import { useEffect, useState } from "react";

import { ApiFailurePanel, EnvelopeStamp } from "@/components/api-state";
import { ProfileStorageNote } from "@/components/profile-storage-note";
import { ProfileSummary } from "@/components/profile-summary";
import { RankingsView } from "@/components/rankings-view";
import { apiRankings, type ApiResult } from "@/lib/api";
import { unknownProfileInputs } from "@/lib/profile-unknowns";
import { useStoredProfile } from "@/lib/use-profile";
import type { RankingsPayload } from "@/lib/types";

/**
 * `/shortlist` body. The profile is read from this browser's localStorage and
 * sent as a POST body; it is never placed in the URL. Ranking runs even for an
 * empty profile — the response is honest about which inputs were UNKNOWN.
 */
const RANKINGS_PAGE_SIZE = 25;

export function ShortlistClient() {
  const profile = useStoredProfile();
  const [result, setResult] = useState<ApiResult<RankingsPayload> | null>(null);
  const [offset, setOffset] = useState(0);

  useEffect(() => {
    if (profile === null) return;
    const controller = new AbortController();
    let cancelled = false;
    setResult(null);
    void apiRankings(
      profile,
      { signal: controller.signal },
      { limit: RANKINGS_PAGE_SIZE, offset },
    ).then((value) => {
      if (!cancelled) setResult(value);
    });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [profile, offset]);

  const unknownInputs = profile === null ? [] : unknownProfileInputs(profile);

  return (
    <div className="space-y-4">
      <ProfileStorageNote />
      <ProfileSummary profile={profile} />

      {profile === null ? (
        <p className="text-xs text-stone-600">Ranking will run once the stored profile is read.</p>
      ) : (
        <section
          className={`rounded border px-3 py-2 text-xs ${
            unknownInputs.length === 0
              ? "border-emerald-700 bg-emerald-50 text-emerald-950"
              : "border-amber-700 bg-amber-50 text-amber-950"
          }`}
          aria-labelledby="unknown-inputs-title"
        >
          <h2 id="unknown-inputs-title" className="text-xs font-bold">
            {unknownInputs.length === 0
              ? "Every ranking input is answered"
              : `Ranking anyway — ${unknownInputs.length} input${
                  unknownInputs.length === 1 ? " is" : "s are"
                } UNKNOWN`}
          </h2>
          {unknownInputs.length === 0 ? (
            <p className="mt-0.5">
              Each sub-score still carries its own interval and claim count. A filled profile does
              not make thin evidence thick.
            </p>
          ) : (
            <>
              <p className="mt-0.5">
                UNKNOWN is a value here, never 0 and never 50. These inputs widen the affected
                sub-score intervals instead of silently defaulting:
              </p>
              <ul className="num mt-1 flex flex-wrap gap-x-3 gap-y-1">
                {unknownInputs.map((input) => (
                  <li key={input.key} data-testid={`unknown-input-${input.key}`}>
                    {input.label}
                  </li>
                ))}
              </ul>
            </>
          )}
        </section>
      )}

      {result === null ? (
        profile === null ? null : (
          <p role="status" className="text-xs text-stone-600">
            Computing the ranked shortlist from the evidence currently stored…
          </p>
        )
      ) : result.state === "ok" ? (
        <>
          <EnvelopeStamp meta={result.meta} />
          <RankingsView payload={result.data} meta={result.meta} />
          {(result.data.failures?.length ?? 0) > 0 ? (
            <p
              className="border border-amber-700 bg-amber-50 px-3 py-2 text-xs text-amber-950"
              role="alert"
            >
              {result.data.failed_total ?? result.data.failures?.length} programme(s) could not be
              scored and are listed as failures by the API, not silently dropped.
            </p>
          ) : null}
          <nav aria-label="Rankings pagination" className="flex flex-wrap items-center gap-2">
            <button
              className="btn"
              disabled={offset === 0}
              onClick={() => setOffset((value) => Math.max(0, value - RANKINGS_PAGE_SIZE))}
              type="button"
            >
              ← Previous page
            </button>
            <button
              className="btn"
              disabled={(result.data.remaining ?? 0) === 0}
              onClick={() => setOffset((value) => value + RANKINGS_PAGE_SIZE)}
              type="button"
            >
              Next page →
            </button>
            <span className="num text-[11px] text-stone-600">
              {result.data.total} ranked in total
              {(result.data.remaining ?? 0) > 0 ? ` · ${result.data.remaining} more` : ""}
            </span>
          </nav>
        </>
      ) : (
        <ApiFailurePanel result={result} />
      )}
    </div>
  );
}
