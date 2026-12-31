"use client";

import { useEffect, useState } from "react";

import { ApiFailurePanel } from "@/components/api-state";
import { CompareMatrix } from "@/components/compare-matrix";
import { apiCompare, isOk, type ApiResult } from "@/lib/api";
import type { ComparePayload } from "@/lib/types";
import { useStoredProfile } from "@/lib/use-profile";

/**
 * Compare runs in the browser so the stored profile can travel in the POST
 * body (CR-18): the server page never sees it, and compare scores through
 * the identical path as rankings instead of an empty-profile shortcut.
 */
export function ComparePanel({ ids, names }: { ids: number[]; names: Record<number, string> }) {
  const profile = useStoredProfile();
  const [result, setResult] = useState<ApiResult<ComparePayload> | null>(null);
  const idsKey = ids.join(",");

  useEffect(() => {
    if (profile === null || ids.length < 2) return;
    const controller = new AbortController();
    let cancelled = false;
    setResult(null);
    void apiCompare(ids, { signal: controller.signal }, profile).then((value) => {
      if (!cancelled) setResult(value);
    });
    return () => {
      cancelled = true;
      controller.abort();
    };
    // idsKey stands in for the ids array identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [profile, idsKey]);

  if (profile === null) {
    return <p className="text-xs text-stone-600">Reading the profile stored in this browser…</p>;
  }
  if (result === null) {
    return (
      <p role="status" className="text-xs text-stone-600">
        Computing the comparison…
      </p>
    );
  }
  if (!isOk(result)) {
    return <ApiFailurePanel result={result} />;
  }
  return (
    <>
      <CompareMatrix payload={result.data} names={names} />
      {(result.data.failures?.length ?? 0) > 0 ? (
        <p
          className="border border-amber-700 bg-amber-50 px-3 py-2 text-xs text-amber-950"
          role="alert"
        >
          {result.data.failed_total ?? result.data.failures?.length ?? 0} programme(s) could not be
          scored; they are excluded from the matrix and reported here, not silently dropped.
        </p>
      ) : null}
    </>
  );
}
