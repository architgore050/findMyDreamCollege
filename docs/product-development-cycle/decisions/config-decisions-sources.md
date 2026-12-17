# Config decisions — sources, plan, weights, countries, exams

| | |
|---|---|
| Date | 2026-12-13 |
| Branch | `v1/config-decisions-sources` |
| Base | `origin/main` @ `6d535c4` |
| Scope | `config/sources.yaml`, `config/plan.yaml`, `config/weights.yaml`, `config/countries.yaml`, `config/exams.yaml` |
| Out of scope (untouched) | `models.yaml`, `predicates.yaml`, `pipeline.yaml`, `acquire.yaml`, `gapfill.yaml` |

## Method

Every value was treated as a claim, not a fact, and judged against three questions:
what does the code do with it, what breaks at too low / too high / absent, and what
evidence (not a round number) supports the value. Each row gets one verdict:

- **KEEP** — independently justified; say why it is already right.
- **CHANGE** — replace with a stated value.
- **DISABLE / KEEP DISABLED** — a source that cannot run or must not run.
- **VERIFY** — cannot be settled offline; name the measurement.

Evidence classes used below, strongest first: the product brief
(`04-phase-3-implementation-brief.md`), the India adapter spec
(`06-india-adapter-spec.md`), a measurement in this repository (DB counts, run
events, `05-gaps`), a cross-module code check, and finally a documented
convention. "The comment says so" is never evidence on its own.

### Measured facts used

From the live DB (`postgresql://fmd:fmd@127.0.0.1:5433/fmd`, read-only) on 2026-12-13:

- `documents` = **457** (200 from `institution_sites`, 84 Rajasthan counselling, 69 state councils, 51 NABH, 27 health universities, 12 NCAHP, 5 UGC, …).
- `institution_domains` = **1 204** (1 185 `planned`, 19 `queued`), all from the UGC inventory except one manual row; **0** have `last_crawled_at` or `caps_version` stamped.
- `crawl_frontier` = **472** rows: 456 `done`, 11 `failed`, 4 `queued`, 1 `quarantined`; 199 `done` institution-site URLs.
- Plan outcomes: `entity_undetected` 94, `family_undetected` 68, `not_mlt_relevant` 3, `no_mlt_programme` 0; 128 `linked`.
- Claims: 361 extractions; the value-bearing predicates are sparse (e.g. `seats.intake` 9, `accreditation.naac_grade` 5, `curriculum.internship_months` 2).
- A recorded 2026-12-03 institution run: 30 domains attempted, 19 fetch failures (robots/timeouts), 185 pages read, **1 532 refs** found.
- `docs/product-development-cycle/05-gaps-and-full-solution-backlog.md` §14: a month of frontier had 75 domains / 211 institution URLs / 0 MLT URLs.

## Summary of changes

| File | Changed | Kept |
|---|---|---|
| `sources.yaml` | 9 values (1 id list, 6 `enabled`, 1 weight key, 1 min-slot set) | everything else |
| `plan.yaml` | `phase_a.min_score`, `phase_b.min_score`, `version` (`"5"`), relevance vocabulary (`paramedical`/`allied health` → subject), `relevance.sample_chars` removed | everything else |
| `weights.yaml` | 0 | all |
| `countries.yaml` | 0 | all |
| `exams.yaml` | 1 (`neet_ug.used_for_mlt`) | everything else |

---

## 1. `config/sources.yaml`

### 1.1 Registry-wide blocks

Cross-cutting note: `format`, `trust` and `cadence_days` are seeded into the `sources` table and shown by the API but are not read by any crawl/plan/score logic (cadence is not scheduled); only `kind` is read in logic (`ingest` selects inventory sources). Keeping them accurate is documentation, not behaviour.

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `url_reject_patterns` (4 regexes) | sources.yaml | placeholder `x{5,}`, template words, 2 AIIMS 404 paths | KEEP | Each has a dated observation and is applied to every discovered URL; a stale anchor would otherwise consume a ref, a fetch or a nav hop. Removing one needs the site to republish the path, not a hunch. | `fmd/adapters/links.py:76`, `fmd/adapters/institution_site.py:470-477`, `fmd/orchestrate/crawl.py:256-263` |
| `denylisted_domains` (2) | sources.yaml | `statealliedandhealthcarecouncil.com`, `sahstc.com` | KEEP | Both are private trusts impersonating statutory councils; the loader and the recognition-origin validator reject them, so no crawl or claim can ever originate there. | `fmd/config/loader.py:265-280`, `fmd/orchestrate/adapters.py:66-70` |
| `exclusions` (4) | sources.yaml | NABL, NIRF DCS, job portals, CAPTCHA portals | KEEP | NABL is robots-disallowed (invariant 9 is absolute), the others are login-walled / ToS-restricted / policy violations. The list is append-only and seeded to `source_exclusions`. | `fmd/seed.py:86-90`, `06-india-adapter-spec.md` §4.4.1 |
| `document_role` (declared per source) | sources.yaml | UGC and health universities declare roles; other sources declare none | KEEP | A declared role is honoured before family/URL heuristics (a college list stays inventory even when its URL looks like an exam notification); sources without a declaration keep content-based classification, which is right for mixed listings. | `fmd/plan/roles.py:318-340`, migration 0004/0017 |

### 1.2 Inventory sources

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `ugc_university_list.params.unitype_ids` | sources.yaml | `[0, 1, 2, 3, 4]` | **CHANGE → `[0]`** | The registry's own note (verified 1 304 rows) says `0` is the union and `1–4` partition it. The adapter fetches every id and emits one ref per id, so the parts re-ingested every university (5 fetches, 5 inventory documents, duplicate entity upserts) for zero new rows. One of `[0]` or `[1..4]`, never both. | `fmd/adapters/ugc.py:107-116` |
| `ugc_university_list.base_url` / `api_endpoint` | sources.yaml | UGC JSON XHR | KEEP | The only verified inventory endpoint; the HTML shell is a 200-status trap handled by the adapter. | `fmd/adapters/ugc.py:29-52` |
| `ugc_university_list.format` | sources.yaml | `api` | KEEP | The payload is JSON, not paginated HTML; `format` is registry metadata for the adapter family. | spec §4.1.1 |
| `ugc_university_list.cadence_days` | sources.yaml | 30 | KEEP | The inventory changes when UGC recognises universities; monthly re-check is bounded by politeness. Cadence is currently declarative only (no scheduler), so it documents intent. | `fmd/seed.py:72-75` |
| `ugc_university_list.trust` | sources.yaml | high | KEEP | Primary statutory source; it drives recognition claims. | `fmd/seed.py:74` |
| `ugc_university_list.params.document_role` | sources.yaml | structured inventory / page navigation / document evidence | KEEP | The XHR is inventory, an HTML shell is navigation, a PDF is evidence; role drives planning (`role_for`), and the URL marks the JSON payload even behind a mislabelling proxy. | `fmd/plan/roles.py:318-340` |
| `ugc_university_list.params.inventory` (list_key, fields) | sources.yaml | `List`, name/state/type/website/status/aishe_code | KEEP | Exact column map for the verified payload; the ingester never guesses a name. | `fmd/ingest/inventory.py`, `fmd/orchestrate/ingest.py:195-235` |
| `ugc_university_list.params.field_whitelist` + `pii_fields` | sources.yaml | 13 allowed, 26 PII | KEEP | Defence in depth: the whitelist is the only way into a row and every PII key is dropped unconditionally; the payload leaks contacts. | `fmd/adapters/ugc.py:75-83`, `fmd/adapters/base.py compact_record` |
| `ugc_consolidated_lists.enabled` | sources.yaml | `false` | KEEP DISABLED | `/oldpdf/` returns a 200 HTML error shell, not a listing. Re-enabling needs a real URL and a sha256 per edition. | note + `fmd/adapters/ugc.py:25-52` |
| `ugc_consolidated_lists.cadence_days` | sources.yaml | 90 | KEEP | Annual editions; 90 days re-check is cheap while disabled. | `fmd/seed.py:72-75` |
| `aishe_reports.enabled` / `verify_first` / `params.verified` | sources.yaml | `false` / `true` / `false` | KEEP DISABLED | The static xlsx path was never fetched successfully from this host (connection code 000). Enabling an unverified path would record a failure, not data. | `fmd/adapters/aishe.py` |
| `aishe_reports.cadence_days` | sources.yaml | 365 | KEEP | Annual report; the file changes once a year. | note |

### 1.3 Regulators and affiliating universities

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `ncahp.enabled` / `cadence_days` / `trust` | sources.yaml | true / 30 / high | KEEP | NCAHP is the statutory regulator that drives `recognition_status`; monthly catches new council notifications. 12 documents already ingested. | `fmd/adapters/ncahp.py`, `fmd/filters/impl.py:209-241` |
| `state_paramedical_councils.enabled` / `trust` / `requires_manual_review` | sources.yaml | true / medium / true | KEEP | Discovery is the NCAHP notification list only; council sites are admissible only from that list or a human, and the claim origin is validated. 69 documents already ingested. | `fmd/adapters/state_council.py`, `fmd/config/loader.py` |
| `state_paramedical_councils.cadence_days` | sources.yaml | 90 | KEEP | Council notifications change slowly; the NCAHP list is the authority and is crawled monthly. | note |
| `state_paramedical_councils.params.council_sites` | sources.yaml | `[]` | KEEP | Only Kerala was verifiable and it publishes no institution register; a guessed council URL could produce an impersonation claim. Empty is the honest value. | `fmd/adapters/state_council.py` |
| `state_paramedical_councils.params.*_pattern` / host suffixes / `state_token_strip` | sources.yaml | see file | KEEP | Data-driven parsing of the NCAHP notification list; tokens are hints and canonical state names stay in ER. No code branches on a state. | `fmd/adapters/state_council.py` |
| `state_health_universities.enabled` / `trust` | sources.yaml | true / high | KEEP | Affiliated-college lists are the one inventory that names *colleges* (where MLT is actually run); 27 documents ingested. | `fmd/adapters/health_university.py` |
| `state_health_universities.cadence_days` | sources.yaml | 90 | KEEP | Affiliation lists change per academic year; quarterly re-check is enough. | note |
| `state_health_universities.seeds` (5) | sources.yaml | RUHS, WBUHS, TNMGRMU, BFUHS, KNRUHS | KEEP | Five large health universities across five states; two have verified entry points and three are documented dead-ends awaiting a human check. | `per_domain` notes |
| `state_health_universities.params.max_pages` | sources.yaml | 50 | KEEP | The earlier 5 only covered the homepage; the nav crawl is bounded and polite (code default is 5, so the registry value is the real limit). Applies only to `mode: nav` seeds. | `fmd/adapters/health_university.py:222-230` |
| `state_health_universities.params.document_role` | sources.yaml | page inventory / document evidence / structured inventory | KEEP | College-list pages name institutions (inventory); affiliation PDFs are evidence. Content classification overrides only when no role is declared. | `fmd/plan/roles.py:318-340` |
| `per_domain[*].verified` | sources.yaml | RUHS true, TNMGRMU true, WBUHS/BFUHS/KNRUHS false | KEEP | Unverified entry points are skipped with a reason; crawling an unconfirmed path spends politeness on the wrong pages. A human verifies, then flips the flag. | `fmd/adapters/health_university.py:245-268` |

### 1.4 Quality, clinical, fees, pay anchor

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `naac_results.enabled` / `trust` / `cadence_days` | sources.yaml | true / high / 30 | KEEP | NAAC is the accreditation authority; the listing is one Joomla page. No documents ingested yet (source-side reachability), but the config is right. | `fmd/adapters/naac.py` |
| `naac_results.params.max_documents` | sources.yaml | 40 | KEEP | The listing has ~1 539 anchors; preferred (Health Sciences, cycles, CGPA) go first and `backfill: true` covers the rest over runs. 40 bounds one run without starving the preferred set. | `fmd/adapters/naac.py:62-113` |
| `naac_results.params.backfill` | sources.yaml | true | KEEP | Without it, 40 documents would be the whole NAAC corpus forever. Backfill makes the cap a rate, not a ceiling. | `fmd/adapters/naac.py:62-113` |
| `naac_results.params.primary_anchor_pattern` / `exclude_anchor_pattern` / `sc_number_pattern` | sources.yaml | health-sciences first, teacher-education excluded, SC number = recency | KEEP | Health-sciences lists carry medical institutions; a teacher-education list must never be attributed to one; the Standing Committee number is the supersession key. | `fmd/adapters/naac.py` |
| `nirf_rankings.enabled` / `cadence_days` | sources.yaml | true / 365 | KEEP | Annual ranking; institution-level proxy only. The host answers 403 to our UA (source-side; documented), which is not fixed by disabling the declaration. | `05-gaps` §14 |
| `nirf_rankings.params.listing_urls` | sources.yaml | 2025 Overall/Medical/University | VERIFY | The URLs are year-stamped and will go stale after the next ranking cycle; no code can discover the new year. A human must update them annually. Not changed now because 2025 is the verified set. | `fmd/adapters/nirf.py` |
| `ugc_autonomous_colleges.enabled` | sources.yaml | `true` | **CHANGE → `false`** (+ `verify_first: true`) | The adapter is `ugc_pdf`, which has **no implementation in this build**; the crawl stage records a source error and marks the run failed. An enabled source must be runnable. Re-enable with a real listing URL when the adapter exists. | `fmd/orchestrate/adapters.py:22-35`, `fmd/orchestrate/crawl.py:299-306` |
| `nabh_hospitals.enabled` / `trust` / `cadence_days` / `format` | sources.yaml | true / high / 30 / json | KEEP | The only remaining clinical-training leg (NABL is robots-excluded); the directory is a JSON admin-ajax endpoint. | `fmd/adapters/nabh.py`, spec §4.4.2 |
| `nabh_hospitals.params.max_pages` | sources.yaml | 1000 | KEEP | The directory advertises 866 pages / 21 637 hospitals; a 50-page cap kept 5.8% and silently truncated. 1 000 makes `min(total, max)` the whole directory; politeness (2 s for >100 KB pages) bounds the rate, not the coverage. | `fmd/adapters/nabh.py:182-196` |
| `nabh_hospitals.params.state_filter_supported` / `states` | sources.yaml | false / `[]` | KEEP | The server accepts and ignores `selectState` (same 21 637 global rows); sweeping states would be 36 identical fetches. The flag is registry data, not a code branch. | `fmd/adapters/nabh.py`, note |
| `nabh_hospitals.params.dedupe` | sources.yaml | identity on `[acc_no, name]`, simhash 3 | KEEP | A paginated directory is a structured listing: text simhash would call distinct 25-row pages duplicates; exact sha256 plus disjoint hospital identities is the right key. | `fmd/adapters/nabh.py`, note |
| `fee_regulators.enabled` / `trust` / `cadence_days` | sources.yaml | true / high / 365 | KEEP | Fee orders are annual and high-value; 4 of 5 portals have no verified listing and the adapter abstains loudly instead of inventing one. | `fmd/adapters/fee_regulator.py` |
| `fee_regulators.params.assume_scanned` | sources.yaml | true | KEEP | Fee orders are typically scanned gazettes; routing to T2 OCR is correct. A born-digital order still extracts through OCR. | `fmd/adapters/fee_regulator.py` |
| `seventh_cpc_pay_matrix.enabled` / `level` / `scanned` | sources.yaml | true / 4 / true | KEEP | The Level-4 URL is the verified one (358 030 B, one page, zero extractable chars → T2). Level 5/6 404, so this is not the technologist anchor and must not pretend to be. | spec §4.7, `fmd/adapters/pay_matrix.py` |

### 1.5 Admissions counselling

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `counselling_*.enabled` (12 sources) | sources.yaml | true except `counselling_andhra_pradesh` | KEEP | Each is a verified public notice listing; AP has no verified canonical URL and stays disabled with `verify_first` until a human supplies it. | `fmd/adapters/state_counselling.py:66-85` |
| `counselling_*.cadence_days` | sources.yaml | 7 | KEEP | Counselling notices change weekly during a cycle; the crawl is polite per domain. Cadence is declarative today. | `fmd/seed.py:72-75` |
| `counselling_*.trust` | sources.yaml | high | KEEP | State counselling authorities are the official source for seat matrices. | note |
| `counselling_*.params.extraction_family` / `extraction_family_url_patterns` | sources.yaml | `seat_matrix`, scoped to seat/intake URL patterns | KEEP (URL-SCOPED) | The listing's core payload is seat matrices, but a counselling portal also publishes fee notices, schedules, results and recruitment. A blanket declaration tagged 84 RUHS administrative PDFs `seat_matrix` (fresh53: 5/5). The family now applies only to URLs naming seat/intake data; every other document falls through to text detection, so the declaration no longer overrides the document's own content. | `fmd/plan/planner.py:248-291`, `fmd/config/models.py:95-145`, `fmd/plan/rules.py` |
| `counselling_*.params.pdf_href_pattern` / `link_text_pattern` | sources.yaml | `\.pdf$` + seat/cutoff/brochure vocabulary | KEEP | Both must match, which is what keeps random PDFs out of the frontier. `date_pattern` is only present where the URL carries a parseable date. | `fmd/adapters/state_counselling.py:42-63` |
| `counselling_karnataka.notes` | sources.yaml | fresh-entry BSc MLT route not identified | KEEP | Documented uncertainty; the adapter abstains on KA seat/cutoff until a human confirms. Keeping the source enabled still yields notices (1 document). | note |

### 1.6 Financing and discovery entries

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `vidya_lakshmi.enabled` | sources.yaml | `true` | **CHANGE → `false`** | No `financing` adapter exists in this build, so the crawl records a source error and fails; the host also times out. Funding stays UNKNOWN either way. The `abstain: true` contract stays declared for when the adapter exists. | `fmd/orchestrate/adapters.py:22-35`, `fmd/orchestrate/crawl.py:299-306` |
| `csis_subsidy.enabled` | sources.yaml | `true` | **CHANGE → `false`** | Same missing adapter and same unreachable host as Vidya Lakshmi. | same |
| `pm_vidyalaxmi.enabled` | sources.yaml | `true` | **CHANGE → `false`** | Same missing adapter; the host is additionally WAF-blocked (never bypass). | same |
| `vidya_lakshmi.abstain` / `expect_blocked` (and the other two) | sources.yaml | true / true | KEEP | The contract when an adapter runs: attempt once, classify the block, abstain, never escalate to a browser. | `fmd/adapters/__init__.py:45-68` |
| `searxng.enabled` | sources.yaml | `true` | **CHANGE → `false`** | Discovery-only backend: the crawl stage tries to build a crawl adapter for every enabled source and fails the run when it cannot. The SearXNG client is constructed directly by gapfill/verdict code and never checks `enabled`, so disabling loses no discovery. Re-enable once the crawl stage filters by source kind. | `fmd/orchestrate/crawl.py:299-306`, `fmd/gapfill/build.py:160-181` |
| `searxng.base_url` | sources.yaml | `http://searxng:8080` | KEEP | Compose-network hostname (documented unreachable from host runs; `SEARXNG_URL` overrides at runtime). Not a config error. | `fmd/gapfill/build.py:170-172` |
| `searxng.params.query_templates` (6) | sources.yaml | placement, BSc MLT placement, syllabus, internship, BSc MLT, seat matrix | KEEP | Declared discovery vocabulary; the running gapfill agent writes its own query, so these are currently unconsumed. Adding guessed queries would be noise, not recall. | `fmd/discover/searxng.py:37-49` |
| `searxng.cadence_days` / `trust` | sources.yaml | 1 / low | KEEP | Discovery is cheap and daily; leads are never evidence. | note |
| `common_crawl_index.enabled` | sources.yaml | `true` | **CHANGE → `false`** | Discovery-only entry with no crawl adapter (same failure as searxng) and no consumer in the pipeline today; keep the vocabulary declared for when a discovery stage calls it. | `fmd/orchestrate/crawl.py:299-306` |
| `common_crawl_index.params.domain_suffixes` | sources.yaml | `[ac.in, gov.in]` | KEEP | Bounded to the enabled country's academic/government suffixes; the sweep is expensive and the source has no consumer yet. Widening is a separate decision with a measured recall need. | `fmd/discover/common_crawl.py:90-109` |
| `common_crawl_index.params.pdf_url_patterns` | sources.yaml | `%.pdf`, `%.pdf?%` | KEEP | SQL LIKE patterns for the indexed URL; covers plain and query-suffixed PDFs. | `fmd/discover/common_crawl.py:110-140` |

### 1.7 `institution_sites` parameters

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `max_depth` | sources.yaml | 2 | KEEP | Evidence was found "past the first nav ring", which depth 2 reaches (seed → nav → evidence). Depth is not the binding constraint: the 50-page budget is, and deeper pages enter the priority queue but rarely get visited. Raising it without a measurement only changes the queue's tail. | `fmd/adapters/institution_site.py:679-690, 720-727` |
| `max_pages_per_domain` | sources.yaml | 50 | KEEP | Measured: the old 20-page cap was binding (185 pages over 30 domains, many capped). 50 doubles the depth per domain while per-domain politeness bounds load. No run yet shows 50 is still binding; raise again only with that measurement. | `fmd/adapters/institution_site.py:679-690, 700-745` |
| `max_documents_per_domain` | sources.yaml | 10 | KEEP | The old 3-PDF cap kept ~90 documents out of 1 532 refs found in one run; 10 gives the evidence reserve room. The reserve logic (below) decides *which* 10, so the number is a budget, not a quality filter. | `fmd/adapters/institution_site.py:679-690, 746-795` |
| `recrawl_after_days` | sources.yaml | 90 | KEEP | Equals the source's own `cadence_days`: a planned domain is due again quarterly or immediately when the cap fingerprint changes. Note: `last_crawled_at` is not stamped in the current DB (all NULL), so recrawl currently degenerates to "always due" — a code/stamping defect, not a value defect. | `fmd/orchestrate/ingest.py:624-640`, `fmd/db/repositories.py:2524-2545` |
| `caps_version` | sources.yaml | `2026-12-p50-d10` | KEEP | Opaque fingerprint of the caps; changing a cap requires changing it so old crawls are revisited. Matches the current 50/10. | `fmd/orchestrate/orchestrator.py:514-526` |
| `yield_check_after` | sources.yaml | 25 | KEEP | Half the page budget: a domain that finds nothing in 25 pages is not worth the remaining 25. Code default is also 25. | `fmd/adapters/institution_site.py:679-690, 731-742` |
| `min_yield_percent` | sources.yaml | 2 | KEEP | Matches the frontier's documented stop floor (brief §7, 2% after 200 pages); keeping one policy number at both scales avoids two different definitions of "worth continuing". | `fmd/adapters/institution_site.py:731-742`, `05-gaps` D03 |
| `document_extensions` / `page_extensions` | sources.yaml | pdf / html, htm, php, aspx, jsp | KEEP | Only PDFs can be evidence; the page list covers the common Indian CMS suffixes. | `fmd/adapters/links.py:110-180` |
| `document_filename_patterns` / `anchor_patterns` | sources.yaml | SSR/AQAR/NIRF/placement/annual/... | KEEP | These are the generic evidence vocabulary; the typed table below extends it. | `fmd/adapters/institution_site.py:486-510` |
| `navigate_patterns` | sources.yaml | naac/iqac/nirf/placement/downloads/... | KEEP | Navigation is a hop budget; the list names the sections where evidence lives. Admission pages are pulled in through the evidence-type vocabulary and `deprioritise_patterns` deliberately excludes news/galleries/tenders. | `fmd/adapters/institution_site.py:584-610` |
| `skip_patterns` | sources.yaml | login/register/apply-online | KEEP | Auth-walled pages are out of scope and waste hops. | `fmd/adapters/links.py:140-180` |
| `deprioritise_patterns` | sources.yaml | news/events/gallery/press + tender/recruitment/staff circular | KEEP | Navigation to these is skipped entirely; documents are only ranked last (`-50`), never dropped. This is the budget-sink guard. | `fmd/adapters/institution_site.py:486-510` |
| `link_weights` (7) | sources.yaml | document 10, filename 5, anchor 5, navigate 5, nav-anchor 3, nav-filename 2, deprioritised −50 | KEEP | Pure ordering; every value is registry-driven and the code defaults are identical. The measured effect is that evidence sections are visited before news. | `fmd/adapters/institution_site.py:86-99, 325-335, 486-510` |
| `evidence_types` (11 types) | sources.yaml | seat/fee/prospectus/placement/placement_records/curriculum/programme_page/aishe/naac_certificate/naac_directory/ugc_recognition/institution_report | KEEP | Each entry has a concrete observed motivation in its comment (fee 0 in the measured run, placement records buried by policy PDFs, administrative-fee false positives). The negative-veto phrases prevent known misclassification. Extending further without a measured miss would be speculative. | `fmd/adapters/institution_site.py:288-323, 382-443` |
| `evidence_type_weights` (12) | sources.yaml | 25–55 | KEEP | Orders the per-domain queue. The principle is explicit: primary accreditation (55) > records (45) > seat/fee (40) > programme pages (35) > curriculum/placement (30) > report mirrors (25). The measured run had accreditation 27 / placement 10 / curriculum 9 / seat 1 / fee 0, so programme evidence needed to outrank mirrors; these values do that. No measurement supports a different order. | `fmd/adapters/institution_site.py:288-310, 370-380` |
| `evidence_min_slots` | sources.yaml | placement 1, placement_records 1, curriculum 1, naac_certificate 1 | **CHANGE → seat_matrix 1, fee_structure 1, placement 1, curriculum 1, naac_certificate 1** | The reserve is 5 slots (50% of 10). Seat matrix and fee structure are the two highest-value programme-scoped evidence types but had no guaranteed slot, so NAAC-directory/UGC-letter mirrors (55/45) could fill the reserve ahead of them (measured: seat 1, fee 0). `placement_records` is covered by `placement`: records outrank a policy note inside the family by weight 45 > 30. Five entries fill the five reserved slots exactly. | `fmd/adapters/institution_site.py:446-462, 746-795` |
| `pdf_first_reserve_percent` | sources.yaml | 50 | KEEP | Half of the cap is evidence-only; news/tender/gallery/untitled documents can only fill the other half. With five min-slot types the reserve is exactly full. | `fmd/adapters/institution_site.py:446-462` |
| `targeting.max_domains_per_run` | sources.yaml | 200 | KEEP | Measured: 50/run left most of the 1 185-domain inventory untouched for months. 200 covers the inventory in ~6 runs; per-domain politeness bounds load, not fan-out. | `fmd/ingest/targeting.py:30-75`, `fmd/orchestrate/ingest.py:644-668` |
| `targeting.base` | sources.yaml | 0 | KEEP | No baseline preference; a score of 0 means "no signal". | `fmd/ingest/targeting.py:104` |
| `targeting.known_website_bonus` | sources.yaml | 15 | KEEP | Every institution domain has a seed URL by construction, so this is a constant offset today; harmless for ordering. It becomes discriminating if domains without a website are ever queued. | `fmd/ingest/targeting.py:111-113` |
| `targeting.naac_bonus` | sources.yaml | 25 | KEEP | Only applies when an accreditation claim already names the domain; that is a real "this institution matters" signal. | `fmd/ingest/targeting.py:114-116` |
| `targeting.programme_bonus` | sources.yaml | 40 | KEEP | The "actually runs MLT" signal, larger than any type weight so a known-MLT institution always precedes the prestige ordering. This is the whole point of the 2026-12 discovery targeting change. | `fmd/ingest/targeting.py:115-119`, `05-gaps` §14 |
| `targeting.programme_predicates` | sources.yaml | seats.intake, seats.sanctioned, seats.programme_name | KEEP | Predicates that prove a programme exists even before materialisation; all three exist in the claim vocabulary. | `fmd/orchestrate/plan.py:85-90`, `fmd/ingest/targeting.py:36-44` |
| `targeting.drain_reserve_share` | sources.yaml | 0.5 | KEEP | In a bounded run, half the slots are reserved for the institution source so a flooded regulator frontier cannot bury the evidence source. Only applies when `--limit` is set. | `fmd/orchestrate/orchestrator.py:528-547`, `fmd/orchestrate/crawl.py:494-535` |
| `targeting.type_weights.central` / `state` / `private` | sources.yaml | 40 / 20 / 5 | KEEP | Ordering only, and the queue drains in ~6 runs, so the ordering matters briefly. There is no measured MLT distribution by university type to justify a different order; `programme_bonus` is the real signal. Changing them would be a prestige argument, not a measurement. | `fmd/ingest/targeting.py:94-120` |
| `targeting.type_weights.deemed` | sources.yaml | `deemed: 30` | **CHANGE → `deemed to be universities: 30`** | The lookup key is the entity's `institution_type` verbatim, case-folded. UGC stores "Deemed to be Universities", so the `deemed` key never matched: 155 deemed domains got no type bonus. The intended weight is restored under the real key. | `fmd/ingest/targeting.py:106-110`, `fmd/orchestrate/ingest.py:357-364` |
| `dedupe.mode` / `simhash_threshold` | sources.yaml | simhash / 3 | KEEP | Fingerprints the complete extracted text (not a sample) so two editions of one template are not collapsed; exact sha256 still runs first. Threshold 3 on 64-bit is near-identical-only, which errs to keeping a document. | `fmd/adapters/institution_site.py:1098-1108`, `fmd/plan/duplicates.py` |
| `programme_mapping.name/duration/internship/seats/recognition/credential/name_aliases` | sources.yaml | see file | KEEP | Predicate names, credential vocabulary and aliases are data; the counts split (`seats.total` deliberately excluded) prevents an aggregate being written into one programme. Aliases collapse provable synonyms only. | `fmd/orchestrate/ingest.py:716-780`, `fmd/ingest/programmes.py` |
| `programme_mapping.medium_predicates` / `affiliated_university_predicates` | sources.yaml | curriculum.medium, programme.medium / curriculum.affiliated_university, accreditation.affiliated_university | KEEP (dead today) | These predicate names have no producer in the current extraction schemas or `predicates.yaml`, so they never match. They are harmless forward declarations shared with the code defaults; removing them from config alone would change nothing. Recorded as a gap instead. | `fmd/ingest/programmes.py:55-75`, `config/predicates.yaml` |
| `programme_mapping.recognition_values` | sources.yaml | recognised/conditional/unrecognised vocab | KEEP | Deliberately narrow: a phrase outside it leaves recognition UNKNOWN (invariant 5) rather than guessing "recognised" from a free-text sentence. Observed NAAC/UGC prose values stay UNKNOWN, which is correct (a NAAC grade is handled as accreditation evidence, see the next row). | `fmd/ingest/programmes.py:90-110` |
| `programme_mapping.institution_recognition_predicates` | sources.yaml | accreditation.institution_recognition_status, accreditation.naac_grade | **ADD** | The `recognition_status` hard filter asks whether the *institute* is recognised, and institution-scoped recognition was materialised nowhere: the drained run held 1293 institution claims yet every programme stayed UNKNOWN, which disables the "unrecognised institute" cutoff. Every programme of the institution inherits it with the proving claim id in `field_sources`. A NAAC grade proves accreditation (NAAC accredits only recognised institutions) while the grade itself is still scored by `naac_grade`; programme-level recognition remains more specific and wins. | `fmd/ingest/programmes.py` `_draft_for_name`, `fmd/recognition.py`, `fmd/score/__init__.py` |

---

## 2. `config/plan.yaml`

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `version` | plan.yaml | `"4"` | **CHANGE → `"5"`** | The version stamps every planning decision (`plan_reason`); the relevance gate now reads the whole text and its vocabulary changed, so old decisions must be re-plannable rather than replayed under the new rules. | `fmd/plan/versioning.py:55-70` |
| `phase_a.min_score` | plan.yaml | 0.45 | **CHANGE → 0.50** | 0.45 is exactly the anchor weight, so one anchor keyword alone was accepted as a family in Phase A (the 2-signal rule only applies once text exists). The rules' own principle is "one keyword is a coincidence". 0.50 is the smallest *two-signal* score (text 0.30 + recurring 0.20) and stays above every single channel (anchor 0.45 max), so one signal now defers for text instead of deciding. | `fmd/plan/rules.py:63-96, 990-1050`, `fmd/plan/planner.py:625-680` |
| `phase_a.margin` | plan.yaml | 0.10 | KEEP | A thinner lead than 0.1 between two families is a tie; deferring is cheap. | `fmd/plan/planner.py:131-136`, `fmd/plan/rules.py:1020-1048` |
| `phase_a.acquire_floor` | plan.yaml | 0.15 | KEEP | Below every signal weight (weakest 0.20), so any plausible document buys text and only a zero-signal URL abstains. Raising it would drop documents before their text is seen, against the goal. | `fmd/plan/planner.py:425-440` |
| `phase_b.min_score` | plan.yaml | 0.45 | **CHANGE → 0.50** | Phase B already enforces `min_independent_signals: 2`, whose smallest possible score is 0.50; 0.45 was therefore unreachable as a distinct rule. Setting it to 0.50 makes the floor express the same "two signals" rule and keeps A/B symmetric. | `fmd/plan/rules.py:1020-1048` |
| `phase_b.margin` | plan.yaml | 0.10 | KEEP | Same tie argument as Phase A. | `fmd/plan/planner.py:131-136`, `fmd/plan/rules.py:1020-1048` |
| `phase_b.text_sample_chars` | plan.yaml | 4000 | KEEP | A cover page plus TOC; family identity is a cover decision. The relevance gate reads the whole supplied text independently, so this window only bounds family detection and mentions when the gate is off. | `fmd/plan/planner.py:312` |
| `phase_b.max_headings` | plan.yaml | 8 | KEEP | Bounds entity-mention mining (passed as `max_mentions`); 8 keeps a cover from flooding the ER call. | `fmd/plan/planner.py:370-380` |
| `phase_b.min_independent_signals` | plan.yaml | 2 | KEEP | The core "one keyword is not a family" rule; the same token through two channels counts once (`independent_tokens` is a set union). 1 would accept coincidence, 3 would refuse real two-signal documents. | `fmd/plan/rules.py:87-91, 928-940` |
| `phase_b.recurring_min` | plan.yaml | 3 | KEEP | Three occurrences is the smallest count that distinguishes a recurring term from repetition in one sentence. | `fmd/plan/rules.py:894-907` |
| `phase_b.table_min_rows` | plan.yaml | 3 | KEEP | A prospectus resolves to fee/seat only when its tables have at least 3 labelled rows; 2 rows is a coincidence, 10 would never resolve a small table. | `fmd/plan/rules.py:resolve_prospectus_shape` |
| `navigation.min_lines` | plan.yaml | 20 | KEEP | Fewer non-empty lines cannot be judged as a menu; a short notice is not navigation. | `fmd/plan/gates.py:42-124`, `fmd/plan/planner.py:322` |
| `navigation.max_label_words` / `max_label_chars` | plan.yaml | 6 / 60 | KEEP | Menu labels are short; prose lines are longer. Both must hold for a line to count as a label. | `fmd/plan/gates.py:42-84` |
| `navigation.min_label_ratio` | plan.yaml | 0.70 | KEEP | A menu is overwhelmingly labels; 70% tolerates heading/footer noise while a document with a nav sidebar stays below it. | `fmd/plan/gates.py:42-84` |
| `navigation.max_prose_ratio` | plan.yaml | 0.15 | KEEP | A document has prose; a menu has almost none. | `fmd/plan/gates.py:42-84` |
| `navigation.max_data_ratio` | plan.yaml | 0.30 | KEEP | Lines with digits mark tables/lists (fee tables, board-of-studies lists), which must not be classified as menus. This guard is the reason the gate is safe. | `fmd/plan/gates.py:42-84` |
| `relevance.enabled` | plan.yaml | true | KEEP | The gate trades recall for model calls only after a family is detected; measured 3 `not_mlt_relevant` refusals in 457 documents, so it is not over-firing. A no-MLT document spends extraction on UNKNOWNs, which is the definition of bad data. | `fmd/plan/gates.py:163-243`, `fmd/plan/planner.py:349` |
| `relevance.min_hits` | plan.yaml | 1 | KEEP | One strong MLT token (e.g. "medical laboratory technology") is enough; requiring 2 would drop documents that name the programme once. | `fmd/plan/gates.py:163-243` |
| `relevance.sample_chars` | plan.yaml | 20000 | **REMOVE** | A prefix window is the defect it was meant to bound: drained10 doc 471 (HNBGU prospectus) was dropped `not_mlt_relevant` though its first MLT token is at char 35,473 of 286,996. Regex over ≤1 MB is milliseconds, so the gate reads the whole supplied text and records the first hit's offset. | `fmd/plan/gates.py`, `fmd/plan/planner.py` |
| `relevance.programme_tokens` / `subject_tokens` | plan.yaml | MLT programme names / subjects | **CHANGE** | `paramedical` (and `allied health`, `पैरामेडिकल`) moved from decisive to secondary: RUHS notices for "Nursing, Pharmacy, Physiotherapy and Paramedical Faculty" were accepted on that word alone. Only MLT-specific programme vocabulary is decisive now. | `fmd/plan/gates.py` |
| `programme_evidence.enabled` | plan.yaml | true | KEEP | After entity resolution, a document from an institution with no MLT evidence (no name, no programme row, no seat claim, no MLT text) is not worth extraction. Zero `no_mlt_programme` abstentions so far means it is not yet over-firing; it is inert without institution evidence. | `fmd/plan/gates.py:258-355`, `fmd/plan/planner.py:395` |

---

## 3. `config/weights.yaml`

No value changed. Every entry was checked; the reasons below are why each is already right.
Changing anything here would require a `weights_version` bump and an eval diff (file header rule), so a change needs evidence that does not exist yet.

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `weights_version` / `scorer_version` | weights.yaml | 2026-11-18.1 / 0.3.0 | KEEP | Version bookkeeping matches the current scorer; nothing changed. | `fmd/config/loader.py:316-320` |
| `weights.outcomes` | weights.yaml | 30 | KEEP | Brief §11 v1 weight, exactly. The product is a shortlist: outcomes are the largest single driver. | `04-phase-3-implementation-brief.md` §11, `fmd/score/aggregate.py` |
| `weights.affordability_roi` | weights.yaml | 20 | KEEP | Brief §11. Second-largest: cost is the most common disqualifier for Indian families. | `fmd/score/aggregate.py:86-230` |
| `weights.clinical_training` | weights.yaml | 15 | KEEP | Brief §11. MLT-specific: hospital/lab access and internship are the training-quality core. Could be argued higher, but the brief is the build contract and no eval shows a better split. | `fmd/score/aggregate.py:86-230` |
| `weights.academic_quality` | weights.yaml | 10 | KEEP | Brief §11. | `fmd/score/aggregate.py:86-230` |
| `weights.student_life_safety` | weights.yaml | 10 | KEEP | Brief §11. | `fmd/score/aggregate.py:86-230` |
| `weights.admission_realism` | weights.yaml | 10 | KEEP | Brief §11. | `fmd/score/aggregate.py:86-230` |
| `weights.financing_feasibility` | weights.yaml | 5 | KEEP | Brief §11. Smallest because it only moves the affordability picture at the margin. | `fmd/score/aggregate.py:86-230` |
| `min_claims_for_score` | weights.yaml | 1 | KEEP | One strong verified claim is real evidence; the interval widening (below) stops it from being a complete score. 0 would publish UNKNOWN as a score. | `fmd/score/sub_scores.py:493-505` |
| `min_components_for_composite` | weights.yaml | 2 | KEEP | Brief §11 default. A 2-of-7 composite is published as `partial` with the full unknown mass in the interval, so it cannot masquerade as complete; raising it would hide the sparse early data without making it less sparse. | `fmd/score/aggregate.py:86-230` |
| `min_claims_for_confidence` | weights.yaml | 5 | KEEP | The point where `sqrt(5/n)` widening stops. Below 5 claims the interval is widened; 1 would trust a single claim, 10 would widen almost everything in a sparse corpus. | `fmd/score/sub_scores.py:518-553` |
| `single_claim_interval_half_width` | weights.yaml | 25 | KEEP | A single perfectly-copied span is not sample representativeness: ±25 on a 0–100 scale is the smallest honest interval, and the validator caps it at 50. | `fmd/score/sub_scores.py:539-553`, `fmd/score/config.py:176-182` |
| `peer_groups.keys` / `min_group_size` / `fallback` | weights.yaml | ownership,state,affiliation_type / 8 / country_prior | KEEP (not yet consumed) | Declared shrinkage dimensions from the brief. No numeric priors exist in v1, so `prior_adjusted` equals `measured` and `shrinkage_inactive` is surfaced. `min_group_size: 8` is the smallest group worth shrinking toward; inventing priors would violate the brief. | `fmd/score/config.py:130-135`, brief §11 |
| `evidence_tiers.well_evidenced` | weights.yaml | 3 sources, 8 claims, modelled ≤ 0.25 | KEEP | A label, not a score: 3 independent documents and 8 claims is a defensible "well evidenced"; modelled share > 25% means most of it is inference. | `fmd/score/sub_scores.py:205-225` |
| `evidence_tiers.partial` | weights.yaml | 2 / 3 / 0.60 | KEEP | The middle band: at least two independent sources and a real claim count. | `fmd/score/sub_scores.py:205-225` |
| `evidence_tiers.thin` | weights.yaml | 1 / 1 / 1.00 | KEEP | Anything with one source/claim is thin, never better. | `fmd/score/sub_scores.py:205-225` |
| `evidence_tiers.insufficient` | weights.yaml | 0 / 0 / 1.00 | KEEP | Rank but never recommend. | `fmd/score/sub_scores.py:205-225` |
| `transforms.naac_grade` | weights.yaml | A++ 100 … D 10 | KEEP | Ordinal map of a closed grade set; monotone and spread toward the bottom (C/D are genuinely weak). A CGPA-linear map would be a different judgement with no evidence to prefer it. | `fmd/score/sub_scores.py:158-200` |
| `transforms.recognition_status` | weights.yaml | recognised 100 / conditional 60 / unrecognised 0 / unknown null | KEEP | `unknown: null` is the invariant-5 rule: UNKNOWN propagates, never 0 or 50. | `fmd/score/sub_scores.py:158-200` |
| `transforms.internship_hours` | weights.yaml | [0,0],[600,30],[1200,70],[1800,100] | KEEP | 600 h ≈ 3 months, 1 800 h ≈ 12 months; consistent with the months map below. | `fmd/score/sub_scores.py:158-200` |
| `transforms.internship_months` | weights.yaml | [0,0],[3,25],[6,50],[12,100] | KEEP | MLT internships are commonly 6–12 months; the map rewards 12 without inventing an hours↔months conversion. | `fmd/score/sub_scores.py:158-200` |
| `transforms.seats` | weights.yaml | log, scale 100 | KEEP | `100·log1p(n)/log1p(100)`: 10 seats ≈ 52, 50 ≈ 85, 100 = 100. Diminishing returns on capacity is the right shape; a linear scale would make 100-seat programmes incomparable. | `fmd/score/sub_scores.py:187-192` |
| `filters` (8, ordered) | weights.yaml | credential, recognition, eligibility, language, exam-open, exam-travel, intake-year, budget | KEEP | One implementation per entry is validated by the loader; order is reporting order. These are the binary cutoffs from the brief, never penalties. | `fmd/config/loader.py:322-340`, `fmd/filters/__init__.py:52` |
| `filter_policy.unknown_blocks_ranking` | weights.yaml | false | KEEP | UNKNOWN ranks as "verify", never excluded (invariant 5); the `insufficient` evidence tier already prevents a recommendation. (Loaded into the context but not read by a filter today.) | `fmd/filters/impl.py:69-95` |
| `filter_policy.stale_exam_window_ttl_days` | weights.yaml | 3 | KEEP | A window claim older than 3 days becomes UNKNOWN, never "open". The closes date is authoritative; the TTL only guards an unobserved extension/reopening. Shorter errs to UNKNOWN, which is a value; longer risks a false "open". | `fmd/filters/impl.py:466-500` |
| `filter_policy.budget_uses` | weights.yaml | tcoa_lo | KEEP | Fail only when the *low* TCOA exceeds the ceiling: a family is not excluded on an uncertain high estimate. (Loaded, not yet read by a filter.) | `fmd/filters/impl.py:69-95` |
| `confidence_penalties` (10) | weights.yaml | 0.05–0.40 multipliers | KEEP | Each flag is a documented gaming signal from the brief; the values are multiplicative penalties, not shares, and the validator enforces 0 ≤ w < 1. `internship_counted_as_placement: 0.40` is the strongest because it is a category error. No measurement exists to retune them; the direction and ordering are the brief's. | `fmd/score/flags.py:339`, brief §11 |
| `salary.preferred_statistic` / `target_quantile` | weights.yaml | median / 0.25 | KEEP | Brief: prefer median → Q1 → mean; P25 is the conservative entry salary. | `fmd/score/quantiles.py:32-60` |
| `salary.min_n_for_empirical_quantile` | weights.yaml | 10 | KEEP | Brief §11 says n < 10 ⇒ no empirical quantile; this is that number. | `fmd/score/quantiles.py:32-60` |
| `salary.unknown_sigma_prior_by_sector` | weights.yaml | 0.35–0.55 | KEEP | Ordered by heterogeneity (government most homogeneous, unknown widest). Only used when σ is unknown and n is small; the ordering is defensible even if the exact values are priors. | `fmd/score/quantiles.py:32-60` |
| `salary.widen_interval_when_n_lt` | weights.yaml | 30 | KEEP | Small samples widen the interval by `sqrt(30/n)`; 30 is the usual CLT-ish comfort point. Errs wide, never narrow. | `fmd/score/quantiles.py:32-60` |
| `col.within_country` / `cross_country` | weights.yaml | city_basket / ppp | KEEP (not yet consumed) | The correct frame from the brief: PPP across countries, city basket within one. The cost model consumes its own basket inputs today; this block is the declared policy for the frame. | no consumer yet (`fmd/score/config.py` extras) |
| `col.numbeo_usage` / `numbeo_min_sample_note` / `numbeo_band_pct` | weights.yaml | ratio_only / true / 20 | KEEP (not yet consumed) | Numbeo is self-reported: ratio use only, a sample-size caveat, and a ±20% band. No code reads them yet, but they are the declared constraints for whoever adds the city prior. | no consumer yet (`fmd/score/config.py` extras) |
| `insights.method` | weights.yaml | greedy_max_coverage | KEEP | The brief's "top few that form the complete picture": greedy max coverage with predicate diversity. | `fmd/score/insights.py` |
| `insights.max_insights` | weights.yaml | 5 | KEEP | A shortlist view; 5 is a UI-sized set. | `fmd/score/insights.py` |
| `insights.require_predicate_diversity` | weights.yaml | true | KEEP | Without it, 5 insights all restate placement. | `fmd/score/insights.py` |
| `insights.always_include` | weights.yaml | filter_failures, gaming_flags, recognition_status | KEEP | The three things a user must never miss, regardless of coverage. | `fmd/score/insights.py` |
| `insights.min_marginal_gain` | weights.yaml | 0.08 | KEEP | Stops the greedy loop when the next insight adds <8% coverage; a round stop threshold that errs to fewer, higher-value insights. | `fmd/score/insights.py` |

---

## 4. `config/countries.yaml`

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `IN.enabled` | countries.yaml | true | KEEP | The only country with the full pipeline; enabling a country is data, not a code branch. | `fmd/config/loader.py:246-258` |
| `IN.currency` | countries.yaml | INR | KEEP | Every money claim carries a currency; this is the country's. | `fmd/seed.py:49-61` |
| `IN.languages` | countries.yaml | `[en, hi]` | KEEP | The media the pipeline can read (English + Hindi/Devanagari normalisation); not a claim that India has two languages. | `fmd/db/repositories.py:918-938` |
| `IN.tier` | countries.yaml | A | KEEP | Tier A = v1 focus, matching the backlog's tier definitions. Seeded only; no scoring reads it. | `05-gaps` G1.2–G1.4 |
| `IN.capabilities.programme_inventory` | countries.yaml | true | KEEP | UGC + state universities + counselling seat matrices exist (see §1.2/1.5). | `fmd/seed.py:30-58` |
| `IN.capabilities.regulator` | countries.yaml | true | KEEP | NCAHP + state councils are registered (§1.3). | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.recognition_chain` | countries.yaml | true | KEEP | institution → affiliating university → council is modelled. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.admissions_calendar` | countries.yaml | true | KEEP | State counselling sources are registered. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.fee_disclosure` | countries.yaml | partial | KEEP | Only MH/RJ/KL/TN/MP fee regulators exist, and only Maharashtra is verified. "partial" is the honest value; "true" would be a lie and "false" would hide the one working portal. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.col_basket` | countries.yaml | true | KEEP | City-level basket exists (partly modelled); `weights.col` declares the frame. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.licensure_gate` | countries.yaml | true | KEEP | NCAHP registration is the licensure gate for MLT practice. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.student_work_rights` | countries.yaml | none | KEEP | There is no legal part-time entitlement for students in India; claiming otherwise would fabricate an affordability offset. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `IN.capabilities.outcome_data` | countries.yaml | sparse | KEEP | No mandatory outcome disclosure for health sciences; the sparse evidence is exactly what the corpus shows. | `fmd/seed.py:30-58` (seeded; no logic reads it) |
| `PH/MY/AE/ZA/AU/CA/GB/IE/NZ/US/DE/NL` stubs | countries.yaml | disabled, tier B/C/D | KEEP | Present so the schema never assumes "India == the world"; tier assignments follow the backlog's country tiers. Disabled means out of the crawl/score path. | `fmd/seed.py:49-61` |

---

## 5. `config/exams.yaml`

| Value | File | Current | Decision | Rationale | Code evidence |
|---|---|---|---|---|---|
| `window_semantics.timezone` | exams.yaml | Asia/Kolkata | KEEP | Printed deadlines are IST; the code reads a printed time as IST (no DST). | `fmd/filters/impl.py:600-700` |
| `window_semantics.precision_vocabulary` | exams.yaml | `[day, month]` | KEEP | The filter implements exactly these two: a month-only window never fabricates a day. Adding a third precision without code support would be a lie. | `fmd/filters/impl.py:_window_outcome` |
| `window_semantics.month_precision` / `deciding_date` / `supersession` / `cycles` | exams.yaml | prose policy | KEEP | Matches the implemented behaviour: month precision ⇒ pass before, UNKNOWN inside, fail after; closes is the deciding date; superseded claims never decide; cycle-tagged windows are separated by target year. These are policy statements the filter honours. | `fmd/filters/impl.py:433-700` |
| `neet_ug.used_for_mlt` | exams.yaml | `false` | **CHANGE → `partial`** | The entry's own note says some states (e.g. Rajasthan) use NEET for paramedical UG. `false` contradicts the note; `partial` matches `cuet_ug`'s convention. (Not consumed by code today, but the API and docs expose it.) | `fmd/config/models.py:811-825`, `fmd/seed.py:104-105` |
| `neet_ug.requires_travel` / `remote_options` | exams.yaml | true / false | KEEP | You sit NEET physically at a centre. This *is* consumed: `exam_travel` reads the catalogue by exam id. | `fmd/filters/impl.py:788-850` |
| `cuet_ug.used_for_mlt` / travel | exams.yaml | partial / true | KEEP | Accepted by some deemed/private universities; physically sat. | `fmd/seed.py:95-110`, `fmd/filters/impl.py:788-850` |
| `mht_cet_pcb`, `kcet`, `jenpas_ug`, `ojee`, `eapcet` | exams.yaml | used true, travel true | KEEP | State entrance routes for paramedical seats; travel is real. | `fmd/seed.py:95-110`, `fmd/filters/impl.py:788-850` |
| `merit_class12` | exams.yaml | used true, no exam, no travel, states `[TN, KL, PB, MP, UP, RJ]` | KEEP (VERIFY routes) | Merit-based admission needs no exam travel, so the filter input is right. The state list is a per-cycle route claim: UP also has ABVMU CAHET and RJ uses NEET in some colleges, so routes can coexist. No code reads the list; re-verify each cycle rather than guess. | `fmd/filters/impl.py:788-850` |
| `language_tests` (IELTS/TOEFL/OET) | exams.yaml | declared | KEEP | Overseas expansion only (v1 is India); they are metadata, not v1 filter inputs. | `fmd/config/models.py` (declared; no consumer in v1) |
| `past_papers_policy` | exams.yaml | public repositories only | KEEP | Copyright rule, not a tunable. | no consumer (documentation) |
| `registration: {opens: null, closes: null, sitting_dates: null}` (all exams) | exams.yaml | null | KEEP | Windows are never hardcoded: they are extracted claims per cycle. A null ⇒ UNKNOWN, never "open". | `fmd/filters/impl.py:457-500` |

---

## 6. Residual risks and blocked items

1. **Crawl stage iterates every enabled source.** Even after this change, re-enabling a
   discovery source (`searxng`, `common_crawl_index`) without a code fix would fail the
   crawl. The right fix is in `fmd/orchestrate/crawl.py` (skip sources whose adapter is
   not a crawl adapter, or record unavailable adapters as non-fatal), which is outside
   this config-only scope. Recorded here instead of papering over it.
2. **`institution_domains.last_crawled_at` / `caps_version` are never stamped** in the
   current DB (0 of 1 204 rows), so `recrawl_after_days` and the cap fingerprint are
   inert: every planned domain stays a candidate. The values are right; the stamping is
   the defect.
3. **`nirf_rankings` listing URLs are year-stamped (2025).** They need a human update
   each ranking cycle; the filter can only say UNKNOWN until then.
4. **Dead config kept as declared policy**: `weights.col`, `weights.peer_groups`,
   `filter_policy.budget_uses`, `filter_policy.unknown_blocks_ranking` are loaded but not
   consumed by any code path yet. They are documented policy for stages that do not
   exist; removing them would lose the declared decision without adding anything.
5. **`programme_mapping` medium/affiliated predicates have no producer** in the current
   extraction schemas; they are inert until a schema emits them.
6. **Robots abort rate (~50% of institution domains)** is source-side and cannot be
   fixed by config under invariant 9. The only lever is better discovery of domains that
   serve robots-permitted pages.
7. **457 documents total** is the real bottleneck: caps and weights are not what limits
   the corpus today; discovery/reachability is. The 50/10 caps and 200-domain fan-out
   are sized so they stop being the binding constraint once discovery delivers more
   domains.

## 7. Verification

- `uv run ruff check .` and `uv run ruff format --check` on the changed files.
- `pytest -q` offline (no `DATABASE_URL`) and with
  `DATABASE_URL=postgresql://fmd:fmd@127.0.0.1:5433/fmd`.
- Registry tests updated for the changed values and two new invariants: every enabled
  source has an implemented crawl adapter, and the targeting type-weight keys match the
  stored institution types.
