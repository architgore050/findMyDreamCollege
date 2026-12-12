-- 0017 frontier document role.
--
-- Discovery already knows what a ref is: the health-university adapter emits
-- its college-list page as ``inventory`` and its affiliation PDFs as
-- ``evidence``; the UGC inventory payload is ``inventory``. That declaration
-- was carried in ``DocumentRef.metadata`` and then dropped when the ref was
-- enqueued, so the crawler re-classified the fetched bytes and a college list
-- could become "exam notification evidence" because of a URL token.
--
-- ``document_role`` persists the declaration on the frontier row so
-- ``fmd.plan.roles.role_for`` can honour it. NULL means "not declared" (every
-- pre-existing row and every adapter that does not emit one) and keeps the
-- previous content-based classification, so this is forward-only and additive.

ALTER TABLE crawl_frontier
    ADD COLUMN IF NOT EXISTS document_role text;
