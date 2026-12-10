# Deviations

Changes to `prereg.md` after sign-off, each with date, reason and the user's approval.
Before sign-off, differences between SKILL.md and the real files are logged in STATUS.md.

Signed off 2026-12-09, commit 358d58b.

## 1. "Passed at" records the strictest level a test clears (2026-12-10; reporting only)

**What changed:** `study1.py` `primary()` and the report's interval column. The graphical procedure (prereg section 8)
is unchanged: same graph, same starting weights, same intervals, same pass or fail for every test.

**Why:** the code checked the tests in a fixed order (B->A first) and recorded each at the level it had when it was
checked. A->B's controls test was reached only after B->A had passed its weight on, so it was recorded at 95%,
though its 97.5% intervals already lie above 0 (vs random +0.015..+0.157, vs unrelated +0.018..+0.160). Checked in
the other order it is recorded at 97.5%. The prereg says each controls test starts at 97.5%; the record should not
depend on an arbitrary check order. Found by Claude after the main run, while explaining the results to the user.

**Now:** the procedure runs in every check order on the same graph; the code asserts that every order gives the same
pass set (it does: this is a property of the procedure) and records each test's strictest level. The report shows a
95% interval only for a test that did not clear 97.5%.

**Effect on the main run (WildGuard stage, rerun 2026-12-10):** A->B controls 95% -> **97.5%**. Unchanged: B->A
controls 97.5%, B->A refusal 97.5%, A->B refusal 95% (its 97.5% interval reaches -0.003: it does need B->A's
weight). All intervals and every other number identical to the first run (seeded bootstrap; checked). The hand
scoring uses the same `primary()`, so it gets the same rule.

**Approved by the user** 2026-12-10 ("yes fix the report and log it"), before any hand label existed.
