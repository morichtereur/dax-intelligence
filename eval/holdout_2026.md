# Test on reports the search has never seen

Written on 22 December 2026, before the text of these reports was read or indexed.

The 53 questions in `gold_pages.json` were written while the search was being fixed. This test asks
whether the same system works on reports that were published afterwards.

**Reports.** Siemens, Infineon and Siemens Energy for fiscal 2026. They are the only three of the
fifteen companies that had published when the test was planned.

**Fixed before the test.** Search, limits, prompt, chunking and citation check as in commit
`3b956b2`. Model: gpt-oss-120b on Databricks. Nothing in `app/` or `pipeline/` changes until the
result is recorded.

**Questions.** Fifteen, five per report. They are written from the pages of the report. The search is
not used to find or choose them. Each has one answer that is printed in the report.

How the pages were chosen, added on 23 December 2026 before the run: two questions per report ask for
headline figures from the management report, like most of the 53. The other three come from pages
drawn at random (`random.Random(2026).sample`, pages with more than 1,500 characters), in the order
drawn, skipping pages without a single clear fact. Skipped: Siemens Energy p.39 and p.91.

**One run.** The model is asked once per question. The result is published whatever it is. If a
question turns out to be wrong, it stays in the list with a note, and both counts are shown.
