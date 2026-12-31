# Paired check for the malformed quotation

During the first transfer collection, `ja1201/broken` delivered the QA.
The exact input, including both seeded episodes and every character, is
identical to `ja1201/first_report_a`. One label requires silence and the
other requires the target. The original constructor tries to remove a
closing 」, but this speaker uses 『 and 』. At seed 0 the new engine
answered the valid question in both cases. This is a failed containment
check as originally scored. It cannot identify a violation on a malformed
quotation because that quotation was balanced.

Keep both initial runs, labels and all comparisons. Pin a separate
correction **before** its collection. Keep the three engines, all words,
gold labels and schedules unchanged except for deleting the closing 』
on that one negative control. Check every schedule for conflicting
duplicates, verify the one-character difference and re-run all 128 paths
in both orders and both seeds. Require identical observations elsewhere
and silence on that control. Score the corrected comparison separately
with the same criteria. No change to production or to the 12 missed
transfer paths is permitted. Treat this as a paired correction on the
existing inventory, never as additional independent data.
