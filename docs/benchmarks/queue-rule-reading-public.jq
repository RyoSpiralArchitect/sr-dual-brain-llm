def usage:
  {admissions, tokens: (.usage | map_values(.known_total)), missing: (.usage | map_values(.missing_admissions))};
def results:
  {observed, exact, wrong_to_exact, exact_to_nonexact, calls, vs_solo, vs_reference,
   cost: (.cost | usage), solo: (.solo | {exact, wrong_to_exact, exact_to_nonexact, cost: (.cost | usage)})};
{policy, source, fixture_sha256, model, effort, completion_tokens, seconds, planned, physical_cap,
 complete, prior_ids_checked, receipts, criteria, passes,
 panels: [.panels[] | {panel, status, stop_reason, fixture_sha256, journal_sha256, receipts,
   rows: [(.rows // [])[] | {case_id, group, draft, wrong_fields, stop_reason, read, usage_consistent,
      stage_count: ([.stages[] | select(.admitted)] | length),
      transport_failures: [.stages | to_entries[] | select(.value.admitted and .value.transport != "returned") |
         {stage: .key, transport: .value.transport, http_status: .value.http_status}],
      arms: (.arms | map_values({grade, solo, reason, uses})),
      historical: (.historical | map_values({grade, solo, reason}))}]}],
 pooled: (.pooled | {recorded, paired, drafts, grammar_shortcuts, combined_substitutions, reading,
    physical, usage_mismatches, arms: (.arms | map_values(results)),
    historical: (.historical | map_values({observed, exact, missing, calls, vs_reference})),
    by_group: (.by_group | map_values({recorded, paired, drafts,
       arms: (.arms | {reference, combined} | map_values({observed, exact, wrong_to_exact, exact_to_nonexact, calls}))}))})}
+ (if .inventory_sha256 then
     {panel_sizes, panel_sha256, inventory_sha256, history_sha256, previous_journal_sha256, previous_source,
      panel_results: [.panels[] | select(.summary) | {panel, interruption,
        summary: (.summary | {recorded, paired, drafts, physical, reading, arms: (.arms | map_values(results))})}],
      reasons: (.pooled.arms | map_values(.reasons))}
   else {} end)
