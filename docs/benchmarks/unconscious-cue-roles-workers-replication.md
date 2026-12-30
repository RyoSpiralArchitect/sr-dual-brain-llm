# Checking the ordinary worker captures

The first ordinary-worker series ran both source orders and each
schedule sequentially in a fresh session per path. The file names
encode the hash seed. The first captures include the engine and fixture
fingerprints but lack the hash seed in the JSON envelope. The first
direct compact capture at seed 0 already matched an independent run of
the integrated CLI byte for byte.

Retain the original serial captures. Run the same schedules again with
in-band seed, panel and concurrency metadata. Permit independent
nonpersistent sessions to overlap for this reproduction only. Preserve
turn order, repeat, source order within a path, model delays, public
session call, local workers, transport guard, full workload, deposits
and scoring. A slot never holds two sessions at once. Preserve canonical
row order and a common process-wide network guard until all owned tasks
have exited. The default CLI remains serial.

Require each original file to match the corresponding second capture
after dropping **only** the new envelope metadata. Reject a missing
observation, unexpected seed, changed digest or nonzero network audit.
Check the entire original row including planning, delivery, incidental
source identity, marker exposure and later release. This is a
repeatability check, with no speed or independence claim. Publish and
diagnose any difference. Results refer to the local fallback responses
and selected evidence. Hash seeds vary Python hashing. They do not fix
the artificial response delays or sample model answers.
