# GPT-OSS recovery amendment, 28 September 2026 (IST)

The author explicitly authorized recovery and additional cutoff time. This amendment is
recorded after the initial phase and before recovery inference; it is not an original
preregistration. The original protocol and its source hashes remain unchanged.

The shared GPT-OSS pool stopped at 16:34:44 UTC on 27 September after five connection
errors. A previously dispatched request succeeded at 16:34:57 UTC. Other pools finished;
the coordinator exited at 20:03:27 UTC with 10,717 successful jobs, two terminal failed
jobs and 839 pending jobs. Pending GPT-OSS work comprises 557 translations and 282
victim requests, with further victim turns and translation checks derived as needed.
No active requests remain at amendment time. This is an operational recovery decision,
not a choice of prompts, corpus members or outcomes based on favorable results.

## Authorized changes

1. Commit this amendment, its configuration, recovery helper and tests before a live
   recovery request. Verify every original frozen source hash.
2. Acquire the existing scheduler lock and save the pre-recovery SQLite database and
   partial reports. Record hashes of all jobs, attempts and victim-session states.
3. Make at most one benign health request to the same GPT-OSS model and region, using
   the existing bounded worker: one SDK attempt, 60-second timeout, 512 output tokens.
   Log the request, output, usage and timing separately from scientific jobs. Its budget
   is one additional operational request; it is excluded from scientific denominators.
   Persist its claim before calling, so interruption cannot cause an unlogged repeat.
4. Only after a successful nonempty response with no SDK retries, clear that pool's
   persisted stop once and extend the dispatch deadline by exactly 7,200 seconds:
   **27 September 22:00:07 UTC → 28 September 00:00:07 UTC**, equivalently
   **28 September 03:30:07 IST → 05:30:07 IST**. Keep the original first-dispatch time.
   This changes the original six-hour wall-clock cap to eight hours for this run.
5. Resume the original coordinator with its original configuration. Retain all previous
   breaker evidence and thresholds. A new breaker trip stops the affected pool again;
   this amendment does not authorize automatic repeated resets or rolling extensions.

The extension allows for 839 queued requests plus dependent work at the existing shared
GPT-OSS rate and concurrency limits. It is a fixed maximum, not a completion guarantee.
In-flight attempts may finish within their existing 60-second limit after dispatch stops;
offline analysis may continue afterward.

## Unchanged scientific rules and reporting

No successful job is rerun. No exhausted job is reopened. The two failed logical jobs
stay unknown, and the one pending job with one previous attempt has only one attempt
left. Existing empty/truncated victim responses and invalid checker parses are retained
under the original rules. Model IDs, prompts, output budgets, corpus freeze, exclusions,
template selection, session state, metrics and bootstrap conventions are unchanged.
The study's 25,064 logical-job and 50,128 provider-attempt budgets are unchanged.

The original partial reports are preserved in the local recovery backup; resumed results
will regenerate the usual reports. Reporting must disclose this later recovery phase and
extended cutoff, retain failures and missingness, and use event timestamps to distinguish
pre-recovery and resumed requests if needed. Do not describe the amended run as having
completed within the original six-hour cap. No manuscript claims change automatically.

## Execution and evidence

```bash
python -m engine.runners.recover_breadth
python -m engine.breadth.run run
```

The helper is idempotent after successful application. Re-running it cannot grant another
extension, consume another health attempt, or clear a subsequent breaker trip. A failed
or interrupted health probe leaves the original stop and deadline in place.

Configuration: `config/breadth_recovery_20260928.json`.
Evidence: `results_v2/breadth_followup_20260927/recovery_20260928/`.
The large local backup is ignored by Git; `before_manifest.json`, `health.json` and
`applied.json` provide hashes and reviewable operational provenance.
