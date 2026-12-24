# Phase 9.3 · development benchmark diagnostics

The completed paired run is in
`data/evaluation/iam-v2/development/model-comparison/20261218T201136-261670Z/`.
Its original `model-comparison.json` SHA-256 is
`68970dfbaa51dfdd8cbca0ca0bbcba7f35da3831fd0e720ab8a03d1d9c9771f0`.
This analysis uses the saved requests, responses, measurements and pinned
development captures. No new inference or independent labeling was performed.
The earlier single local repetition is excluded.

## Why hosted wall time reached 51 seconds

The runner executed local then hosted for each pair. The hosted client started
its wall clock **before** waiting for the previous hosted start plus 61 seconds.
Time already spent on the preceding hosted request, saving reports and running
the next local case consumed part of that interval. Only the remainder was
slept. The first hosted execution took 0.338 s. Subsequent ones included pacing.
All 18 hosted calls had one attempt each, with no 429 or retry.

For each hosted execution subtract the sum of its `attempt_latency_s` values
from its transport `wall_s`. The median residual was **50.207 s** over 18 calls.
It was under 0.00001 s on the first call and 36.883–58.919 s thereafter.
The wait is the only programmed delay inside this interval. As a cross-check,
adding each subsequent residual, previous attempt and current local execution
accounts for about 61 seconds before allowing for work between calls.
The residual includes scheduler and bookkeeping overhead. Exact sleep time
was not instrumented. The hosted queue median was 0.309 s on successes.

### Historical medians in seconds

| Measurement | Qwen3 4B via Ollama | GPT-OSS 120B via Groq |
|---|---:|---:|
| End to end, all 18 executions each | 8.028 | 51.192 |
| End to end, same 17 pairs with two responses | 6.738 | 51.400 |
| Successful client attempt, including response handling | unavailable | 0.802 |
| Provider total as reported | 7.992 | 0.197 |
| Load | 0.00565 | unavailable |
| Queue | unavailable | 0.309 |
| Prompt | 0.659 | 0.0269 |
| Generation | 5.746 | 0.1715 |
| Separate validation and exact pacing | unavailable | unavailable |

Provider rows use all available observations, 18 local and 17 hosted.
The hosted attempt median across all 18 including the 400 was 0.735 s.
Local load on the first call was 5.095 s. Ollama's provider total includes
loading. Groq reports prompt plus completion as total, with queue separate.
Ollama's client timer also covered model checks and token budgeting.
The old hosted attempt included connection setup, response handling and schema
validation. No matched HTTP-only comparison or isolated network cost can be
reconstructed. Component medians do not add to a median wall time.

### Measurement changes for future runs

- `latency_s` covers prepared case execution through the application result,
  including validation, pacing and retries. Retrieval, shared tokenizer preflight,
  preparing the pair, offline reference inspection and file writes are outside.
- `rate_limit_wait_s` times actual pacing sleeps, including retry waits.
  `request_s` accumulates client chat request time through envelope decoding
  across attempts, excluding spacing and structured answer validation.
  A failed attempt contributes elapsed time through failure handling.
  The original hosted attempt durations remain available.
- `schema_validation_s` times structured decoding and schema validation.
  `result_validation_s` covers processing after provider return, including
  applying decision rules, citation checks and serializing the result.
  Neither estimates semantic review time. Missing measurements stay unavailable.
  Summary medians use seconds, converting local nanoseconds. Provider phases
  overlap request timing. The per-run measurements retain native provider units.
- Scheduled runs, distinct cases, application abstentions, validated abstentions
  and failures are separated. Local chat attempts are counted. A provider
  request quota error is no longer mistaken for a context overflow. A rejected
  nonempty answer selection or failed full-review validation counts as a
  technical failure. No assessment decisions or retrieval rules changed.

## CMU PR.AA-02 HTTP 400

Retrieved repetition 3 failed after one 0.668 s attempt. **The original
response body was not retained.** There is no returned structured response,
token usage, finish reason or provider error code to establish the cause.
The application returned INSUFFICIENT_EVIDENCE as a safety fallback.

The saved request hashes recomputed correctly. The three retrieved CMU
requests differed only by the random scope value. They used the same 35 lines,
four questions, instructions and strict Decisions schema. The schema requires
all fields and closes both object types. The first two calls accepted that
schema, including its nested decision reference and string constraints.
There is no evidence of a persistent schema incompatibility. The transport
specified GPT-OSS 120B, low reasoning effort, temperature zero, non-streaming
JSON schema output and a 1,024-token completion cap.

The shared Qwen estimates were 2,308, 2,307 and 2,308 of 4,096, including
schema, 128 framing tokens and the completion reserve. Groq reported
1,202/247 and 1,203/236 prompt/completion tokens on the two successes.
The estimate cannot establish native usage for the failure. Structured
generation failure, a provider constraint or token exhaustion remain
unconfirmed. A fresh call could not recover the lost diagnostic.

Future 400s get one attempt. The client reads a bounded error body and retains
only allowlisted type, code and parameter categories and whether a failed
generation field was present. It discards free text, unknown values, headers
and generated content from error diagnostics. The 61-second spacing, 48-attempt
cap and bounded 429 handling remain in force.

## Outcomes and evidence

Seven distinct development cases on two policies, three repetitions each,
give 21 scheduled runs per model. Retrieved and full versions of an outcome
are related conditions. Repeated executions measure consistency only.

| Case | Qwen3 4B | GPT-OSS 120B |
|---|---|---|
| CMU exception approval | 3 answers, E2 | 3 answers, E2 |
| CMU password length | 2 empty selections, 1 rejected selection | 3 empty selections |
| CMU last review | 3 answers, E7 | 3 answers, E7 |
| Texas State PR.AA-03 retrieved | 3 SATISFIED proposals | 3 abstentions, hardware unresolved |
| CMU PR.AA-02 retrieved | 3 rejected selections | 2 abstentions, 1 HTTP 400 |
| CMU PR.AA-02 full | 3 abstentions with blockers | 3 abstentions without blockers |
| Texas State PR.AA-03 full | 3 preflight refusals | Same 3 shared refusals |

| Technical observation | Local | Hosted |
|---|---:|---:|
| Schema-valid responses / calls | 18/18 | 17/18 |
| Resolved IDs and exact quotations / references | 59/59 | 18/18 |
| Obligation IDs covered / expected on executed assessments | 33/33 | 29/33 |
| Complete obligation sets / assessment calls | 9/9 | 8/9 |
| Complete CMU segment inventories reported | 3/3 | 3/3 |
| Substantive application outputs | 9 | 6 |
| Validated abstentions | 5 | 11 |
| Validation rejections | 4 | 0 |
| Provider failures | 0 | 1 |
| All application abstentions including failures | 9 | 12 |
| Reported prompt / completion tokens | 15,043 / 1,998 | 16,880 / 2,862 |

Counts include repeated references and rejected proposals. The 400 accounts
for four unavailable obligation IDs and has unknown token consumption.
Tokenizers differ and hosted completion usage can include reasoning.
The historical local API-attempt counter was unpopulated. All 18 local
responses have usage. Neither valid JSON nor literal citations prove support.

### Failure analysis

- **Texas State, retrieved.** The same ten chunks supplied 34 lines to both
  models. O3 explicitly asks about authenticating hardware in its own right.
  In all three local runs E4 concerns limited access for individuals, E18
  identifies the account owner and E33–34 describe credentials for that
  owner. The model treated these as device authentication. This is a reasoning
  error despite exact quotations. The gate accepts three supported statuses
  with valid citations and cannot verify entailment. E6 addresses system
  service accounts. E32 defines MFA and alone does not establish required use.
  Hosted responses left O3 unresolved, consistent with the available text.
  That uncertainty also precludes a confirmed partial finding on this path.
  Retrieval supplied near matches. No missed controlling device clause has
  been demonstrated, and these passages cannot establish document-wide absence.
- **CMU.** Retrieved and full conditions contained the same 35 lines across
  nine segments in different order. The four questions cover verification,
  credential binding and the interaction context for both. The policy refers
  to additional procedures but gives no direct steps for those obligations
  in the captured text. There is no evidence of lost lines in retrieval.
  All three local retrieved proposals attached IDs to UNRESOLVED, violating
  the empty-ID rule. The gate rejected them. Both full runs across all
  repetitions reported every segment yet left all obligations unresolved.
  Coverage alone cannot convert uncertainty into NOT_ADDRESSED.
- **Questions.** E2 names the approving office and E7 supplies the date next
  to its label in their respective inventories. The password candidates gave
  no numeric length. Local repetition 1 returned the wrong scope and all 13
  lines. The scope check rejected it. The other five responses selected none.
- **Context.** Reconstructing the serialized policy input gave 42,507
  characters for Texas State and 4,466 for CMU. Texas State exceeded the
  12,000-character application gate before Qwen token counting. No prompt,
  model abstention or hosted error exists for those runs. All dispatched
  pairs had shared estimates between 1,583 and 3,049 tokens.

These are AI-assisted diagnostics. The three unsupported local outcomes
repeat one failure case. Independent semantic accuracy remains unmeasured.

## Human review

The [completed assisted review](FINAL_REPORT.md#completed-development-review) is recorded separately. The following describes the original protocol.

The local blinded worksheet `model-comparison-review.md`
uses the original anonymous mapping. The offline generator checks the run
digest and compares saved inventories to pinned development sources and
cached retrieval results. It preserves original source whitespace, including
one normalized double space in unselected Texas State E13.

1. Keep the key and diagnostics separate from the worksheet. Disclose prior
   exposure. The original reviewer cannot regain independence by blinding.
2. Review **21 distinct response groups** across six cases. The 35 returned
   proposals include four rejected selections. Only identical proposals with
   the same outcome and scope-match status share fields. Preserve each run ID.
   The failed request and six refused slots have no proposal to judge.
3. Record evidence relevance, supported and unsupported obligations, conflicts,
   answer or abstention justification and rationale before unblinding. Keep
   provider errors and refusals separate. Report results by case, with variation
   across repetitions. Retain the unedited run and a separate reviewed copy.
4. For independent evaluation, freeze the rubric and configuration first. Use
   an unexposed reviewer and separate held-out documents in a later authorized
   evaluation. No held-out documents or judgments were used here.
