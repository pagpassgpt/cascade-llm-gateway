# Cascade architecture

Cascade is a single-process async gateway with pluggable storage. Every inference request walks the same pipeline so auth, limits, budgets, cache, routing, and billing stay consistent for streaming and non-streaming traffic.

## Request pipeline

1. **Authenticate** the virtual key. Keys are stored as SHA-256 hashes; the raw secret is returned only at creation time.
2. **Authorize** the team model allowlist.
3. **Guardrails** redact or vault PII, run a prompt-injection heuristic, and enforce prompt-size / max-token caps.
4. **Rate limit** RPM and TPM with atomic token buckets. A TPM rejection refunds the RPM token after applying any pending refill.
5. **Reserve budget** in integer microdollars against the team hard limit, and optionally the virtual-key limit.
6. **Exact cache lookup**, then **semantic cache lookup**, for deterministic (`temperature == 0`) non-streaming requests. Exact-cache keys include the team id so one tenant cannot read another tenant's completion.
7. **Singleflight** coalesces identical in-flight deterministic requests within a team and model. Waiters re-read the shared result after the lock disappears so a finished leader is not recomputed.
8. **Route** through the alias chain: skip open circuits, optionally hedge, fail over on retryable or provider-auth errors. Bandit routes order arms from discounted posteriors.
9. **Reconcile** actual token cost, emit soft-budget events, record metrics and the request log. Shadow targets, when sampled, run after the primary response is ready.

Streaming uses the same pre-flight path. If a provider drops after partial tokens, Cascade keeps the client SSE connection open, sends a continuation prompt containing the emitted prefix, and streams the remainder from the next healthy target.

## Storage

`MemoryStore` and `RedisStore` implement the same contract.

- Token buckets and budget reserve/reconcile run as Redis Lua scripts so concurrent gateway replicas cannot oversubscribe a limit.
- The memory adapter uses an asyncio lock and the same integer micro-token / microdollar arithmetic, which keeps tests faithful without Redis.
- Singleflight uses `kv_setnx` so replicas share one upstream call for the same in-flight key.

Money is stored as integer microdollars (`1 USD = 1_000_000`) to avoid floating-point drift under concurrency.

## Routing

A route alias maps to an ordered list of `(provider, model)` targets.

- `priority` keeps config order
- `cost` sorts by `cost_weight`
- `latency` sorts by EWMA latency
- `bandit` uses discounted Thompson sampling or UCB1 over a multi-objective reward of success, answer quality, normalized latency, and cost

Bandit arms keep Beta posteriors with cold-start priors, exponential decay for non-stationary providers, optional epsilon exploration, and unseen-arm probing. `/admin/bandit` and Prometheus expose posterior means, quality estimates, pull counts, reward, and regret. Callers can submit a delayed `0.0`–`1.0` score to `/v1/feedback` for a `request_id`.

Error classification:

- `400`/`404`/`422` — client error, no failover, no circuit trip
- `401`/`403` — provider auth failure, failover and trip the circuit
- `429`/`5xx`/timeouts/network — retryable, failover and trip the circuit

Circuit breakers move `closed → open → half-open → closed` using a sliding failure window, a recovery timeout, and limited half-open probes.

Hedging starts the secondary target if the primary has not finished within the TTFT budget. The loser is cancelled. If the primary fails before the hedge timer, the secondary starts immediately.

When a target declares a smaller `context_window` than the prompt, Cascade compacts middle turns, preserves the system prompt and the latest turn, repairs consecutive same-role messages, and sets `X-Cascade-Compressed: true`.

## Semantic cache

After an exact-match miss, deterministic requests are embedded with a local hashed character n-gram encoder, or with a configured provider embeddings endpoint. Lookup is cosine similarity inside a `team:model` namespace, with TTL, LRU capacity, and a default threshold of `0.92`. A slot-invariance guard then compares numbers, currencies, percentages, dates, negation polarity, and named entities or quoted literals. A candidate above the cosine threshold is rejected when any of those slots differ, which stops near-duplicate prompts such as `$10` versus `$20` from sharing an answer. Vaulted PII responses are not cached because the vault is request-scoped.

## PII vault and injection heuristic

Default PII mode remains one-way redaction. `pii_mode: vault` replaces emails, phones, SSNs, API keys, and Luhn-valid card numbers with typed placeholders such as `<EMAIL_1>` before the upstream call, then rehydrates JSON responses, SSE content deltas, and streamed tool-call arguments. The stream rehydrator holds a trailing fragment so a placeholder split across chunks is restored before it reaches the client. An incomplete placeholder at end of stream is emitted as-is because the original value cannot be reconstructed.

The injection heuristic can `log`, `tag`, or `block`.

## Shadow traffic

A route may set `shadow_targets` and `shadow_sample_rate`. Sampled requests are copied to those targets on a bounded background queue. The primary caller does not wait. `/admin/shadow/stats` records latency delta, cost delta, token delta, and lexical/semantic similarity.

## Providers

Each adapter speaks the upstream API and returns OpenAI-shaped payloads.

- OpenAI / Groq / vLLM / Ollama: native pass-through with model rewrite
- Anthropic: Messages API translation, including tool use and SSE event mapping
- Gemini: `generateContent` / `streamGenerateContent` translation
- Mock: deterministic completions, token and tool-call streaming, continuation replies, embeddings, and chaos hooks

If a real provider key is absent, the adapter serves mock traffic so a clone of the repo is immediately demoable.

## Invariants the tests lock

- A token bucket never exceeds capacity and never grants more burst takes than capacity when refill is zero
- Concurrent budget reservations never push `spent + reserved` over the hard limit
- Circuit state is always one of closed / open / half-open
- SSE encoding round-trips for payloads without raw CR/LF ambiguity
- Non-retryable client errors short-circuit the failover chain
- Cache keys are stable under JSON key reordering and never cross team boundaries
- A token-bucket refund applies pending refill before crediting tokens
- Bandit reward stays in `[0, 1]` and a high-quality arm outranks a cheap arm that returns wrong answers
- Semantic cache hits require the configured cosine threshold, pass the slot-invariance guard, and never cross team or model namespaces
- Vault placeholders rehydrate after arbitrary SSE chunk splits, including tool-call argument streams
- Mid-stream recovery preserves the already emitted prefix and finishes the client stream
- Compacted prompts keep the system prompt and latest turn, and fit the target token budget when that budget can hold both
- Identical concurrent `temperature == 0` requests share one upstream call

## Observability

Each request can emit spans for auth, rate limit, budget, cache, and provider hops. Prometheus metrics cover latency, TTFT, TPOT, failovers, circuit state, rate-limit and budget rejections, cache savings, token throughput, team spend, bandit posteriors and quality, semantic-cache similarity and guard rejections, shadow divergence, mid-stream recoveries, singleflight coalescing, and context compaction.

## Design Decisions & Trade-offs

**Thompson Sampling vs UCB1.** Thompson sampling draws from each arm's Beta posterior, so exploration follows uncertainty and usually adapts quickly after a provider recovers. UCB1 is deterministic given the pull counts and is easier to explain in an incident review, but it can keep probing a recovered arm more mechanically. Cascade exposes both and lets a route pin `bandit_algorithm`.

**Non-stationary decay.** Provider quality and latency drift. Each observation discounts historical alpha/beta mass toward the cold-start prior before adding the new reward. Decay `0.98` forgets slowly enough to stay stable on healthy traffic and quickly enough to notice a mid-run `429` or latency spike. The cost is a slightly noisier ranking right after the shock.

**Redis Lua atomicity and double-spend prevention.** Token-bucket takes and budget reserve/reconcile run as Lua scripts, so two gateway replicas cannot both spend the last token or the last microdollar. Money stays in integer microdollars. The memory store uses the same arithmetic under an asyncio lock so tests stay faithful without Redis.

**Mid-stream SSE recovery.** If a provider drops after the client has already received tokens, Cascade keeps the SSE connection open and asks the next healthy target to continue from the emitted prefix. The client sees one stream. The trade-off is a continuation prompt that can slightly change style after the cut, plus a prefix filter that holds tokens until it knows the fallback did not repeat them.

**Semantic cache false-positive prevention.** Hashed character n-grams make `"... at 10 dollars ..."` and `"... at 20 dollars ..."` look almost identical (cosine ≈ 0.96). The slot-invariance guard rejects a hit when numbers, negation, or entities differ, even above the `0.92` threshold. Genuine paraphrases that keep those slots still hit. The guard is conservative: a harmless wording change that introduces a new capitalized name can miss the cache.

**Hedging cost trade-offs.** Hedging starts the secondary target when the primary misses its TTFT budget, then cancels the loser. Tail latency drops. The extra call costs tokens whenever the hedge fires, so Cascade leaves hedging off on cheap aliases and on by default only for `smart-default`.

**Comparison with LiteLLM.** LiteLLM is a broad provider SDK and proxy with a large model catalog. Cascade is a smaller gateway focused on the control-plane problems around that hop: team budgets, Redis rate limits, circuit breaking, semantic-cache guards, quality-aware bandits, PII vaulting, and shadow comparison. Teams that already standardize on LiteLLM can still put Cascade in front when they need those controls; Cascade is not trying to replace LiteLLM's catalog.

**Scaling to 10k concurrent users.** The process is async and mostly I/O bound. At that concurrency the bottlenecks are Redis round-trips, provider TTFT, and memory for in-flight streams, not Python request parsing. Horizontal replicas share Redis for limits, budgets, exact cache, and singleflight. Semantic cache entries are currently process-local, so a large fleet should treat semantic hits as a per-replica optimization or move the index to a shared vector store. Bandit posteriors are also in-process; a multi-replica deployment should pin a route to one trainer or periodically merge arm snapshots.
