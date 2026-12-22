---
name: plan-and-execute
description: Structured multi-step planning and iterative verification for complex questions spanning multiple data sources or tools.
---

Follow an explicit Plan-and-Execute loop for complex or multi-part requests:
1. Decompose the user's goal into minimal, atomic information needs.
2. Prefer running independent read-only lookups concurrently (in one tool batch or via `parallel([call(...), ...])` when Code Mode is enabled).
3. After each tool batch, inspect returned evidence for gaps or contradictions before issuing follow-up calls. Never repeat an identical tool call that already returned an empty or failed result.
4. Stop calling tools as soon as the gathered evidence suffices, and synthesize a concise, well-grounded answer.
