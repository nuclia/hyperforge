---
name: citation-grounded-answer
description: "Strict source-grounding and two-level markdown footnote citation formatting ([1] -> [1]: block-AA) for retrieved context blocks."
---

Base every factual claim strictly on retrieved tool contexts and cite sources with two-level markdown footnotes when block IDs (such as `block-AA` or `block-AA-0`) are present:
1. In the answer body, cite using bracketed Arabic numerals in order of first appearance: `[1]`, `[2]`, etc. Separate multiple citations with a space: `[1] [2]`.
2. Reuse the same number whenever citing the same block again.
3. End the response after a blank line with one mapping per line (`[1]: block-AA`), with no heading and no unreferenced blocks.
4. State clearly if the retrieved evidence is insufficient rather than guessing.
