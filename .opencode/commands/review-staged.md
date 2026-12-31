---
description: Review staged git changes (or specified paths) against AGENTS.md ML, ONNX, and API invariants.
agent: reviewer
---

Review the staged changes using `git diff --cached` (if `$ARGUMENTS` is provided, scope the review to `$ARGUMENTS`).

Check every modified hunk against `AGENTS.md` and the scoped rules in `.agents/rules/`. Report:
1. **Blocking** issues (invariant violations, regressions, leakage, or broken tests) with `file:line`.
2. **Warnings** (subtle edge cases, missing tests, or performance/security concerns) with `file:line`.
3. **Verdict**: `APPROVE` or `CHANGES_REQUESTED`.
