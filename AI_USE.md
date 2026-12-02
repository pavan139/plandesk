# AI use in this repository

This file says what AI tools did here, so a reader can judge the work.

## The NIST rework (December 2026)

- **Direction and decisions (author):** moving PlanDesk off IRS retirement publications onto NIST guidance, choosing the six documents, setting the goal of "nothing unverified reaches the user", and accepting each change.
- **Code (AI-assisted, Claude Code):** the edition registry (`editions.py`), corpus cleaning, edition-aware retrieval, the quote and number guards with one repair turn, the evaluator (Wilson intervals, dev/test split, wrong-edition and forbidden-value checks), and the offline tests.
- **Eval questions (AI-drafted, machine-checked):** AI agents drafted the questions in `evals/questions.jsonl`, and a separate adversarial AI reviewer checked each one against the source text. CI then checks that every expected value appears verbatim in a chunk of the gold edition (`test_every_gold_value_is_stated_in_a_gold_edition`). Any answer key that is not grounded in the documents fails the build.
- **Numbers:** every figure in the README and `evals/REPORT.md` comes from a recorded run in `evals/results/`, and CI re-scores those runs offline (`test_recorded_results_rescore_to_saved_summary`). Prompts and retrieval settings were tuned on the dev split only. The headline is the held-out test split.

The tests that guard the claims, in `tests/test_offline.py`, should be changed only on purpose and in a reviewed commit.
