# Decision summary

The current published result in one page. The case is synthetic: inputs are set by judgment, and there is no real company behind them. For assumptions, formulas and the evidence workflow, see [README.md](README.md).

## Recommendation

<!-- GENERATED:EXEC_SUMMARY_RECOMMENDATION:START -->
- Recommendation: **Stabilize Core**.
- Policy: `guardrailed_expected_value`.
- Why: No option clears both guardrails, so the policy falls back to expected value.
- Best excluded alternative: **Feature Extension**.
- Expected-value comparison: the selected option leads **Feature Extension** by €176,174.
- Published run: `20,000` worlds, seed `42`, annual volume `250,000`, horizon `2` years, discount rate `8%`, declared model version `6.0.0`.
<!-- GENERATED:EXEC_SUMMARY_RECOMMENDATION:END -->

## Default run

<!-- GENERATED:EXEC_SUMMARY_RESULTS:START -->
| Option | Expected Value | P05 | Median | P95 |
| --- | --- | --- | --- | --- |
| Stabilize Core | €373,233 | -€360,761 | €326,965 | €1,268,354 |
| Feature Extension | €197,060 | -€420,804 | €156,314 | €944,158 |
| Do Nothing | -€104,671 | -€145,374 | -€102,378 | -€69,716 |
| New Capability | -€991,538 | -€1,408,501 | -€1,001,211 | -€539,891 |
<!-- GENERATED:EXEC_SUMMARY_RESULTS:END -->
