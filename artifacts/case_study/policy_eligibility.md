- Policy-defining: this table decides the recommendation.
- An option stays eligible only if it passes both the downside floor and the regret cap.

| Option | Expected Value | P05 | Downside Slack | P95 Regret | Regret Slack | Eligible | Failure Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stabilize Core | €373,233 | -€360,761 | -€60,761 | €613,541 | €136,459 | no | fails the downside floor |
| Feature Extension | €197,060 | -€420,804 | -€120,804 | €1,045,854 | -€295,854 | no | fails both guardrails |
| Do Nothing | -€104,671 | -€145,374 | €154,626 | €1,417,443 | -€667,443 | no | fails the regret cap |
| New Capability | -€991,538 | -€1,408,501 | -€1,108,501 | €2,389,647 | -€1,639,647 | no | fails both guardrails |