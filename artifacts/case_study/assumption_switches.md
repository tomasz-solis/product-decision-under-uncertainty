- Policy-defining: each row reruns the policy with one input held at one value.
- The question is what the pick would be if this input were X and every other input kept its range. Correlated inputs are not moved with it.
- Holding an input at one value also removes its uncertainty, so an option can start to clear the guardrails without the highest expected value. The last column says which it was.

| Input | Typical | If it were | The pick becomes | Why |
| --- | --- | --- | --- | --- |
| Extension uptake | 30% | 33% or more | Feature Extension | It is then the only option that clears both guardrails. |
| Failures Stabilize Core removes | 60% | 52% or less | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Checkout failure rate | 10.0% | 7.2% to 7.6% | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Checkout failure rate | 10.0% | 7.2% or less | Do Nothing | It is then the only option that clears both guardrails. |
| Value per extension user | €4.00 | €6.20 or more | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Stabilize Core launch delay | 5.0 months | 7.3 months or more | Feature Extension | It then has the highest expected value. No option clears both guardrails. |