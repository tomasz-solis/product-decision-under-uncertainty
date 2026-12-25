- Policy-defining: each row reruns the policy with one input held at one value.
- The question is what the pick would be if we learned that input for certain.
- Learning an input also removes its uncertainty, so an option can start to clear the guardrails without the highest expected value. The last column says which it was.

| Input | Typical | If we learned it is | The pick becomes | Why |
| --- | --- | --- | --- | --- |
| Extension uptake | 30% | 33% or more | Feature Extension | It is then the only option that clears both guardrails. |
| Failures Stabilize Core removes | 60% | 52% or less | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Checkout failure rate | 10.0% | 7.6% or less | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Checkout failure rate | 10.0% | 7.2% or less | Do Nothing | It is then the only option that clears both guardrails. |
| Value per extension user | €4.00 | €6.20 or more | Feature Extension | It then has the highest expected value. No option clears both guardrails. |
| Stabilize Core launch delay | 5.0 months | 7.3 months or more | Feature Extension | It then has the highest expected value. No option clears both guardrails. |