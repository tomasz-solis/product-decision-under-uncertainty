# Product

## Register

product

## Platform

web

## Users

Product leaders facing one real, irreversible investment call — a platform rebuild, a
migration, a bet they cannot re-take next quarter. They arrive with their own numbers and
their own stakeholders, usually under time pressure and usually needing to defend the
choice to someone else. The job to be done is not "see a recommendation"; it is to walk
away able to say *what would have to be true for this call to flip*, and to hand that
answer to a room.

There is one audience. Evaluators and peers read this repo too, but the app is not designed
for them — if it works for the leader with a live decision, it works.

## Product Purpose

A Monte Carlo decision-analysis tool that frames one irreversible platform investment under
uncertainty: four mutually exclusive options, an explicit guardrail policy, a policy
frontier, and a provenance chain from elicited assumption to recommendation. Users can run
the published case or upload their own `config.yaml` — their costs, volumes, rates,
correlations, scenarios, risk guardrails — move the guardrail thresholds live, and export a
one-page decision brief.

Success is that the tool is useful enough on someone's real decision that they get in touch.
A visit that ends in a conversation is the outcome; a visit that ends in a screenshot is not.

## Positioning

It surfaces **what would change the call**, not just what the model picked. Every screen
reinforces that: the recommendation is the least interesting output on it.

## Brand Personality

Rigorous, welcoming, practical. The voice is an honest analyst briefing a decision-maker,
not a vendor pitching one: it states the method, names its own limits out loud (the
EV-fallback when no option clears the guardrails is said plainly, not buried), and assumes
the reader is smart but not a statistician. Closest in feel to FT / Economist interactives —
editorial numeracy, where the chart and the prose argue together and the honest caveat is
part of the argument rather than a footnote.

## Anti-references

A raw Streamlit default: unstyled widgets, stock primary colours, the look of a prototype
nobody cared about. If the interface reads as "someone's weekend notebook with a slider on
it", the method's credibility goes with it.

## Design Principles

- **The frontier is the product.** The recommendation is an output; what would flip it is the
  insight. Layout, emphasis, and export all serve the flip, not the verdict.
- **Say the limit out loud.** Where the model is weak — the EV fallback, elicited-not-measured
  assumptions, a cross-domain proxy — the interface says so at the point of reading, not in a
  distant appendix. Honesty is the trust mechanism.
- **Descriptive and policy-defining stay visibly separate.** Sensitivity and payoff deltas
  describe; guardrail eligibility and the frontier decide. The user must never have to guess
  which one they are looking at.
- **Meet a non-statistician where they stand.** Every metric on screen carries a plain-language
  definition within reach. Jargon that cannot explain itself does not ship.
- **Their numbers are the proof.** The bring-your-own-config path is not a side feature — it is
  how the tool earns the decision. Keep it a first-class route, not an expert escape hatch.
- **One system across the Lab.** This app is one of three Product Decision Lab surfaces
  (`product-decision-under-uncertainty`, `experiment-architect`,
  `measurement-maturity-framework`). They must read as one family, so the design system is a
  shared contract, not a local choice — see the constraint below. A visual idea that cannot
  travel to the other two does not ship here.

## Design system constraint (cross-repo)

`static/theme-tokens.css` is the shared source of truth and is **byte-identical** in all three
repos (stored at `static/` here, `ui/` in experiment-architect, `mmf/` in
measurement-maturity-framework). Also shared: the pinned light Streamlit base with
`primaryColor #4f6dff`, the periwinkle/mint radial app background, the dark gradient sidebar,
glassy light panels, pill tabs and buttons, and the Avenir Next stack.

Rules:

- Never edit the `--ds-*` tokens for this app alone. A token change is a three-repo change:
  edit here, then copy the file verbatim into the other two.
- Local names (`--app-*`) may only alias `--ds-*` tokens, never redefine the palette.
- Per-app variation is allowed only in the branded hero (`.app-hero`, vs `.editorial-hero` and
  `.mmf-hero`) and in app-specific components. Everything else stays in the family vocabulary.

## Accessibility & Inclusion

WCAG 2.1 AA. Body text ≥4.5:1 and large text ≥3:1 against its surface (the dark sidebar and the
dark hero included), full keyboard navigation, `prefers-reduced-motion` honoured by the panel
entrance animations, and charts that stay readable when colour is unreliable.
