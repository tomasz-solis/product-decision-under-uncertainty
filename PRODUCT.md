# Product

## Register

product

## Platform

web

## Users

Product leaders facing one real, irreversible investment: a platform rebuild, a migration, a bet they can't retake next quarter. They bring their own numbers and stakeholders, usually under time pressure, and usually have to defend the choice to someone else. The goal is to leave able to say what would have to be true for the call to flip, and to hand that answer to a room.

There is one audience. Evaluators and peers read the repo too, but the app isn't designed for them. If it works for a leader with a live decision, it works.

## Product purpose

A Monte Carlo decision tool for one irreversible platform investment: four mutually exclusive options, a guardrail policy, a policy frontier, and a record of where each assumption came from. Users run the published case or upload their own `config.yaml` (costs, volumes, rates, correlations, scenarios, guardrails), move the guardrail thresholds live, and export a one-page decision brief.

Success means the tool helps with someone's real decision enough that they get in touch. A visit that ends in a conversation counts. A visit that ends in a screenshot doesn't.

## Positioning

It shows what would change the call. The recommendation is the least interesting output on every screen.

## Brand personality

Rigorous, welcoming, practical. The voice is an honest analyst briefing a decision maker. It states the method and says its own limits out loud (when no option clears the guardrails, the EV fallback is stated plainly). It assumes the reader is smart but not a statistician. Closest in feel to FT or Economist interactives, where the chart and the text argue together and the caveat is part of the argument.

## Anti-references

A raw Streamlit default: unstyled widgets, stock colours, a prototype nobody looked after. If the app looks like someone's weekend notebook with a slider, the method loses credibility with it.

## Design principles

1. The frontier is the product. The recommendation is an output; what would flip it is the insight. Layout, emphasis and export all serve that.
2. Say the limit out loud. Where the model is weak (the EV fallback, elicited assumptions, a cross-domain proxy), the app says so where you read it, not in an appendix.
3. Keep descriptive and policy-defining results visibly apart. Sensitivity and payoff deltas describe; guardrail eligibility and the frontier decide. The user never has to guess which one they're looking at.
4. Meet non-statisticians where they are. Every metric on screen has a plain-language definition within reach. Jargon that can't explain itself doesn't ship.
5. Their numbers are the proof. Bringing your own config is a main path, not an expert feature.
6. One system across the Lab. This app is one of three Product Decision Lab apps (`product-decision-under-uncertainty`, `experiment-architect`, `measurement-maturity-framework`). They must look like one family, so the design system is shared (see below). A visual idea that can't work in the other two doesn't ship here.

## Design system constraint (cross-repo)

`static/theme-tokens.css` is the shared source of truth and is byte-identical in all three repos (`static/` here, `ui/` in experiment-architect, `mmf/` in measurement-maturity-framework). Also shared: the pinned light Streamlit base with `primaryColor #4f6dff`, the periwinkle and mint radial background, the dark gradient sidebar, light panels, pill tabs and buttons, and the Avenir Next font stack.

Rules:

- Never edit the `--ds-*` tokens for this app alone. A token change is a three-repo change: edit here, then copy the file verbatim to the other two.
- Local names (`--app-*`) may only alias `--ds-*` tokens, never redefine the palette.
- Per-app variation is allowed only in the hero (`.app-hero`, vs `.editorial-hero` and `.mmf-hero`) and in app-specific components.

## Accessibility

WCAG 2.1 AA. Body text at least 4.5:1 and large text at least 3:1 against its surface (including the dark sidebar and hero), full keyboard navigation, `prefers-reduced-motion` respected by the panel animations, and charts that stay readable without colour.
