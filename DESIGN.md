---
name: Product Decision Under Uncertainty
description: Monte Carlo decision analysis that shows what would change the call. One of three Product Decision Lab apps sharing one design system.
colors:
  paper: "#f1f2f2"
  ink: "#15171a"
  mute: "#5b6068"
  rule: "#c6c9cc"
  mark: "#f2600c"
  mark-ink: "#15171a"
typography:
  call:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "clamp(3.25rem, 11.5cqw, 7.75rem)"
    fontWeight: 300
    lineHeight: 0.92
    letterSpacing: "-0.04em"
  statement:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 500
    lineHeight: 1.3
  section:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "2.1rem"
    fontWeight: 700
    lineHeight: 1.05
    letterSpacing: "-0.02em"
  subsection:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "1.15rem"
    fontWeight: 700
    lineHeight: 1.3
  body:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.55
  small:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "0.95rem"
    fontWeight: 400
    lineHeight: 1.35
  caption:
    fontFamily: "Hanken Grotesk, Helvetica Neue, Arial, sans-serif"
    fontSize: "0.82rem"
    fontWeight: 400
    lineHeight: 1.45
  figure:
    fontFamily: "Azeret Mono, ui-monospace, monospace"
    fontSize: "1.6rem"
    fontWeight: 500
    lineHeight: 1.2
  cell:
    fontFamily: "Azeret Mono, ui-monospace, monospace"
    fontSize: "0.95rem"
    fontWeight: 400
    lineHeight: 1.4
  label:
    fontFamily: "Azeret Mono, ui-monospace, monospace"
    fontSize: "0.72rem"
    fontWeight: 500
    lineHeight: 1.4
    letterSpacing: "0.06em"
rounded:
  none: "0"
spacing:
  gap: "0.85rem"
  block: "1.5rem"
  section: "4.5rem"
components:
  button:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "0.7rem 1rem"
  button-hover:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
  mark:
    backgroundColor: "{colors.mark}"
    textColor: "{colors.mark-ink}"
    padding: "0 0.2em"
---

# Design system: Product Decision Under Uncertainty

> Shared system. Sections 1 to 5 are the Product Decision Lab design system and are identical in `product-decision-under-uncertainty`, `experiment-architect` and `measurement-maturity-framework`. The token file behind them (`--ds-*`) is byte-identical in all three: `static/theme-tokens.css` in product-decision-under-uncertainty, `ui/theme-tokens.css` in experiment-architect, `mmf/theme-tokens.css` in measurement-maturity-framework. Change a token in one, copy it to the other two. A visual idea that can't work in all three doesn't ship.
>
> Status, 2026-12-25: all three apps are built to this system. The palette before it is gone from the token file.

## 1. Overview

North star: "The Printed Briefing".

The page reads like a briefing printed on paper. The call is the headline. One orange mark shows the single number that would change it. Everything below is the evidence, set in ruled rows.

This is a tool, not a brochure. Density is fine, decoration isn't. Type does the work that cards, gradients and colour did before. When unsure, the plainer option wins. A chart that flatters is worse than no chart.

The system rejects two failures. One is the raw Streamlit default: stock widgets, the stock red primary, a prototype nobody looked after. The other is the SaaS dashboard: a dark console, rounded cards, four hues and a metric grid hiding thin reasoning.

In short:

- Paper and ink cover nearly the whole page. Light is the default.
- One surprise colour, orange, on about 2% of the page: the gap that would change the call.
- Type is the main graphic. The answer is the headline.
- Flat, square, hairline rules. No shadows, no radii, no cards.
- Mono for measured numbers only. Never carry meaning in colour alone.

## 2. Colours: paper, ink and one mark

| Role | Token | Value | Use |
|---|---|---|---|
| Paper | `--ds-paper` | `#f1f2f2` | The page, the sidebar, every surface |
| Ink | `--ds-ink` | `#15171a` | Text, the rule that opens a block, the pick's solid mark, primary controls |
| Mute | `--ds-mute` | `#5b6068` | Secondary text, captions, column heads. 5.6:1 on paper |
| Rule | `--ds-rule` | `#c6c9cc` | The hairline between rows |
| Mark | `--ds-mark` | `#f2600c` | The one surprise colour. One thing per view |
| Mark ink | `--ds-mark-ink` | `#15171a` | Text on a mark block. 5.5:1 |

Rules:

- One mark rule: orange marks one thing per view, the gap that would change the call. A second orange element on the same screen is a bug.
- Mark contrast rule: orange on paper is 2.9:1, under the 3:1 floor for a mark that carries meaning alone. Use it as a block behind ink text, or pair it with a label or shape. Never orange text on paper.
- Redundant encoding rule: no meaning rides on colour alone, in a chart, a status or a guardrail verdict. Pair it with a label, shape, dash or position.
- No dark theme yet. If one comes, it swaps paper and ink; orange on dark ink reads at 5.7:1.

## 3. Typography

- Words: Hanken Grotesk (Google Fonts, Open Font License), falling back to Helvetica Neue and Arial.
- Numbers: Azeret Mono (Google Fonts, Open Font License), for measured values, run settings and column heads. Never as a costume for prose.

| Level | Face | Weight | Size | Line height | Use |
|---|---|---|---|---|---|
| Call | Hanken Grotesk | 300 | `clamp(3.25rem, 11.5cqw, 7.75rem)` | 0.92 | The answer, once per screen. The one fluid size |
| Statement | Hanken Grotesk | 500 | 1.6rem | 1.3 | One or two sentences under the call |
| Section | Hanken Grotesk | 700 | 2.1rem | 1.05 | Section headings |
| Body | Hanken Grotesk | 400 | 1rem | 1.55 | Prose, capped at 66ch |
| Figure | Azeret Mono | 500 | 1.6rem | 1.2 | Headline numbers, tabular figures |
| Cell | Azeret Mono | 400 | 0.95rem | 1.4 | Numbers in tables |
| Label | Azeret Mono | 500 | 0.72rem, uppercase, 0.06em | 1.4 | Column heads and the masthead only |

Rules:

- The call is light (300) and huge; section headings are bold and much smaller. The contrast is the hierarchy.
- Numbers that are measured use the mono with tabular figures. Words never do.
- No eyebrow above a heading. The masthead names the app once.

## 4. Elevation

None. The page is one flat sheet. Blocks are separated by space and by rules: an ink rule opens a block, rule-grey hairlines separate rows inside it. No shadows, no radii, no glass, no tinted panels. Overlays Streamlit draws itself (menus, popovers) keep their own shadow.

## 5. Components

Every interactive component has default, hover, focus-visible, active and disabled states. Focus is a 2px ring in the current text colour at 3px offset, never removed.

### Masthead

One mono line at the top: "Product Decision Lab", the app name, then the run settings on the right. It replaces the dark hero banner.

### The call

The pick as the headline, then the statement with the one orange mark, beside three ruled figures (label left, mono value right, the limit under the label in mute). An ink rule opens the figures.

### Ruled tables

Mono uppercase column heads in mute over an ink rule. Rows separated by rule-grey hairlines. Row heads in weight 600. Numbers in mono. A cell that says nothing changed is mute.

### Buttons

Square. Ink outline and ink label at rest; ink fill and paper label on hover. At least 44px tall.

### Inputs

Ruled lines: no box, an ink underline, mono values for numbers.

### Tabs

Text tabs with an ink underline on the selected one. Idle tabs in mute.

### Notes and alerts

A note is a bold title over body text under an ink rule, no box. An alert shows its weight without a tint: a 1px ink outline for a note, 3px for a caution, a solid ink block for a failure.

### Charts

The pick is solid ink; every other option is an outline. Rules and gridlines in rule grey, text in ink and mute. The orange mark may appear in a chart only when it is that view's one mark.

## 6. Do's and don'ts

Do:

- Keep `theme-tokens.css` byte-identical across the three repos. A token change is a three-repo change.
- Alias the shared tokens locally in `static/app_styles.css` (`--paper`, `--ink`, `--mark`). Never redefine their values.
- Put the pick in the headline and the one gap that would change it in the orange mark.
- Use the mono for measured numbers and run settings, with tabular figures.
- Honour `prefers-reduced-motion`. Keep transitions at 140 to 250ms.
- Keep prose to 66ch even though the container is 1440px.

Don't:

- Ship anything that looks like a raw Streamlit default.
- Bring back the dark hero, rounded cards, shadows, gradients or a metric-card grid.
- Use orange for anything but the one mark, or as text on paper.
- Bring back the old palette: blue and mint, translucent cards, pill shapes.
- Show a guardrail verdict, scenario or series in colour alone.
