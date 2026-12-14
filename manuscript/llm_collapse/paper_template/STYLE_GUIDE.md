# Writing Style Guide

**How to use (humans):** read Sections 1-4 once, then keep Section 5 next to you while drafting each part.
**How to use (AI models):** treat this file as instructions. Fill the slot formulas in Section 5 exactly in the
order given, follow the sentence rules in Section 3, keep the terminology in Section 7 fixed, and never
invent numbers — leave `<placeholders>` where experimental values belong. The LaTeX skeleton in this
folder (`main.tex` + `Sections/`) carries the same instructions as `% [STYLE]` comments at each slot.

---

## 1. Voice at a glance

- **Person:** first person plural for our work (*we introduce*, *our algorithm*, *our approach*).
  Passive voice only for computations and transformations (*is computed*, *are replaced*, *is identified*).
- **Tense:** present tense for claims, mechanisms, and general facts. Past tense only for specific
  experimental observations (*We found...*, *we saw...*, *was achieved*).
- **Register:** plain technical English. Short declarative sentences (15-30 words), with an occasional
  short punch sentence for emphasis (*Thus, the opportunities for model reduction are limited.*).
  Conversational signposts are allowed and characteristic (*The idea being that...*,
  *the rest of this section walks through those details*).
- **Posture:** confident about our results, honest about limits. Every design choice comes with its
  reason. Negative results are reported and reframed as evidence the method behaves correctly.
- **No hype.** Never *groundbreaking*, *paradigm-shifting*, *proves*, *always*, *perfect*.
  Use *novel* at most once per paper. Claims are hedged with *generally*, *commonly*, *in many cases*,
  *suggests that*, *which is not surprising given*, *near-lossless*, *significant*.

## 2. Signature phrases (voice markers — use them)

| Phrase | Where it is used |
|---|---|
| "This however leads to `<cost>`, and strains `<resource>`." | abstract / intro, after the setup sentence |
| "The idea being that..." | method, informal intuition after the formal statement |
| "Our approach is similar, but we `<difference>` and `<difference>`." | related work contrast |
| "In contrast, we `<our choice>`, allowing `<benefit>`." | related work contrast |
| "That is, `<restatement>`." | any section, to clarify the previous claim |
| "The actual process of `<X>` is more complicated than this description, and the rest of this section walks through those details." | end of method overview |
| "(This is an arbitrary `<choice>`, but based on trial and error is an effective choice.)" | method, honest parenthetical |
| "NOTE: `<critical caveat>`." | experimental setup, one critical caveat |
| "Interestingly, we saw `<surprise>`." | results, unexpected observation |
| "These results confirm that `<claim>`." | end of a results narrative |
| "which is not surprising given `<reason>`" | results, expected outcome |
| "Our algorithm is also self-limiting in a desirable sense: `<behavior>`." | conclusion |
| "Our work occupies a distinct position in the `<field>` landscape." | conclusion, positioning paragraph |
| "Due to space limitations, those results are not presented here, but they show that `<finding>`." | results, when cutting material for page limits |
| "The goal of our work is to `<goal>`, while `<second goal>`." | abstract (proposal/thesis voice) |
| "At a high level, we build on `<field>` by focusing on `<X>`, `<Y>`, and `<Z>`." | intro, program summary |
| "We propose that `<hypothesis>`." | intro, bridging a prior finding to our thesis |
| "The results show that `<finding 1>`, `<finding 2>`, and `<finding 3>`." | contributions / abstract findings |
| "Unexpectedly, the results found that `<surprise>`." | results, surprise with restraint |
| "The `<N>` experiments return a consistent picture. `<Recap with section refs>`. The `<X>` is real, but `<Y>` cannot harvest it: `<reason>`. The study identified where `<Z>` lives; it did not remove it. Section `<next>` takes up that problem." | "Lessons Learned" synthesis (long works) |
| "The most aggressive reductions are not free, however: `<cost with numbers>`." | conclusion, honest cost statement |
| "The studies proceed in build-up order. Section `<A>` starts with `<X>`. Section `<B>` then `<Y>`. Section `<C>` `<Z>`." | proposed-work roadmap |
| "These findings highlight the surprising degree of `<X>`, offering new insights into `<Y>` and potential pathways for `<Z>`." | abstract/section close |
| "the results are mixed. We have discovered `<finding>`, but `<open question>`, though we do offer some insights for future exploration." | intro/results honesty |
| "This work is published in `<venue>` [n]. / This work is submitted for publication [n]." | proposal contributions list |

## 3. Sentence-level rules

1. **Every design choice gets a reason.** "*<Fact about the domain>*~\cite{key}. Thus, we *<choice>*."
   or "*<Choice>* because *<reason>*." No unexplained heuristics.
2. **Citations go at the end of the clause**, glued with `~`: `...on existing hardware~\cite{key}`.
   Multiple keys: `~\cite{a, b, c}`.
3. **First mention of a prior work in a paragraph:** "`<Author>` et al.~\cite{key} introduced
   \textit{`<Method Name>`}, a method that...". Later mentions: "the authors", "\cite{key}",
   or "\cite{key}'s `<contribution>`".
4. **Prior named methods are italicized:** \textit{Learn \& Drop}, \textit{Shallowing},
   \textit{Layer Collapse}. Our own method name is not italicized.
5. **Numbers:** two decimals in prose (`90.65\%`, `$-1.21\%$`, `$+5.18\%$`). Signed deltas in math
   mode with explicit sign. Percent sign is always `\%`. Exact figures, never "roughly 90%".
6. **Contrast before novelty.** State what others do and its cost, then "In contrast, we..." — never
   claim a benefit without the contrast that motivates it.
7. **Connectors at sentence start:** *However,* *In contrast,* *Consequently,* *Thus,* *Therefore,*
   *Interestingly,* *Despite their broad utility,* *For this reason,* *To account for*.
8. **Lists:** `enumerate` for algorithm/contribution steps (style `[a)]` for algorithm steps),
   `itemize` with `\textbf{Label \cite{key}:}` for taxonomy entries. Bullets in one list are
   parallel: same grammatical structure, each a full sentence ending in a period, first letter
   capitalized the same way. If the bullets differ in pattern, the reader sees the difference, not
   the content.
9. **Reference macros only:** `\Eqref{}`, `\Figref{}`, `\Algref{}`, `\Tabref{}` — never bare `Eq.~\ref`.
10. **Acronyms** go through `\ac{}`, `\acp{}`, `\acl{}` (defined in `acro.tex`); spell out on first use
    via the acronym package automatically.
11. **Read-aloud test.** If you cannot say a sentence smoothly, something is structurally wrong —
    usually a stacked noun phrase ("neural network resource reduction" → "resource reduction for
    neural networks"). Read every draft aloud; reword whatever stumbles.
12. **Use the common term, not a thesaurus word.** Requirements are *met* (never "satiated" or
    "associated"); resources are *scarce*; desires are *satiated*. The plain CS word is the right
    word — a rare synonym reads as a wrong register and clouds the claim.
13. **Detail altitude and audience.** Assume general CS literacy, not domain literacy: skip what
    every CS reader knows, add one clarifying phrase for domain terms ("quantization reduces the
    number of bits used to store a parameter"). Explain only what the argument leverages — ask
    "does this matter to the point?" If a detail (unified vs. segmented GPU memory, block matrix
    splits) is never used again, cut it and stay high-level ("arrays of GPUs on high-performance
    computing clusters optimized for dense matrix multiplication"). Whatever remains must be
    factually exact (GPUs use VRAM; they do not physically pool memory).

---

## 4. LaTeX and notation conventions

**Document setup:** `IEEEtran` `[conference]`, `\IEEEoverridecommandlockouts`, corresponding-author
note via `\thanks{...}` in the author block. Page style `plain`.

**Preamble packages (keep as-is):** graphicx, multirow, makecell, subcaption, booktabs, algorithmic,
algorithm, acronym (`[nolist]`), svg (`[inkscapelatex=true]`), amsmath, cite, enumerate.

**Macros (defined in `main.tex`, use everywhere):**

```latex
\newcommand{\Eqref}[1]{Eq.\ (\ref{#1})}
\newcommand{\Figref}[1]{Fig.\ \ref{#1}}
\newcommand{\Algref}[1]{Algorithm\ \ref{#1}}
\newcommand{\Tabref}[1]{Table\ \ref{#1}}
```

**Label conventions:** `sec:1_Intro`, `sec:3_addressing`, `subsec:structured_pruning`,
`eq:sliding_mean`, `fig:layer_selection`, `tab:training_params`, `alg:phase1_identification`.
Equation labels may also be short (`s2`) for core equations.

**Math voice:** layers are $l_i$, layer count $N$, per-layer statistic $\sigma^2_i$ (sample variance),
window mean $\bar{\sigma}^2_i$, window size $w$, candidate sets $R_{\text{candidates}}$ and
$R_{\text{final}}$, surrogate $l_{\text{surr}}$, dimensions $D_{\text{in}}$/$D_{\text{out}}$.
Every display equation is introduced by a sentence naming the symbol and pointing at the equation:
"the sample variance for that layer, $\sigma_i^2$, is computed using \Eqref{s2}, where $n$ is ... and
$\bar{x}$ is ...". After a block of equations, one paragraph explains *why* the definition is shaped
that way (see the sliding-window justification paragraph as the model).

**Equation purpose sentence:** an equation that appears without motivation "comes out of the blue."
Before an optimization or objective equation, state what it is trying to achieve: "The goal of
Algorithm 1 is to minimize the number of non-zero weights, as captured in \Eqref{eq:objective}, where
$L$ is the network loss and ...". The reader must know *why the equation exists* before reading it.

**Notation roles:** a capital letter is a matrix or set ($M$ is the mask), a lowercase indexed letter
is an entry in it ($m_{ij}$ is one mask entry). Never use one symbol for two things; when in doubt,
say in words what the symbol is ("the mask $M$ is a binary matrix, and $m_{ij}$ its entries").

**Figures:**
- `figure` for single column, `figure*` for full-width (variance plots, architecture panels).
- SVGs via `\def\svgwidth{0.8\textwidth}\includesvg[width=.9\columnwidth]{Figures/...}`.
- Caption pattern: what is plotted, against what axis, then the color/shading key inline
  ("The gray shaded region denotes... Red regions mark... Green regions identify...").
- Multi-panel figures: "Each panel shows one of the six \ac{CNN} architectures..."; reference panels
  as `\Figref{fig:layer_selection}a` ... `f`.
- Walk-through pattern for diagrams: "For example, in the top portion of \Figref{...}, the orange
  region denotes... The green and purple regions each represent... The bottom portion of
  \Figref{...} shows...".

**Tables:**
- `booktabs` (`\toprule`/`\midrule`/`\bottomrule`), `\multirow` for grouped rows,
  `\cmidrule(l){}` for grouped column headers, `\resizebox{\textwidth}{!}` for wide tables,
  `@{}` padding trim in `tabular` spec.
- Caption begins with a **bold takeaway sentence**, then definitions of every column abbreviation,
  then legend: "\textbf{Hardware Efficiency and Predictive Accuracy Trade-offs.} Parameter (PR) and
  FLOP (FR) reductions are given as percentages relative to... Bold values indicate the optimal...
  Missing values (-) denote an empty architectural set...".
- Bold the optimal value per group; `(-)` for "no result / empty candidate set".

**Algorithms:**
- `algorithm` + `algorithmic`, numbered steps `[1]`, short imperative caption
  ("Find Sets of Contiguous Parametric Layers with $rv_i < 0$").
- `\REQUIRE`/`\ENSURE` use set notation ($L = \{l_1, \dots, l_N\}$, $R_{\text{candidates}}$).
- Two-phase pipelines: a top-level "Full Pipeline" algorithm referencing per-phase algorithms
  with `\STATE $R \leftarrow \text{Algorithm~\ref{...}}(...)$`, and inline comments
  `\STATE \textit{// Phase 1: ...}`.
- **Phase labels make the pattern visible.** If the prose says "Algorithm 2 follows the same
  skeleton as Algorithm 1 — score, remove, retrain," then Algorithm 1 must literally use those
  words (`\STATE \textit{// Score: ...}`, `// Remove: ...`, `// Retrain: ...`) in both algorithms,
  in the same order. A claimed parallel the reader cannot see in the pseudocode is noise.
- `\ENSURE` is a post-condition with a target ("a pruned model with sparsity target $p$"), not a
  vague output ("pruned model"). If the algorithm has no post-condition to state, write an
  "Output:" line instead of `\ENSURE`.

**Bibliography:** `IEEEtran` style, key format `authorYEARword` lowercase
(`frankle2018lottery`, `shabgahi2023layercollapse`, `cruciata2024learn`); occasional CamelCase
keys for older/arXiv entries. All entries in one `references.bib` (house name: `bibliograph.bib`).

**Page-budget convention:** keep the 8-page and 10-page variants in the *same* files. Mark toggles
with `%% 8-page version:` / `%% 10-page version: (uncomment ...)` and comment out the `\input`
lines of optional subsections in the parent section file. Never delete draft text — comment it out.

**Heading hierarchy:** never create a lone subsection ("A1A without A1B"). A heading with exactly
one child — or a one-off block like "Contributions and proposed work", "Future Work", "Background" —
becomes a bold run-in heading ending in a period (`\noindent\textbf{Future Work.}`) or disappears
into prose. The reader should never see a numbering level used exactly once.

**When over length:** restructure first, trim figures second. Cut figures to a representative
subset with a summarizing sentence ("The remaining sparsity levels show the same pattern.") — the
full set belongs in the dissertation, not the paper or proposal. Target lengths: proposal 20-30
pages, conference 8-10.

---

## 5. Section-by-section formulas

Slot notation: `<angle brackets>` = content to fill. Follow the move order exactly.

### 5.1 Abstract (5-7 sentences, no citations)

**Length contract (Generic Technical Paper Skeleton):** 75-150 words. The abstract must contain
"the problem, why your solution should be of interest, some notion that your solution is effective,
and a teaser about how it has been evaluated." It is the hardest part to write; the final version is
usually composed of items drawn from the introduction and condensed as the last step of writing.

| # | Move | Pattern |
|---|---|---|
| 1 | Setup | "`<Architectures>` commonly `<do X>` to increase `<capability>` and correspondingly their `<metric>`. |
| 2 | Cost | This however leads to `<problem>` of the `<system>` and strains `<resource>`. |
| 3 | Prior work + its limit | Existing `<family>` methods address this through `<mechanism>` that `<limitation>`. |
| 4 | Our method | We introduce a `<method type>` that uses `<signal>` to `<goal>` and `<action>`. |
| 5 | Mechanism + acceptance rule | The `<component>` is accepted only when `<criterion>`; otherwise, `<fallback>`. |
| 6 | Headline result | When evaluated across `<N>` `<architectures>` and `<M>` datasets, our algorithm achieves `<best number>` with `<accuracy qualifier>` and `<secondary benefit>`. |
| 7 | Takeaway | This shows that `<generalizable claim in present tense>`. |

For exploratory/analysis papers (IJACSA voice) the moves shift slightly: move 1 states the technique
and its value ("`<Technique>` is a widely used technique for `<goal>` by `<mechanism>`"), move 2 is the
gap ("Despite its widespread application and simplicity, the underlying reasons for its effectiveness
remain underexplored."), move 4 is "In this work, `<what is empirically examined>` across `<scope>`",
move 6 becomes a compact chain of specific findings ("A comprehensive analysis reveals that...
Furthermore,... Finally,..."), and move 7 is "These findings highlight the surprising degree of `<X>`,
offering new insights into `<Y>`." For proposal/thesis abstracts, add the program arc after move 7:
"Based on these results we propose `<N>` studies of `<the artifacts>`. First `<X>`, second `<Y>`, and
finally `<Z>`." — and open with "The goal of our work is to `<goal>`, while `<second goal>`."

Rules: no citations, no acronyms spelled out by hand (use `\acp{CNN}` etc.), one `\emph{}` at most
(e.g. "both parameter count \emph{and} FLOPs"), end on the general claim — not on future work.

**Keywords:** exactly three noun phrases — e.g. "Structured Pruning, Layer Reduction, \acl{CNN}".

### 5.2 Introduction (4 paragraphs + contributions list)

**Rhetorical order (Generic Technical Paper Skeleton — hold to it):**
1. *The problem we have solved* — state the problem essentially as a **claim** in 1-3 paragraphs;
   do not explain too much problem context first.
2. *Why the problem is not already solved or other solutions are ineffective* — the problem context
   goes here, to support the claim above. Our idea need not solve every problem, but it must solve at
   least one that is not already solved.
3. *Why our solution is worth considering* — why the reader should care, and the characteristics that
   make it (a) a solution and (b) superior to other solutions.
4. *How the rest of the paper is structured* — the roadmap paragraph (below).

- **P1 — broad motivation, ends at the hardware cost.**
  "`<Domain tasks>` are increasingly deployed across diverse environments, ranging from `<A>` to
  `<B>`~\cite{c1, c2}. Despite their broad utility, `<architectures>` become `<overloaded>` due to
  increases in the networks `<depth/width>`~\cite{c3}, which is done to achieve higher
  accuracy~\cite{c4, c5}. This puts a strain on the hardware running the models~\cite{c6, c7, c8}."

- **P2 — two-branch taxonomy, one branch per sentence pair.**
  "`<Technique>` addresses this through `<branch A>` and `<branch B>` methodologies~\cite{c}.
  `<Branch A>` removes `<unit>` across the network to achieve `<benefit>`~\cite{c, c}; the resulting
  `<cost>` needs `<specialized technique>` to yield tangible optimizations~\cite{c}.
  `<Branch B>` removes `<unit>` to maintain `<hardware benefit>` that accelerators can
  exploit~\cite{c, c, c}."

- **P3 — the gap.**
  "Recent advancements in `<field>` have moved toward `<trend>`~\cite{c, c, c}. However, current
  approaches rely on `<shared limitation>`~\cite{c, c, c}. By focusing on `<narrow view A>`,
  `<narrow view B>`, or `<narrow view C>`~\cite{c}, these methods fail to account for `<what is missed>`."

- **P4 — our build-on + evaluation scope + lead-in.**
  "In this work, we build on \cite{A}'s `<contribution>` and \cite{B}'s `<contribution>` to introduce
  a `<method type>` based on `<signal>`. This `<heuristic/method>` `<what it does>`. We empirically
  evaluate our `<method>` across `<scope>`. Our contributions are as follows:"

- **Contributions (`enumerate`, 3 items, always in this order):**
  1. *Conceptual reframe:* "`<Old assumption>` need not only be a `<single-unit>` metric; it can be
     `<multi-unit>` based."
  2. *The algorithm:* "We introduce an algorithm that `<goal>` and `<action>` by
     `<mechanism>`." (a nested `itemize` may break out the mechanism.)
  3. *Downstream payoff:* "Our approach generated models that remain robust to `<downstream
     technique>` for further efficiency gains."

- **Roadmap paragraph (required — every paper has one; pick the register that matches the venue):**
  - *Plain (Skeleton):* "The rest of this paper first discusses related work in Section 2, and then
    describes our implementation in Section 3. Section 4 describes how we evaluated our system and
    presents the results. Section 5 presents our conclusions and describes future work."
  - *Descriptive (IJACSA/proposal):* "This paper is organized as follows: Section II reviews `<topic>`.
    Section III describes the `<setup: algorithm, datasets, architectures, and evaluation methods>`.
    Section IV presents the experimental findings, and Section V draws conclusions and discusses
    future research directions."
  - *Emphatic (PEARC):* "This paper is broken up into `<N>` distinct and complementary sections.
    Section 2 provides an overview of `<X>`. Section 3 discusses `<Y>`. Section 4 and 5 concludes the
    paper with a discussion of `<Z>` and future research directions."
  - *Program narrative (proposal):* "The remainder of this `<document>` is organized as follows.
    Section II reviews `<families>`. Section III introduces the `<shared setup>`. Section IV presents
    our exploratory study of `<first work>` and the question it leaves open. Section V presents the
    `<method>` that answers it, together with its measured results. Section VI describes the proposed
    evaluation studies."

- **Findings preview bullets (IJACSA/proposal voice — optional, when the intro should front results):**
  "The `<experiments>` (Figure `<n>`) reveal the following `<traits>`:" then `itemize` bullets, each a
  finding followed by its "That is," restatement ("No neurons are completely removed. That is, no
  neurons have all of their input weights set to zero."). Close with the honest summary: "Thus, the
  results are mixed. We have discovered that `<finding>`, but `<open question>`, though we do offer
  some insights for future exploration."

- **Hypothesis bridge (proposal voice):** "`<Author>` et al.~\cite{} showed that `<finding>`. For
  example, they show that `<example>`. We propose that `<our hypothesis>`."

### 5.3 Related Work — the paragraph formula

Section intro line: "In this section, we discuss `<family>` work related to our methodology."
Subsections are thematic ("Structured Pruning", "Layer-wise Reductions and Associated Costs").

**Core paragraph moves (use this order):**

1. **State the paper** — "`<Author>` et al.~\cite{key} introduced \textit{`<Method Name>`},
   a method that `<what they did>`."
2. **Their mechanism/cost** — one sentence: "This requires `<training modification>`." /
   "At inference, however, `<structural limitation>`, yielding `<cost>`."
3. **Why it is good or bad** — the limitation or benefit in explicit terms ("The pruned architecture
   suffers severe accuracy loss without knowledge distillation to recover performance.").
4. **What we did to address it** — "In contrast, we `<our choice>`." / "Our approach is similar,
   but we `<difference 1>` and `<difference 2>`."
5. **Why ours is good** — the closing clause: "allowing `<benefit>`", or "Our `<component>`, defined
   in \Eqref{eq:...}, is a `<type>` that `<why it is better: rebuilds features rather than
   approximating them linearly>`."

**Four observed archetypes (paraphrased skeletons):**

- **A — Introduced + limitation + our contrast:**
  "`<Author>` et al.~\cite{} introduced \textit{`<Name>`}, a method that `<mechanism>`, which reduces
  `<cost>`. At inference, however, `<limitation>`, yielding no `<desired outcome>`. Our approach is
  similar, but we `<difference in signal>` rather than `<their signal>` and `<difference in scope>`."

- **B — Proposed + suffers without + In contrast:**
  "`<Author>` et al.~\cite{} proposed \textit{`<Name>`}, which evaluates `<what>` by `<mechanism>`.
  The pruned architecture suffers `<failure>` without `<extra machinery>` to recover performance.
  In contrast, we `<our simpler choice>`, allowing `<benefit>`."

- **C — Introduced + requires + In contrast + why ours is better:**
  "`<Author>` et al.~\cite{} introduced \textit{`<Name>`}, which `<mechanism>`. This requires
  `<cost>`. In contrast, we `<difference>`. Our `<component>`, defined in \Eqref{eq:...},
  is a `<type>` that `<advantage>`."

- **D — Used X to find Z + we measure the analog:**
  "`<Author>` et al.~\cite{} used `<technique>` to measure `<what>`, finding that `<finding>`.
  Their work showed that `<insight>`. We quantify `<our analog>` by measuring `<our mechanism>`
  `<scope/cheapness>`."

**Section-ending bridge (optional, one paragraph):**
"While these methods successfully reduce `<X>`, they introduce `<overhead>`. `<A>` and `<B>` treat
`<units>` as isolated computational units rather than codependent macro-sequences, while `<C>`
demands fundamental modification of the base training objective."

**Fairness rule (Generic Technical Paper Skeleton — non-negotiable):** "Resist the urge to point out
only flaws in other work. Do your best to point out both the strengths and weaknesses to provide as
well rounded a view of how your idea relates to other work as possible." Say true, good things about
other people's work — the people you cite are likely to be your reviewers. Speak the truth, but be
generous to the efforts of others.

**Two more archetypes from the Writings (use alongside A-D):**

- **E — "Our use of X is related to the work of Y":**
  "Our use of `<technique>` is related to the work of `<Author>` et al.~\cite{}, who used `<their
  technique>` to `<their goal>`. However, such `<their approach>` may not `<capture/achieve>` `<what
  is missed>` if `<condition>`. In contrast, `<our variant>` is `<difference>`, providing a more
  complete `<benefit>`."

- **F — tool/library/system description (state what it is, how it integrates, its focus, its scope):**
  "`<Name>`, designed to `<goal>`, requires `<cost>`. It prioritizes `<feature>` and is compatible
  with `<scope>`. Its primary focus lies in `<X>`, ensuring a versatile `<artifact>` for `<users>`."
  Variant: "`<Name>`, in a similar vein, offers `<X>` but employs a `<style>` programming style."
  Variant: "`<Name>`, a creation of `<org>`, assumes a pivotal role with its specialized focus on
  `<X>`."
  Close a cluster of these with the integrative contrast: "While these `<artifacts>` `<strength>`,
  they are not comprehensive. Instead of introducing a new orthogonal approach, we have chosen to
  `<our integration>`. This integration allows us to leverage the collective power of these
  `<components>`, surpassing their individual capabilities."

- **Section-announcement move (long works):** "Three techniques are commonly researched for `<goal>`.
  They are `<A>`, `<B>`, and `<C>`. Each is defined below with its mechanism, generalized mathematics
  formulation, algorithm, and trade-offs reported in the literature."

**Background & Related Work outline (long works — proposal/dissertation chapters).** In combined
"Background and Related Work" sections, each piece of prior machinery gets three moves in order:

1. **What it is and its objective** — the background definition, with the equation or metric if the
   work reuses it ("the feature representation similarity, CKA, is defined in \Eqref{eq:cka}").
2. **Where it came from** — the related-work paragraph formula above, with citations.
3. **How it relates to our work** — how the piece is used in what follows ("we use CKA to evaluate
   the similarity between the compressed and original representations").

Structural rules (from the proposal review — the "keep the same pattern" discipline):

- **Subsection order = the order the research is presented.** If the outline presents unstructured
  pruning, then structured pruning, then quantization, then similarity and adversarial attacks, the
  background subsections follow that order exactly. Readers match the outline to the chapters; the
  pattern must be the same everywhere it appears.
- **Define reused machinery here, not later.** Metrics and methods the studies use (CKA, cosine
  similarity) are defined and cited in the background; later uses carry only a minimal forward
  reference ("described in Section~\ref{...}"). Minimize the distance of every forward reference:
  definition first, use soon after.
- **First use defines or cites.** An italicized named concept ("the winning lottery ticket") must be
  defined or carry its citation at that exact spot — never assume the reader knows it, and never let
  italics imply that we coined it.
- **Topic contiguity.** One topic per paragraph cluster; do not interleave (pruning, quantization,
  then pruning again). A zigzag breaks the reader's pattern match.
- **Scope discipline.** Include only background the work actually uses (unstructured pruning and the
  lottery ticket hypothesis feed our redundancy claim; linear mode connectivity and training
  stability do not — leave them out).
- **Reuse your own prose.** Prior background writing (comps introductions to networks, workloads,
  pruning) is fair game: dissertations keep the basic version, proposals trim it.

### 5.4 Method (section title = the method's name)

`\section{`<Method Name>`}` — e.g. "Mean Relative Activation Variance Pruning". Label `sec:3_addressing`.

- **Opening (contrast + formal core + informal intuition):**
  "`<Existing techniques>` predominantly rely on localized, parameter-centric metrics, such as
  `<A>` or `<B>`. In contrast, we rely on `<signal>` to `<goal>` and `<action>`. The idea being that
  for `<unit>` $l_i$ its `<signal>` $\sigma^2_i$ captures `<interpretation>`. If `<condition>`,
  `<consequence>`. `<Next step>`, thus creating `<outcome>`."

- **High-level steps:** "The high-level steps of our algorithm are as follows:"
  `\begin{enumerate}[a)]` 2-3 steps, each one sentence beginning with a time marker
  ("After an initial training period (100 to 300 epochs), ...", "For each layer, if ...",
  "Prune contiguous candidate layers when feasible by ...").

- **Signpost:** "The actual process of `<X>` is more complicated than this description, and the rest
  of this section walks through those details."

- **Subsections are procedural**, titled with gerunds/imperatives: "Computing the sample variance for
  each layer", "Find candidate layers for replacement", "Replacing Contiguous Candidate Layers".
  Each subsection = mechanism sentence(s) -> equations -> *justification paragraph* -> algorithm or
  figure.

- **Justification paragraph template (required after a non-obvious design choice):**
  "A network's `<signal>` shifts with `<depth/scale>`: `<early regime>`, `<doing X>`, operate at a
  different `<scale>` than `<deep regime>`. A global `<naive alternative>` conflates these regimes,
  `<failure mode>`. Our `<choice>` avoids this error by `<mechanism>."
  Or: "`<Domain fact>`~\cite{key}. Thus, we only consider `<design choice>`."

- **Honest parenthetical** for arbitrary-but-effective choices:
  "(This is an arbitrary `<choice>` of the network to consider, but based on trial and error is an
  effective choice.)"

- **Definitions:** "We define layer $l_i$ to be `<property>` when `<condition>`; such a `<signal>`
  `<interpretation>`, as similarly compared to `<related finding>` in~\cite{key}."

- **Algorithms:** end each phase subsection with `\Algref{}` providing the pseudocode ("`\Algref{}`
  provides the pseudocode for these steps." / "collects all contiguous sets of such layers within each
  subgraph $G_k$, producing the raw candidate set $R_{\text{candidates}}$").

- **Figures in method:** each figure gets a concrete walk-through with color regions and a tiny worked
  example ("For example, in the top portion of \Figref{fig:layer_graph}, the orange region denotes...
  \Figref{fig:sliding_window} illustrates this concept for a window size of 3 on a 5-layer subgraph.
  For the first layer, the window includes layers $1$-$3$...").

- **"Paper within a paper" (Generic Technical Paper Skeleton):** treat the method section as the
  introduction to a subordinate paper. First describe the overall structure of the solution and how
  it is designed to address the problem; then describe the structure of the rest of the section and
  what each subsection contains; then give the mechanism. Level of detail scales with venue:
  short for conference, long for journal, vaguer for proposals ("convince someone you know enough to
  have a good chance of building a solution, but that you have not already done so").

- **"At a high level we:" bullets (proposal voice — before the subsections):**
  "At a high level we:" then `itemize`, each bullet an imperative with a section cross-ref —
  "introduce an empirical data based heuristic for `<X>` from `<signal>` in `<cheap scope>`
  (Section `<n>`); implement a `<search>` that `<goal>` (Section `<n>`); apply a `<rule>` that
  `<action>` without ever `<failure mode>` (Section `<n>`)."
  Variant: "At a high level we build off of `<prior work>` where we first `<step 1>`, then `<step 2>`,
  then `<step 3>`."

- **Generalized math formulation + algorithm (long works):** introduce a general optimization form
  ("`min ... subject to ...` (1), where L is ..., and ε bounds ..."), state the operating rule in
  words ("The mask keeps the weights whose magnitudes exceed a threshold τp, typically the p-th
  percentile..."), and attach the algorithm block ("The general form of `<X>` follows Algorithm 1.").
  Each symbol in an equation gets a "where ..." definition.

### 5.5 Experimental Setup

- **Intro line:** "In this section, we describe the experimental conditions used to evaluate our
  algorithm across a range of `\ac{CNN}` architectures and image classification datasets."

- **Architectures subsection (`\subsection{\acl{CNN} architectures}`):**
  - Founding model first, in prose: "The foundational model, `<Model>`, is a `<kind>` \ac{CNN}.
    It was first introduced by `<Authors>`~\cite{key}. This network is characterized by its
    `<trait>`, utilizing `<mechanism>` that achieve `<power>`."
  - Then: "From there, we examine `<N>` other \ac{CNN} architectures to demonstrate the generalization
    of our approach across different design paradigms:" followed by
    `\begin{itemize}` / `\item \textbf{`<Name>` \cite{key}:}` one or two sentences on its defining
    mechanism and why it is a distinct design paradigm.

- **Datasets subsection:** one `\textbf{\textit{`<Name>`:}}` paragraph per dataset:
  "<count> `<resolution>` color images distributed across `<N>` classes, `<split counts>`,
  `<providing/presenting/offering>` `<what this dataset tests in our evaluation: foundational
  validation / denser class distribution to evaluate feature extraction capacity / a more complex
  task to evaluate the scalability of our proposed method>`."

- **Training subsection:** hyperparameter table (`tab:...`) + prose:
  "An initial training of `<epochs>` was evaluated to find a minimal threshold needed to reliably
  `<pre-phase>`. After `<condition>`, our algorithm was applied, as explained in Section~\ref{...}."
  Then the critical caveat: "NOTE: `<post-phase>` resumed training with the same weights for existing
  layers and randomly initialized weights for the `<new component>`."
  Then the budget rationale: "The value of `<N>` total epochs was selected because `<reason>`, and
  this enabled all experiments to be conducted with `<controlled condition>`."

- **Baseline Controls subsection:**
  "To establish baseline controls for the experiments, all models were trained with the parameters
  found in `\Tabref{}` except for `<the varied dimension>`, across all datasets. Each control model
  was trained for `<N>` consecutive epochs with no `<intervention>`. These control models are used
  to measure the performance of our algorithm. That is, all updated models will be compared against
  their respective control model for reductions in `<metric 1>` and `<metric 2>`, as well changes in
  `<metric 3>`."

- **Selection justification (IJACSA voice — required when models/datasets are chosen):**
  "The experiment focuses on `<scope>` that `<deployment goal>`. `<Family>` are studied because
  `<reason>`. These models were selected because they are widely used `<family>` architectures with
  distinct design philosophies (i.e., `<philosophy 1>`, `<philosophy 2>`, and `<philosophy 3>`).
  Together with the `<M>` aforementioned datasets, these models cover both the `<lightweight>` and
  `<larger scale>` regimes, making them represent a broad class of widely used networks."

- **Baseline validation against the literature (IJACSA/proposal voice — required for empirical work):**
  "The accuracy of the `<models>` was measured to validate the `<process>`. The accuracy of all
  `<N>` models is consistent with reported results in the literature for the corresponding model and
  data set. `<Author>` et al.~\cite{} report approximately `<X\%>` `<metric>` on `<dataset>` using
  `<model>`. Similarly, `<Author>` et al.~\cite{} achieved `<Y\%>` with `<model>`. Given that
  `<our condition differs>`, there was an expected `<drop/rise>` in performance. This is because
  `<reason>`. Some of our results are not directly found in published works but can be extrapolated
  through similar publications. For example, `<literature chain>`. The difference between `<A>` and
  `<B>` in Table `<n>` is consistent with the `<documented phenomenon>`~\cite{}."
  Proposal variant (humility): "As we are not focused on optimizing training, our accuracies as
  described in Table `<n>` are a lower-bound footing, and match the results of similar models trained
  from scratch."

- **Fixed-budget rationale (proposal voice):** "The pre- and post-`<phase>` budgets sum to `<N>`
  epochs in every experiment. We fix this amount to remove the `<source of variability>` across all
  models. We also continue training the `<uncollapsed>` model for `<N>` epochs to have a control
  comparison for all the `<modified>` architectures."

### 5.6 Results

- **Section intro (roadmap paragraph):**
  "In this section, we present the results of applying our `<method>` across `<scope>`.
  `\Tabref{tab:control_metrics}` reports the `<baseline metrics>` for each control model, which serve
  as the baseline for all comparisons. Section~\ref{...} demonstrates `<topic 1>`.
  Section~\ref{...} analyzes `<topic 2>`. [Section~\ref{...} compares `<topic 3>`.]"
  (For a cut-down version, comment the extra roadmap sentences with `%% rest of this paragraph
  commented out for 8-page version`.)

- **Subsection pattern (artifact first, then interpretation):**
  1. "`\Figref{}` uses `\Eqref{}` to plot `<quantity>` for each `<unit>` in `<scope>`. The purpose of
     this figure is to visualize both `<A>` and `<B>`."
  2. Honest caveat in parentheses: "(We found similar results for the other `<conditions>` but show
     only this set of experiments due to space constraints.)"
  3. **Legend key sentence:** "All `<marks>` below the `<threshold>` are `<meaning>`. Recall, however,
     that `<constraint>`. Gray bars mark `<excluded class>`; these are excluded. Red bars mark
     `<class>`; these are also excluded. Orange bars mark `<class>`. Green bars mark `<selected>`."

- **Result narration with numbers:**
  "The number of `<X>` is influenced by both `<A>` and `<B>`. The `<model>` trained with `<dataset>`
  has only `<small case>`.... Thus, the opportunities for `<gain>` are limited. In contrast,
  `<model 2>` has `<large case>`.... The `<factor 1>` affects the amount of `<gain>`, but `<factor 2>`
  also plays a significant factor. For example, `<model 3>` has `<counter-intuitive observation>`,
  yet it achieves the greatest `<gain>`. This is because `<architectural reason>`."

- **Headline sentence pattern (reused in text and abstract):**
  "our `<compressed model>` achieved a `$X\%$` \textit{increase} in `<metric>` with a `$Y\%$`
  reduction in `<metric>` and a `$Z\%$` reduction in `<metric>`."
  Negative: "the greatest `<loss>` was `$-X\%$` with `<case>`, which saw a `$Y\%$` reduction in...".

- **Negative-result framing (required when the method finds nothing):**
  "Notice that the `<model>` shown in `\Figref{}` contains `<absence>`. Consequently, no `<gain>` for
  this `<condition>`. However, our algorithm is able to `<gain>` in the same `<X>` resulting in
  `<numbers>`. Interestingly, we saw `<surprise>`. These results confirm that `<claim>` — e.g. the
  method compresses only where an architecture is redundant for a given dataset, leaving
  already-efficient designs untouched."

- **Trade-off subsection:** "As shown in `\Tabref{}`, allocating more `<budget>` to `<phase>` allows
  `<recovery>`. This is the case for nearly every `<pair>`; `<exception>` is the only exception,
  differing by just `<tiny number>` percentage points." Then the best case, the worst case, and the
  per-regimen verdict ("In general, however, `<regimen>` yielded similar performance gains with
  better accuracy results." / "The `<regimen>` performed the worst in `<metric>` with only `<count>`
  instances of `<best>`.").

- **Comparison with Related Work subsection:**
  - Opening disclaimer: "Direct numerical comparison with prior work is complicated by differences in
    training protocols, baseline architectures, and datasets. We review a set of selected works that
    have comparable network architecture and dataset pairings."
  - Bold family headers: `\textbf{Filter-level structured pruning.}` `\textbf{Layer-level pruning.}`
    `\textbf{Depth reduction via layer collapse.}`
  - Per-work pattern: "`<Author>` et al.~\cite{} `<what they did>` on `<arch+dataset>`, reducing
    `<metric>` by up to `$X\%$` with `<accuracy qualifier>` after `<training>`. Our method achieves a
    `$Y\%$` `<metric>` reduction on the same architecture and dataset with the `<regimen>` training
    regimen. `<Structural distinction: their granularity/requirement vs. our granularity/freedom>`."
  - Close with the recovery-dynamics distinction: "This distinction drives the recovery dynamics: our
    method requires a `<phase>`, but achieves `<outcome>`."

- **"Lessons Learned" synthesis subsection (long works — proposal/thesis voice, one per study):**
  "The `<N>` experiments return a consistent picture. `<Study>` concentrates `<finding 1>`
  (Section `<n>`), `<finding 2>` (Section `<n>`), `<finding 3>` (Section `<n>`), and `<finding 4>`
  (Section `<n>`). The `<X>` is real, but `<approach>` cannot harvest it: `<reason>`. The study
  identified where `<the problem>` lives; it did not remove it. Section `<next>` takes up that
  problem, `<how>`. Variant with open questions: "Our experiments leave `<open question 1>` and
  `<open question 2>` open; Section `<n>` proposes studies to answer them."

- **Figure caption interpretation (proposal voice):** after the what/axes sentence, add what the
  reader should see and what it means: "These plots show `<the distribution>`. As `<X>` increases,
  `<trend>`, indicating `<interpretation>`." Multi-panel captions use "(a) ... and (b) ...".

- **Moves for qualified results:** "Although not plotted here, `<trend>`." / "This is consistent
  with `<observation in another figure>`." / "This suggests that `<inference>`." / "It is reasonable
  to expect `<X>`; however, the experiments revealed `<Y>`. There are several reasons why this
  occurs: `<mechanistic explanation with a small calculation>`."

### 5.7 Conclusion (4 paragraphs)

- **P1 — problem restated as a shift, then the method:** "We addressed the limitations of
  `<traditional view>` by shifting focus from `<old unit>` to `<new unit>`. We introduced an algorithm
  based on `<signal>` to identify `<target>`. `<Mechanism>` achieves `<outcome>` without relying on
  `<cost>`."

- **P2 — evidence:** "Our empirical evaluations across `<N>` `<architectures>` on `<datasets>` confirm
  the efficacy and adaptability of this approach. `<Per-model outcome sentence>`. We were able to
  achieve `<best number>` in the best case and `<secondary benefit>` while maintaining
  `<accuracy qualifier>` across different `<regimes>`."

- **P3 — key finding + orthogonality:** "We identified that `<finding>` is key to `<outcome>` as it
  allows `<mechanism>`. Our algorithm is also orthogonal to `<downstream technique>`. Unlike
  `<alternative>`, which `<limitation>`, our `<component>` preserves `<robustness>` and occasionally
  `<bonus>`."

- **P4 — positioning + self-limitation:** "Our work occupies a distinct position in the `<field>`
  landscape. It operates at the `<level>` without `<technique A>`~\cite{}, `<technique B>`~\cite{},
  or `<technique C>` during `<phase>`~\cite{}. Our algorithm is also self-limiting in a desirable
  sense: `<efficient cases>` are correctly identified as `<non-compressible>` and left untouched."

**Required moves (Generic Technical Paper Skeleton — map the four paragraphs onto these):**
1. *The problem we have solved* — the most succinct statement in the paper (ideally one sentence);
   state it without argument.
2. *Our solution* — the succinct statement that you presented a solution; rhetorical stance: this is
   all obvious, the reader already agrees.
3. *Why our solution is worthwhile* — a few sentences, assuming agreement.
4. *Why the reader should be impressed/pleased to have read the paper* — the value statement.
5. *What we will (or could) do next* — improve the solution; apply it to harder or more realistic
   versions of the problem; apply it (or a related solution) to a related problem.

**Future Work patterns** (a `Future Work` section in PEARC-style papers; a closing paragraph or
subsection elsewhere; the skeleton keeps it inside the conclusion):
- "We aim to broaden the scope of our `<artifact>` by testing it on `<new scopes>`. This expansion
  will allow us to evaluate the `<generality>` of our `<artifact>` across `<X>`."
- "To enhance `<goal>`, we will integrate `<additional technique>`~\cite{} into our `<artifact>`."
- "Furthermore, we plan to explore the similarities and connections between `<A>` and `<B>`. This
  analysis will enable us to comprehensively understand `<X>`, thereby advancing our knowledge of `<Y>`
  and opening up new avenues for research."
- "A future direction is to complete `<the study>` through `<N>` studies: `<list>`. This would
  establish when `<counted/expected>` savings appear as `<measured>` savings on real hardware."
- Honest-cost sentence before future work: "The most aggressive reductions are not free, however:
  `<cost with numbers>`."

**Dissertation/proposal conclusion voice (multi-study documents):**
"This dissertation proposal presents a series of studies on `<goal>` from `<N>` aspects: `<aspect 1>`,
`<aspect 2>`, and `<aspect 3>`." Then one recap paragraph per study, each ending with its citation:
"Our first study characterizes `<X>`. It `<method + scope>`, and shows that `<findings>` [n]. Our
second study `<acts on that result>` by `<method>`. It `<headline numbers>` [n]."

---

## 6. Reusable paragraph moves

- **Prior-work contrast move:** [what they did] -> [their cost] -> "In contrast, we..." -> [why ours is better].
- **Justification move:** [domain fact]~\cite{} -> "Thus, we [choice]" or [choice] "because [reason]".
- **Clarification move:** "...[claim]. That is, [restatement in plainer terms]."
- **Honest caveat move:** "(We/I found [X] but show only [Y] due to space constraints.)" or "NOTE: [caveat]."
- **Reframe move (negative result):** [observation] -> "Consequently, [no gain]" -> "However, [gain elsewhere]" ->
  "Interestingly, [surprise]" -> "These results confirm that [claim]."
- **Roadmap move:** "Section~\ref{} demonstrates [X]. Section~\ref{} analyzes [Y]."
- **Scope-limiting move:** "[Prior technique] is more computationally expensive than [ours] for
  equivalent tasks; we therefore limit this work to [scope]."

## 7. Terminology discipline (pick one term and never deviate)

| Concept | Canonical term | Never write |
|---|---|---|
| the units we remove | contiguous layers / layer sequences | blocks of neurons, chunks |
| under-used regions | minimally contributing layers, architecturally redundant layers | useless layers, dead layers |
| the replacement module | surrogate layer / surrogate module ($l_{\text{surr}}$) | adapter, stub, replacement block |
| pre/post phases | pre-replacement training / post-replacement training | pre-training / fine-tuning (in final text) |
| uncompressed reference | control model | baseline model (except "baseline controls" heading) |
| candidate identification | candidate layers, candidate sequence/set ($R_{\text{candidates}}$) | pruning candidates |
| our whole approach | structured pruning, layer reduction, our algorithm, our approach | our framework (sparingly) |
| accuracy comparison | accuracy change $\Delta$A relative to the control | accuracy drop/gain without the reference |
| efficiency metrics | parameter count, FLOPs, parameter reduction, FLOP reduction | size, compute (vague) |

## 8. Do and don't

**Do:**
- justify every heuristic and hyperparameter choice, even informally;
- report exact numbers (two decimals) with the training regimen attached;
- state limitations openly (parentheticals, NOTE, space-constraint notes);
- reframe negative results as confirmation of correct behavior;
- keep the 8-/10-page variants as commented blocks in the same files;
- end each results narrative with the takeaway ("These results confirm that...").

**Don't:**
- use first person singular; use *we* even for a single author;
- claim a benefit without the prior-work contrast that motivates it;
- use vague quantities ("significant improvements" without numbers);
- overclaim (*proves*, *eliminates*, *guarantees*, *novel* more than once);
- reference a figure/table without telling the reader what to take from it;
- introduce a new synonym for an established term mid-paper;
- put citations in the abstract.

## 9. Pre-submission checklist

1. Abstract: 5-7 sentences, follows the 7 moves, no citations, ends on the general claim.
2. Introduction: 4 paragraphs in the fixed order + 3 contributions (reframe, algorithm, payoff).
3. Related Work: every paragraph states the paper, their mechanism, the cost/benefit, our contrast,
   and why ours is better — in that order.
4. Method: section title is the method name; high-level steps list present; every design choice
   justified; equations introduced with "where ..." definitions; algorithms complete.
5. Experimental Setup: architectures itemized with \textbf{Name \cite{}:}; datasets with counts and
   purpose; training table; "NOTE:" caveat; baseline controls paragraph ending in "That is, ...".
6. Results: roadmap paragraph; every figure has a legend key; every table caption has a bold
   takeaway first sentence; numbers quoted to two decimals with regimen; negative results reframed.
7. Conclusion: 4 paragraphs (shift+method, evidence, finding+orthogonality, positioning+self-limitation).
8. All cross-references via \Eqref/\Figref/\Algref/\Tabref; all acronyms via \ac; all labels follow
   conventions; terminology matches Section 7; numbers match the tables.
9. The intro answers the reviewer chain in order: what is the problem, why does anyone care, what
   bottleneck does our solution address, who is going to use it, what are the flaws.
10. Every display equation has a purpose sentence before it and "where ..." definitions after;
    symbols follow the matrix/entry notation roles.
11. Algorithm phase labels (score/remove/retrain) appear literally in the pseudocode wherever the
    prose claims a shared skeleton; `\ENSURE` states a real post-condition with a target.
12. Every italicized named concept is defined or cited at its first use.
13. Headings: no lone subsections (bold run-in heading instead); list bullets parallel with
    consistent punctuation and capitalization.
14. Read the draft aloud; reword whatever stumbles. Detail that the argument never uses again is
    cut.

---

## 10. Using this with an AI model

Paste this file (and, if useful, the `Sections/*.tex` skeleton) into the model's context, then say:
"Write the `<section>` of a paper about `<topic>` following the style guide." Enforce these rules:

1. Fill the slot formulas in the exact move order of Section 5.
2. Never fabricate experimental numbers — write `<X.XX\%>` placeholders and flag them.
3. Match the signature phrases in Section 2 where the situation fits.
4. Keep terminology exactly as in Section 7.
5. Citations only at clause ends as `~\cite{key}` with placeholder keys when the reference is unknown.
6. When asked to imitate a specific paragraph, copy its move order, not its words.
7. Match the venue format in Section 12 (IEEE / ACM / journal / proposal) and keep the Strunk &
   White rules in Section 13 during polish; for multi-study documents use the voice in Section 11.

---

## 11. Multi-paper and proposal voice (from Proposal.pdf)

When the document reports a research *program* rather than one study, the voice changes:

- **Program arc in the intro:** "At a high level, we build on this area of research by focusing on
  identifying `<what>`, proposing our own method and benchmarking the downstream effects of our new
  method to the unchanged model."
- **Per-paper narrative:** "Our first paper as described in Section `<n>`, examined `<X>`. One of our
  findings is `<F1>`. Another finding is `<F2>`." / "Our next paper builds on the results of the
  first and introduces `<Y>`. We propose `<method sentence>`. We call this `<coined term>`." /
  "We propose to take `<the artifacts>` from our second paper, generate `<matched baselines>` and
  compare them with the original model."
- **Contributions are a bulleted list with bold lead-ins** (not `enumerate`), each bullet narrating
  one study: "**`<Lead-in phrase>.`** In our first publication [n], we study `<X>`. The results show
  that `<finding>`. Second, `<finding>`. Our last major finding shows that `<finding>`. This work is
  published in `<venue>` [n]." / "**`<Lead-in>.`** Our second paper [n] builds on the results of the
  first. In it we `<method>`. This technique is evaluated on `<scope>`, the method `<numbers>`. This
  work is submitted for publication [n]." / "**Proposed work: `<title>`.** We propose to `<plan>`."
- **"Lessons Learned" and "Lessons Learned and Open Questions" subsections** close each study
  chapter (see the synthesis paragraph in Section 5.6).
- **Proposed-work chapter:** "In this section we address and build on the open questions identified
  in `<last study>`. For a fair comparison, `<experimental control design>`." Follow with the
  build-up roadmap ("The studies proceed in build-up order. Section `<A>` starts with `<X>`. Section
  `<B>` then `<Y>`...") and per-study subsections ("The first study tests whether `<hypothesis>`.
  This is the downstream optimization of Section `<n>`." / "Our preliminary results are shown in
  Table `<n>`: `<finding>`.").
- **Coining terms:** define them inline — "We call this `<coined term>`." / "We define
  `<term>` as `<definition>`."
- **Attribute per paper, evenly.** A two-paper body of work is narrated as "our first paper [n]" and
  "our second paper [n]" — never describe the combined body as if it were only the second paper.
  References distribute across both; related work borrowed from one paper is adapted to the combined
  body, not pasted. If the work claims shared machinery ("our algorithm"), say which paper
  introduced it.

## 12. Venue and format variants

| Venue (house examples) | Structural markers | Citation style |
|---|---|---|
| IEEE conference (Collapse) | `IEEEtran` `[conference]`, `\section{}`, abstract + IEEEkeywords, Acknowledgments optional | `\cite{key}` author-year render, keys `authorYEARword` |
| ACM (PEARC '24) | `acmart`, ABSTRACT, CCS CONCEPTS, KEYWORDS, numbered `\section{INTRODUCTION}`, optional `FUTURE WORK` section | numeric [n], "Fig. 1", "Eq. 1" |
| IJACSA journal | two-column IEEE-style, `Abstract—`, `Keywords—`, roman numerals `I. INTRODUCTION`, `Algorithm 1` with Require/Ensure | numeric [n], "Fig. 1", "Equation 1" |
| Proposal / dissertation | roman-numeral chapters, roman subsections `II-A`, `CONTENTS`, one bibliography for all studies | numeric [n] per chapter context |

Cross-cutting habits in all four: roadmap paragraph at the end of the introduction; figure captions
that state the takeaway, not just the contents; tables whose captions define every abbreviation;
exact numbers with two decimals in prose (or "approximately X%" against literature values); acronyms
spelled out at first use ("Visual Geometry Group 16-layer network (VGG16)"); inline definitions of
terms we coin or reuse unusually ("We define resource-constrained as anywhere memory, compute, or
energy is scarce/limited.").

## 13. Strunk & White alignment (The Elements of Style is the prose authority)

The house style follows these rules from *The Elements of Style*; check drafts against them:

| S&W rule | House behavior |
|---|---|
| Use the active voice | "we introduce / we evaluate"; passive only for computations ("is computed") |
| Put statements in positive form | "structured pruning enables direct reductions" not "unstructured fails to..." |
| Use definite, specific, concrete language | exact numbers, named architectures, named datasets |
| Omit needless words | no throat-clearing ("It is worth noting that..."), no empty intensifiers |
| Avoid a succession of loose sentences | vary rhythm; one short punch sentence per paragraph is welcome |
| Express coordinate ideas in similar form | parallel contribution bullets; "first ..., second ..., finally ..." |
| Keep related words together | "the layers that are selected for replacement" not "the layers are replaced which are selected" |
| In summaries, keep to one tense | results recaps in past ("we saw"), claims in present ("these results confirm") |
| Place the emphatic words at the end | the takeaway clause closes the sentence ("...in one pass.") |
| Do not overwrite / overstate; avoid qualifiers | "near-lossless", "up to 90.65%", never "revolutionary" |
| Do not explain too much | let results speak; one "That is," restatement, not three |
| Revise and rewrite | the papers carry commented-out earlier drafts — iterate visibly |

Register note: the PEARC '24 paper contains ornate phrases ("assumes a pivotal role", "fostering
transparency"). The recent papers (Collapse, IJACSA, Proposal) are plainer and tighter; the tight
register is the target. When in doubt, cut the adjective.

## 14. Source provenance (what to reread for what)

| Source in `Writings/` | Read it for |
|---|---|
| `Generic-Technical-Paper-Skeleton.pdf` | section rhetoric: abstract contract, intro order, related-work fairness, evaluation triad, conclusion moves |
| `3626203.3670522.pdf` (PEARC '24) | framework/tool papers: technique subsections, use-case enumeration, future-work voice |
| `Exploring_Unstructured_Pruning__IJACSA.pdf` | empirical-analysis papers: findings bullets, validation against literature, stage/terminology discipline |
| `Proposal.pdf` | multi-study voice, lessons-learned synthesis, proposed-work chapters, coining terms |
| `Collapse/` (LaTeX source) | IEEE template, macros, algorithm/table/figure formatting, related-work paragraph formula |
| `Strunk & White - The Elements of Style, 4th Edition.pdf` | prose rules (Section 13) |
| `cyber physical systems.pdf` | scanned; no text layer — not yet extracted (OCR needed) |
| `meeting_min.txt` (repo root) | proposal review meeting: background/related-work outline and ordering, pattern/parallelism discipline, equation and algorithm introduction rules, the reviewer why-chain, overlength handling |
