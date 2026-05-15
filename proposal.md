---
project_name: "Ingot — Scale-Invariant Transformers: Character Embedders, Depth-wise Token Compression, and Fractal Self-Attention"
status: "proposal"
lead: "Antreas Antoniou"
start_date: "2026-05-05"
created_date: "2026-05-04"
last_updated_date: "2026-05-04"
tags: [ingot, compression, fractals, self-attention, byte-level, efficient-transformers, daedalus]
related_projects: [chronos, intuitus, mneme, daedalus, deep_self_attention]
participants: [Antreas Antoniou]
pillars: [architecture, efficiency, scale-invariance]
---

# Ingot — Scale-Invariant Transformers

> **Core premise.** Self-attention + compression + fractals, unified in a single
> backbone. A transformer whose input is raw bytes/pixels (not BPE/patches),
> whose token count *shrinks with depth*, and whose layer operator is a small,
> shared transformer applied **window-wise** over the context — depth-agnostic
> and scale-agnostic.

## 0. TL;DR

Three composable ideas, one architecture, one headline experiment:

1. **E — Element-level mini-transformer embedder.** Replace BPE-then-linear
   (text) or patch-linear (vision) with a tiny transformer that *reads* raw
   bytes/pixels and emits the first token embeddings. This learns associative
   input priors instead of hard-coding them as a frozen tokenizer.
2. **C — Depth-wise token compression.** The number of tokens at layer `ℓ`
   shrinks with depth via learned merge/pool operators. Early layers attend
   locally over many tokens; late layers attend globally over few. Compute is
   spent where information is denser.
3. **F — Fractal layer cell.** A single small transformer *cell* of context
   length `M ≪ N` is shared across all backbone layers and applied
   **convolutionally** (windowed) over the full context at each layer. One set
   of parameters per cell; the network's "depth" becomes iterations of the same
   operator at different effective scales. Scale- and depth-agnostic filters by
   construction.

**Headline comparison (phase 1).** Strict byte-level next-token prediction
baseline (B0) vs. Ingot-full (E+C+F), on byte-level TinyStories, at
**equal-tokens** and **equal-FLOPs**, reported against two ablation ladders
(E → E+C → E+C+F; E → E+F → E+C+F). ≥ 3 seeds per cell. Success threshold ≥ 3×
seed-noise std on val bits-per-byte, plus Pareto dominance on `(FLOPs, bpb)`.

Phase-1 compute budget: **≤ 50 single-GPU-hours on A100-40GB**, single node,
via forge.

---

## 1. Status and framing

**Status.** Proposal (v0). Parent: [DAEDALUS](../../hearth/axiotic/research-archivum/08_ai_research_projects/daedalus/). Sibling: [Chronos](../chronos/) (shares the small decoder-only backbone conventions, FLOP-counting, run-layout, and parity protocol). Ingot is architectural; Chronos is objective-based; they are **orthogonal** and cross-compose (Ingot backbone can take a Chronos triad objective in v2).

**Why this project, why now.** Transformer efficiency work has splintered into
four camps — efficient attention (Performer, Linformer, Nyström), sliding /
hierarchical attention (Longformer, Mistral, Swin, MEGABYTE), token merging /
pruning (ToMe, TokenLearner, Perceiver), and shared-depth recurrence (Universal
Transformer, ALBERT). Each camp addresses one inefficiency in isolation.
Ingot's bet is that **all three inefficiencies compound and should be attacked
jointly** inside one backbone with a single unifying principle (fractality), at
a scale where ablations are cheap and attribution is clean.

**Why minimum compute.** The claims are architectural, not scaling. If any
component needs >10⁹ tokens or >100M params to show a signal, the component is
wrong. Phase 1 deliberately operates inside the **"one-GPU-day-per-result"**
envelope.

---

## 2. Research objective and hypotheses

**RO-Ingot.** At matched training FLOPs and matched training data, does a
backbone with element-level embedding (E), depth-wise token compression (C),
and a shared fractal cell operator (F) exceed a standard next-token-prediction
transformer on byte-level language modelling at ≤ 30M parameters?

### Hypotheses

- **H1 (E).** A 2–4 layer char-level mini-transformer embedder matches or
  beats GPT-2 BPE + linear embeddings on byte-level val NLL at equal FLOPs,
  *because* it learns sub-lexical associative structure (morphology, spelling
  regularities, punctuation patterns) that a frozen tokenizer hard-codes
  imperfectly.

- **H2 (C).** Progressive token compression with depth (e.g.
  `T_ℓ = T_0 · r^ℓ`, `r ∈ {0.5, 0.7}`) reallocates compute to higher-level
  semantic positions and **lowers NLL per FLOP** relative to constant-width
  backbones, without hurting absolute NLL at a matched compute target.

- **H3 (F).** A shared fractal cell of context length `M` applied windowed
  over the context with stride `S`, iterated `L` times, yields **equal or
  better val NLL than a standard `L`-layer full-attention stack at 1/k the
  FLOPs** (where `k = N/M · (some constant)`), by learning scale-invariant
  filters that are reusable across depth.

- **H4 (unified).** E + C + F compose with no more than additive seed noise
  in loss (no catastrophic interaction), and their combined gain on the
  `(FLOPs, bpb)` Pareto exceeds the sum of their individual gains (mild
  super-additivity predicted by the shared-inductive-bias argument).

### Key questions

- What is the right cell size `M` and stride `S` for F? (`M ∈ {32, 64, 128}`,
  `S ∈ {M/2, M}`.)
- What compression schedule `r` for C best preserves information? Hard pool,
  soft merge, or learned cross-attention to fewer queries?
- Does the char-embedder benefit from being autoregressive internally (sees
  left-context only) or bidirectional within the byte window?
- Where does F break? At what `M/N` does the fractal stack begin to
  underperform full attention?

---

## 3. Method

### 3.1 Notation

- Input sequence of raw elements (bytes or pixels) `u_1, …, u_U ∈ V_elem`.
- Window size `W` for the element embedder; produces `T_0 = ⌈U / W⌉` tokens at
  the backbone's input.
- Backbone operates over `(B, T_ℓ, D)` at layer `ℓ`. `T_0 ≥ T_1 ≥ … ≥ T_L`.
- Fractal cell is a transformer of context length `M` and hidden size `D`,
  with parameters `Θ_cell`; shared across all backbone layers.
- Present head `P(h_T) → V_elem_next` (byte logits).

### 3.2 E — Element-level embedder

A 2–4 layer causal transformer over a window of `W` raw elements (default
`W = 16` bytes for text, `W = 16` pixels for vision with `4×4` patches),
hidden `d_embed ∈ {128, 192}`, emitting one summary embedding per window
(last-token hidden state or a learned CLS). Outputs `(B, T_0, D)` for the
backbone.

```
for t in 0 .. T_0-1:
    window = u[t·W : (t+1)·W]         # length W
    e_t    = EmbedTxf(window)[-1]     # or [CLS]
```

Baseline-friendly note: at `W = 1` and 0 layers, this degenerates to a learned
per-byte embedding — we test that explicitly as an ablation (E₀).

### 3.3 C — Depth-wise token compression

Two interchangeable compressors between backbone stages:

- **C-pool.** Non-overlapping mean-pool over groups of `1/r` adjacent tokens.
  Cheap, parameter-free, sane baseline.
- **C-merge.** ToMe-style bipartite matching with learnable gate; keeps the
  interpretable top-`T_{ℓ+1}` tokens by saliency.
- **C-xattn.** Perceiver-style cross-attention from `T_{ℓ+1}` learned queries
  into the `T_ℓ` stage outputs. Most expressive, highest-cost.

Default schedule: `T_ℓ = ⌈T_0 · r^ℓ⌉`, `r = 0.7`, keeping `T_L ≥ 8` at the
deepest stage. Residual path carries uncompressed summary statistics (mean,
max) to the next stage to protect against pathological over-pooling.

### 3.4 F — Fractal layer cell

One `CellTxf` (small decoder-only transformer) of context length `M`, hidden
`D`, depth `d_cell ∈ {1, 2}`, shared across all `L` backbone layers and all
windows within a layer.

Applied per layer over the current token sequence `h ∈ R^{T_ℓ × D}`:

```
for start in 0, S, 2S, …, T_ℓ - M:         # strided windows
    h[start : start+M]  ←  h[start : start+M]
                           +  CellTxf(h[start : start+M])
```

Boundary handling via standard reflective or causal-pad. Causal constraint on
the overall sequence is enforced by (i) the cell being itself causal and (ii)
windows being processed strictly left-to-right. Global information flow across
windows emerges across layers via overlap (`S < M`) and via C's
compression stages that cross-mix distant windows.

FLOP accounting: each layer's cost is `(T_ℓ - M)/S + 1 ≈ T_ℓ / S` cell
evaluations, each `O(M² · D)`. For `M = 64`, `S = 32`, `T = 512`: ~16 cell
evals × 64² flops/D-unit vs. 512² for full attention — a **16× per-layer
speedup** at identical `D`, plus the layer parameters are shared across depth.

### 3.5 Ingot full

The composed backbone:

```
u  →  E  →  (T_0, D)
     →  Stage_0:  apply F (windowed CellTxf)  →  C  →  (T_1, D)
     →  Stage_1:  apply F                     →  C  →  (T_2, D)
     …
     →  Stage_{L-1}: apply F                   →  (T_L, D)
     →  upsample (repeat/learned)              →  (T_0, D)
     →  PresentHead  →  bytes logits
```

Upsampling at the output is required because the loss is per-byte. The
simplest choice is "broadcast the compressed token back over its originating
window", followed by a small linear. This mirrors the U-Net pattern.

### 3.6 Strict baseline (B0)

Standard decoder-only transformer, learned per-byte embeddings, full attention
at every layer, no compression, next-byte CE loss. Matched `D`, `L`,
`mlp_ratio`, position encoding (RoPE), regularisation. Reports as B0-byte.

**Auxiliary baseline B1.** GPT-2 BPE + linear embeddings, same backbone
geometry, reporting bits-per-byte via the fixed tokenizer's byte-per-token
ratio. Included to anchor against the ecosystem standard.

---

## 4. Minimum-compute, maximum-signal task

### 4.1 Primary: byte-level TinyStories (P0)

- **Source.** `roneneldan/TinyStories` (Hugging Face).
- **Vocab.** 256 bytes + a few specials (`<bos>`, `<eos>`, `<pad>`).
- **Sequence length.** `N = 1024` bytes (≈ 1 story on average).
- **Splits.** 99/1 train/val by row hash, deterministic.
- **Tokens/run.** ≈ 100M bytes per run (fits in ≈ 40 min on A100-40GB).

**Why byte-level TinyStories as the single-task backbone of this project**:

- **Directly tests E.** A char embedder is only interesting when the input is
  actually raw characters. Byte-level TinyStories is the cleanest E-benchmark
  extant.
- **Strong signal at tiny scale.** Story coherence emerges well below 100M
  params; LLM-judge scores discriminate architectures at 5–20M params.
- **Cheap seeds.** 3-seed runs fit inside a few hours. Ablation grid (~20
  cells × 3 seeds) fits in one GPU-day.
- **Clean NTP comparison.** No tokenization asymmetry clouds the NTP
  baseline: both sides see the same 256-symbol alphabet at the same positions.

### 4.2 Secondary sanity check: enwik8 (P1, gated)

Standard bits-per-byte benchmark, 90M/5M/5M byte split. Only runs if phase 1
produces a win on TinyStories. Reports for comparability with the existing
literature; not on the critical path.

### 4.3 Deferred: pixel-level CIFAR-10 (P2, phase 2)

Natural generalisation of E+C+F to images (4×4 pixel windows → patch tokens →
compression → upsample), validating the "scale-agnostic" claim on a second
modality. Only pursued if phase 1 produces a win.

---

## 5. Experiment matrix

### 5.1 Ablation ladder

All cells on byte-level TinyStories, matched `D = 384`, `L = 6`,
`mlp_ratio = 4`, RoPE, dropout 0.0. Cells differ only in the architectural
axis stated.

| ID     | Embedder | Compression | Layer op           | Params (approx.) | Purpose                              |
|--------|----------|-------------|--------------------|------------------|--------------------------------------|
| B0     | per-byte | none        | full attention     | ~11M             | strict byte NTP baseline             |
| B1     | GPT-2 BPE| none        | full attention     | ~11M + emb       | ecosystem anchor                     |
| E₀     | W=1, 0 lyr | none      | full attention     | = B0             | sanity: E collapses to B0            |
| E      | W=16, 2 lyr | none     | full attention     | +~0.5M           | test H1 (char embedder)              |
| C      | per-byte | r=0.7, pool | full attention     | ~= B0            | test H2 (compression alone)          |
| F      | per-byte | none        | shared cell M=64   | ~3M              | test H3 (fractal alone)              |
| E+C    | E        | C-pool      | full attention     | +~0.5M           | interaction check                    |
| E+F    | E        | none        | shared cell        | +~0.5M           | interaction check                    |
| C+F    | per-byte | C-pool      | shared cell        | ~3M              | interaction check                    |
| Ingot  | E        | C-merge     | shared cell M=64   | ~4M              | headline                             |
| Ingot⁺ | E        | C-xattn     | shared cell M=128  | ~6M              | expressive variant                   |

**Compressor sub-sweep** (on E+C and Ingot): `C ∈ {pool, merge, xattn}`,
`r ∈ {0.5, 0.7, 1.0}`.

**Cell sub-sweep** (on F and Ingot): `M ∈ {32, 64, 128}`, `S ∈ {M/2, M}`,
`d_cell ∈ {1, 2}`.

Every reported cell: ≥ 3 seeds. Every claim: equal-tokens **and** equal-FLOPs.

### 5.2 Parity protocols

Imported verbatim from the Chronos protocol (§5.3 of `chronos/SPEC.md`):
closed-form FLOPs counter logs `cumulative_flops` per step; equal-FLOPs
comparisons extend the baseline's `max_steps` until its `cumulative_flops`
matches the variant's.

### 5.3 Pass/fail thresholds

A cell *wins over B0* iff either:

- **Equal-FLOPs win.** Lower val bpb by ≥ 3× seed-std at matched
  `cumulative_flops` over 3 seeds.
- **Pareto dominance.** Its `(cumulative_flops, bpb)` curve dominates B0's
  over the [10%, 100%] of budget range.
- **Downstream win.** LLM-judge coherence ≥ 0.3 points higher on a 1–5 rubric
  at parity, 200 samples per run.

A cell *falsifies its hypothesis* iff it is dominated by B0 on all three
criteria across the full sub-sweep.

---

## 6. Metrics

- **Primary.** Validation bits-per-byte (bpb).
- **Efficiency.** `(cumulative_flops, bpb)` Pareto curve; `(wall_clock, bpb)`
  Pareto curve as cross-check.
- **Downstream.** LLM-judge coherence (1–5 rubric, 200 samples, fixed prompts;
  identical to Chronos's harness).
- **Long-range.** Synthetic fact-recall probe: fact inserted at byte offset
  `d ∈ {50, 200, 500, 900}`, queried at end of story; report exact-match recall
  vs. `d`.
- **Health.** Per-stage token activity (mean / std of hidden norms) and
  per-cell parameter gradient norms; used to detect compression collapse and
  fractal-cell starvation.

---

## 7. Compute budget (phase 1)

| Axis                              | Cells | Seeds | GPU-hr/run | Subtotal |
|-----------------------------------|-------|-------|------------|----------|
| Headline matrix (B0 + 10 cells)   | 11    | 3     | 0.7        | ~23      |
| Compressor sub-sweep              | 6     | 3     | 0.7        | ~13      |
| Cell sub-sweep                    | 6     | 3     | 0.7        | ~13      |
| Equal-FLOPs extended baselines    | —     | —     | —          | ~5       |
| Headroom / debug                  | —     | —     | —          | ~5       |
| **Total**                         |       |       |            | **≈ 60** |

All on a single A100-40GB via forge. Phase 2 (enwik8 sanity + CIFAR pixel) is
an additional ~40 GPU-hr if-and-only-if phase 1 wins.

---

## 8. Milestones

- **W0** — Repo skeleton: backbone + per-byte tokenizer + B0 trainer.
  Reproduce a known bpb number (e.g. byte-level TinyStories baseline from
  literature) to ±0.05.
- **W1** — E implementation + ablation vs. B0. **Gate:** E matches B0 at equal
  FLOPs or better.
- **W2** — C implementation + {pool, merge, xattn} sub-sweep. **Gate:** at
  least one compressor ties B0 while freeing ≥ 20% FLOPs.
- **W3** — F implementation + cell sub-sweep. **Gate:** F matches B0 at ≤ 1/3
  of B0's per-layer FLOPs for some `(M, S)`.
- **W4** — Ingot composition + full headline matrix. **Gate:** Ingot wins over
  B0 on ≥ 1 of {equal-FLOPs, Pareto, downstream}.
- **W5** — Writeup in the research entry, plus (if gates pass) enwik8 sanity
  check.

Each gate is binary. Failing any gate triggers the *risk protocol* (§10)
before moving to the next milestone.

---

## 9. Repo layout (proposed)

```
src/ingot/
  data/
    bytes.py                 — byte-level TinyStories loader, packing, cache
    enwik8.py                — (phase 2) enwik8 loader
    pixels.py                — (phase 2) CIFAR pixel/patch loader
  models/
    embedder.py              — E: element-level mini-transformer
    compress.py              — C: pool / merge / xattn compressors
    cell.py                  — F: shared fractal cell; windowed apply
    backbone.py              — Ingot composition; B0 strict backbone
    heads.py                 — per-byte PresentHead, optional aux heads
  training/
    trainer.py               — loop, JSONL logging, checkpointing
    flop_counter.py          — closed-form FLOPs/step (imported pattern)
  eval/
    bpb.py                   — val bits/byte
    coherence.py             — LLM-judge harness (shared with chronos)
    probes.py                — fact-recall probe
  utils/
    config.py                — RunConfig dataclass, YAML loader
    seed.py, logging.py      — seeding, rich logger
configs/                     — YAML per (modality, variant)
scripts/                     — fire-based train/eval/sweep entry points
tests/                       — pytest: causality, ema (if used), fractal-cell
                               windowing, compression invariants
experiments/runs/            — per-run artifacts (gitignored content)
```

Naming and layout deliberately parallels `chronos/` so tooling (FLOP counter,
LLM-judge, run directories) is re-usable.

---

## 10. Risks and mitigations

- **R1 — E underperforms BPE at matched FLOPs.**
  *Mitigation:* test `W ∈ {8, 16, 32}` and `d_embed ∈ {128, 192, 256}`; include
  a per-byte `E₀` sanity ablation so we can attribute the embedder's
  contribution cleanly.
- **R2 — Compression over-pools; late layers starve.**
  *Mitigation:* residual uncompressed summary path; monitor per-stage hidden
  norm collapse (`mean_norm < 0.1 · input_norm` over 1k steps → abort).
  Compressor sub-sweep covers parameter-free and learned variants.
- **R3 — Fractal cell underfits (shared params too few).**
  *Mitigation:* allow a small **per-layer conditioning vector** (`γ_ℓ` added
  to the cell's input) so the shared cell is modulated by depth — cheap, keeps
  the "scale-agnostic filter" spirit.
- **R4 — Windowed F cannot propagate global information.**
  *Mitigation:* overlap (`S < M`); and rely on C to mix distant windows across
  stages. Diagnostic: fact-recall probe at `d = 900` — if it collapses
  relative to B0, global propagation is broken.
- **R5 — Upsampling from `T_L` to `T_0` hurts NTP.**
  *Mitigation:* test `{broadcast, broadcast+linear, cross-attention}`
  upsamplers; default to broadcast+linear.
- **R6 — Seed noise larger than expected.**
  *Mitigation:* if 3-seed std ≥ 0.05 bpb, bump to 5 seeds before any claim.
- **R7 — FLOP counter mismatch with reality.**
  *Mitigation:* cross-check one run per milestone with `torch.profiler`; log
  wall-clock as a second "budget axis" alongside FLOPs.
- **R8 — Scope creep.**
  *Mitigation:* phase 2 (pixels, enwik8, triad-objective composition) is
  gated on phase-1 wins only. No paper draft inside this repo; writeup lives
  in the research entry (same policy as Chronos).

---

## 11. Relationship to prior work

- **Universal Transformer** (Dehghani et al., 2018) — shares layer weights
  across depth. F generalises this by also sharing across *context positions*
  via a cell of size `M < N`.
- **MEGABYTE** (Yu et al., 2023) — hierarchical byte-level modelling with
  local + global transformers. Ingot's C stages are a learnable hierarchy; F
  replaces the local transformer with a shared cell.
- **Perceiver / Perceiver-IO** (Jaegle et al., 2021) — cross-attention to
  fewer latents. C-xattn is exactly this pattern, instantiated in a stage.
- **ToMe / Token Merging** (Bolya et al., 2022) — ToMe-style merge is the
  C-merge option.
- **ByT5 / CANINE** (Xue et al., 2021; Clark et al., 2021) — byte-level /
  char-level models. E is their "first stage" trained end-to-end inside an NTP
  objective rather than an encoder.
- **ALBERT** (Lan et al., 2019) — parameter sharing across encoder layers,
  classification objective. Ingot is decoder/NTP and shares at the
  sub-layer/window granularity.

The distinctive claim: **all three** inefficiencies (input alphabet, depth-wise
token redundancy, per-layer O(N²) cost) are attacked inside one backbone by
one unifying *fractal* principle — the same small operator reused at different
scales.

---

## 12. Success criteria (contractual)

Phase 1 is **successful** iff:

- B0 is reproduced to within ±0.05 bpb of a public byte-level TinyStories
  reference.
- At least one Ingot variant beats B0 on ≥ 1 of {equal-FLOPs bpb, Pareto
  dominance, LLM-judge coherence} by ≥ 3× seed-std over 3 seeds.
- All ablation gates (W1–W4) document either a pass with data or a clean
  falsification of their sub-hypothesis (H1 / H2 / H3).
- The full headline matrix (§5.1) is recorded with artefacts in
  `experiments/runs/`, and a phase-1 summary note is written in the research
  entry.

Phase 1 is **decisively falsified** iff B0 dominates *every* Ingot variant on
*every* criterion across the full headline matrix and both sub-sweeps. In that
case, the project closes with a negative-result writeup — that is also a
valuable deliverable.

---

## 13. Versioning

This is proposal **v0** (draft). Material changes — new dataset on the
critical path, new objective family, or a scope expansion beyond phase 1 —
bump to v1 with a `CHANGELOG.md` entry. Minor edits (typos, defaults,
clarifications) edit in place. On project activation the status in the YAML
frontmatter flips from `proposal` → `active`, and a companion
`SPEC.md` is drafted mirroring `chronos/SPEC.md`.

---

## 14. Links

- Parent: [DAEDALUS](../../hearth/axiotic/research-archivum/08_ai_research_projects/daedalus/)
- Sibling (objective-axis): [Chronos](../chronos/) — shares backbone
  conventions, FLOP counting, run layout, and parity protocol.
- Forge repo: `forge/repos/axiotic/ingot/` (this repo) — experiments,
  code, configs.
- Forge launcher pattern: `scripts/forge_launch.py` (to be imported from
  Chronos).
