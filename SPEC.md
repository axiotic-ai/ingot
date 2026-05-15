# Ingot — Implementation & Test Spec (v1.1)

> **Authoritative.** Single source of truth for what gets built and what gets tested.
> If a config, script, or test contradicts this document, the document wins
> until amended. v1.1 supersedes v1.0 (the v1.0 issues are addressed inline; see §17).

- **Version:** v1.1 (drafted 2026-05-05)
- **Owner:** Antreas Antoniou
- **Parent:** [DAEDALUS](../../../forge/hearth/axiotic/research-archivum/08_ai_research_projects/daedalus/README.md)
- **Sibling:** [Chronos](../chronos/) — shares trainer, FLOP-counter, run-layout, parity protocol
- **Companion:** [proposal.md](proposal.md)

---

## 0. Reading guide

The proposal poses three orthogonal premises (E, C, F) that must be testable
**independently** before being composed. v1.1 is structured around that:

- **Phase 0 (§10.1) — Sanity.** B0 reproduces a known byte-NTP number; FLOP
  counter agrees with profiler; causality tests pass. ~10 GPU-hr.
- **Phase 1 (§10.2) — Singleton ablations.** E, C, F each tested against B0,
  one axis on at a time. ~15 GPU-hr.
- **Phase 2 (§10.3) — Pairs.** Only pairs whose singletons passed or tied B0.
  ~10 GPU-hr.
- **Phase 3 (§10.4) — Full Ingot + sweeps.** Headline matrix; 5 seeds for
  claims. ~20 GPU-hr.
- **Phase 4 (§10.5) — Scale & transfer (gated).** Larger seq_len, enwik8,
  CIFAR pixels. ~40 GPU-hr.

Each phase has a **binary gate** (§10) that must pass before the next phase
runs; failure triggers the risk protocol (§15) instead of phase advance.

---

## 1. Goals, non-goals, success

### 1.1 Goals

- Build **one** composable byte-level transformer backbone with three
  orthogonal axes — `embed.kind`, `backbone.layer_op`, `compress.enabled` —
  such that flipping any subset gives a clean ablation.
- Match Chronos's run-layout, FLOP-counter, and LLM-judge harness; reuse them.
- Demonstrate, on byte-level TinyStories, that **at least one of** E, C, F in
  isolation produces a measurable gain over B0; demonstrate that the union of
  the winning axes (Ingot) is at least additive on the `(FLOPs, bpb)` Pareto.
- Falsify cleanly when premises don't hold.

### 1.2 Non-goals (v1)

- No Chronos triad objective; no MNEME memory; no joint multimodal training.
- No frontier-scale runs. Default cap ~30M params; phase-0 runs ~5M.
- No paper draft inside this repo (writeup goes in the research entry).

### 1.3 Phase gates (binary)

- **G0 (after Phase 0).** B0 reproduces a public byte-NTP TinyStories number to
  ±0.05 bpb. FLOP counter agrees with `torch.profiler` to ±10% on one
  representative config. All causality tests (§11) pass. → unlock Phase 1.
- **G1 (after Phase 1).** ≥ 1 of {E, C, F} matches B0 (within 1 seed-std) or
  beats it on `(FLOPs, bpb)` Pareto. → unlock Phase 2 with the winners.
- **G2 (after Phase 2).** ≥ 1 pair of winners composes without catastrophic
  interaction (val_bpb degradation < 2× seed-std vs. better singleton).
  → unlock Phase 3.
- **G3 (after Phase 3).** Ingot wins over B0 on ≥ 1 of {equal-FLOPs bpb,
  Pareto, LLM-judge} by ≥ 3× seed-std over ≥ 5 seeds. Otherwise: write up
  negative-result note. Phase 4 runs **only on G3 pass**.

### 1.4 Success / falsification (contractual)

**Project successful** iff G3 passes **or** the project produces a clean
negative-result writeup with full artefacts when G1/G2/G3 fail.
Both outcomes are valid deliverables.

---

## 2. Notation

- `u_1 … u_U ∈ V_byte` — raw byte sequence (`|V_byte| = 256 + n_specials`).
- `W` — element-window size for **E**. `T_0 = ⌈U / W⌉`.
- `D` — backbone hidden width (`d_model`).
- `S` — number of **stages** (only if `compress.enabled=True`; else `S=1`).
- `T_s` — sequence length at the input of stage `s`. `T_0 ≥ T_1 ≥ … ≥ T_{S-1}`.
- `M`, `S_stride` — fractal-cell window length and stride along sequence.
- `Θ_cell` — parameters of the shared fractal cell (one tensor pack, reused at
  every application across stages and windows).
- `e_s(j)` — **monotone receptive-field map** of compressor in stage `s`:
  coarse position `j` after compression depends only on fine positions
  `0 .. e_s(j)`. (§4 contract C2.)

Symbol audit table:

| Symbol | Meaning | Where set | Type |
|--------|---------|-----------|------|
| `W` | E window size (bytes/token at backbone input) | `embed.window_size` | int |
| `D` | backbone hidden width | `backbone.d_model` | int |
| `M` | cell context length | `fractal.cell_M` | int |
| `S_stride` | cell window stride | `fractal.cell_stride` | int |
| `n_stages` | C compression stages count | `compress.n_stages` | int (≥ 1) |
| `n_layers` | layers per stage | `backbone.n_layers` | int |
| `d_cell_stack` | depth of cell's internal transformer | `fractal.d_cell_stack` | int |
| `r_s` | per-stage compression ratio T_{s+1}/T_s | `compress.target_ratio` | float (≤ 1) |

`d_cell` is **not** a symbol in v1.1 (avoid the v1.0 overload). The cell's
inner hidden width is **fixed to D**; its depth is `d_cell_stack`.

---

## 3. Module contracts

Each module has a **type signature** and a **causality property** (§4). The
backbone (§5) is the unique composer; modules never call each other directly.

### 3.1 ElementEmbedder `E`

**Signature:** `E : (B, U) uint8 → (B, T_0, D) float`.

**Variants:**

- `kind: "per_byte"` — learned table `byte_id → ℝ^D`, no transformer. `W = 1`,
  `T_0 = U`. **B0 default.**
- `kind: "element_txf"` — causal mini-transformer over `W`-byte windows,
  `n_layers ∈ {2, 3, 4}`, `d_embed ∈ {128, 192, 256}`, GELU, pre-norm,
  RoPE inside the window. Output for window `k` is the hidden state at
  **every** position `r ∈ {0..W-1}` (not just last). Linear `d_embed → D`.

**Causality property (E1).** Output at fine-token index `kW + r` (0 ≤ r < W)
depends only on bytes `0 … kW + r`, **not** on bytes `> kW + r`.

> Why "every position", not last-position-only: byte-level NTP requires a
> coarse representation that is causal **at byte resolution**, not just at
> window resolution. Emitting one fine token per byte (with strictly causal
> attention inside the window) preserves C1 (§4) without an MEGABYTE-style
> local decoder. Cost: `T_0 = U`, not `U/W` — but the *backbone* still operates
> over windows of `W` consecutive fine tokens that share E's parameters.
> See §5.2 for how the backbone uses the per-byte fine tokens efficiently.

**Optional sub-ablation (configurable, not default):**
`kind: "element_txf_window"` — last-position-only, `T_0 = U/W`. Used only to
test whether the per-byte resolution matters. Falsifies E1 inside the window
in the strict sense, but is byte-causal at window-end positions; treat as a
window-AR model (predicts only end-of-window bytes; loss masks accordingly).

### 3.2 StageOp (the F axis)

**Signature:** `StageOp : (B, T, D) → (B, T, D)`. Applied `n_layers` times per
stage. Two implementations:

#### 3.2.1 `layer_op: "full_attn"` (B0's path)

Standard pre-norm causal transformer block:
```
h ← h + Attention(LN(h))
h ← h + MLP(LN(h))
```
Heads `n_heads`, `mlp_ratio`, RoPE on positions `0..T-1`. Mask: strictly lower
triangular over `T`. **Distinct parameters per layer** (i.e., 4 layers × 4
parameter packs).

#### 3.2.2 `layer_op: "fractal_cell"` (the F implementation)

A single `FractalCell` module with parameters `Θ_cell` shared across **every
application** in **every stage** of **every window**. Optional depth
conditioning `γ_k ∈ ℝ^D` added to cell input, where `k` is the global
application index `s · n_layers + ℓ` (default `depth_cond: True`).

**Inner architecture:** pre-norm causal transformer of depth `d_cell_stack ∈
{1, 2}`, hidden `D`, `n_heads`, `mlp_ratio`, RoPE, GELU.

**Application along sequence length T:**

```python
windows = []
start = 0
while start + M ≤ T:
    windows.append((start, start + M))
    start += S_stride
if pad_last and (start < T):
    windows.append((T - M, T))    # right-aligned final window; overlap allowed

scratch = zeros_like(h)        # accumulates cell deltas
counts  = zeros(T)             # how many windows touched each position

for (a, b) in windows:           # left-to-right order is required (causality)
    delta = FractalCell(LN(h[:, a:b]) + γ_k)   # cell output, residual-shape
    scratch[:, a:b] += delta
    counts[a:b] += 1

# overlap-aware residual: average the deltas across overlapping windows
h ← h + scratch / counts.clamp(min=1).unsqueeze(-1)
```

This **resolves the v1.0 overlap-residual bug**: every position receives a
single-magnitude residual regardless of how many windows touch it.

**Cell causality:** strictly lower-triangular attention inside the cell
(within the M positions of the window).

**Window order:** strictly left-to-right (windows iterate by increasing
`start`). Since the cell is causal and the residual is additive,
information at position `t` depends only on positions `≤ t` within and
across windows.

### 3.3 Compressor `C`

**Signature:** `C_s : (B, T_s, D) → (B, T_{s+1}, D)`, applied between stages
`s` and `s+1` (only if `compress.enabled` and `s < n_stages-1`).

**Causality property (C2).** Output position `j` depends only on input
positions `0 … e_s(j)` for a non-decreasing map `e_s : ℕ → ℕ`.

**Implementations (declared in `compress.kind`):**

1. `kind: "xattn"` (default for headline): `T_{s+1} = ⌈T_s · r_s⌉` learned
   query slots cross-attend to keys from `h_s` with **causal bipartite mask**:
   query `j` may attend only to keys `i ≤ e_s(j)` where
   `e_s(j) = ⌈(j+1) · T_s / T_{s+1}⌉ − 1`. Keys/values from `h_s`,
   queries are learned per-stage. Output queries become `h_{s+1}`.

2. `kind: "merge"` (causal ToMe variant): only adjacent-pair merges of the
   form `i absorbs i-1` are permitted (token at index i is the merge of itself
   with its left neighbour, weighted by a learned saliency gate). Sequential
   merges produce `e_s(j)` as a strictly non-decreasing partition of `[0, T_s)`.
   Bipartite ToMe (the original) is **not** v1; we ship only its causal
   restriction.

3. `kind: "pool_prefix"` (cheapest baseline): coarse position `j` is the mean
   of fine positions `[b_s(j), b_s(j+1))` with non-decreasing partition
   `b_s`. Default: equal-width contiguous chunks (`b_s(j) = ⌊j · T_s /
   T_{s+1}⌋`). Non-overlapping; non-causal block pooling that bridges into the
   future is **forbidden** (assertion in code).

`compress.target_ratio: r_s ∈ (0, 1]` is the per-stage ratio. Cumulative
compression at stage S is `Π_s r_s`. Default `r_s = 0.7` for all `s`.

**Aux side-channel (optional, off by default):** `compress.n_aux: 0 | 128`. A
running mean (and optional max) of skipped fine positions is concatenated to
each coarse token's representation, then projected back to `D`. Used in
`Ingot+` only.

### 3.4 Upsampler `U`

**Signature:** `U : (B, T_{S-1}, D) × (B, T_0, D) → (B, T_0, D)`.
Maps post-compression coarse states back to fine resolution and produces
per-fine-token hidden vectors `g ∈ (B, T_0, D)`. Two arguments because the
upsampler always has access to E's pre-compression fine states (via residual,
see §5.3).

**Causality property (U1).** `g_i` depends only on coarse states whose
receptive field ends ≤ fine index `i` **and** on fine states `0 … i`.
Concretely: define `j*(i) = max{ j : (e_{S-1}(j) composed with all upstream
e_s) ≤ i - 1 }` — the last coarse index whose effective receptive field is
strictly prior to fine index `i`. Default rule for `j*`:

```
# Composed receptive-field map from coarse stage S-1 down to fine stage 0
def E_total(j):  # input: coarse index at last stage
    k = j
    for s in reversed(range(S-1)):
        k = e_s(k)
    return k     # fine-stage-0 index

j_star_minus_1(i) = max{ j : E_total(j) ≤ i - 1 }    # strictly prior coarse
```

The upsampler reads `c_i = h_{S-1}[j_star_minus_1(i)]` (for `i = 0`, a learned
start vector). It then mixes `c_i` with the local fine state `h_0[i]`:

**v1 default `mode: "broadcast_linear"`:**
```
g_i = LN( W_c · c_i + W_h · h_0[i] + W_pos · pos(i mod W) )
```
where `W_c, W_h, W_pos` are learned, `pos` is a sinusoidal table of length
`W`. Cheapest correct option.

**v1 alternative `mode: "mlp"`:** above, then 2-layer MLP on `g_i`.

`mode: "broadcast_only"` (no `h_0[i]` term, broadcast coarse only) is
**permitted only when `embed.kind = element_txf` and `W = 1`** (no fine path
exists otherwise); else it violates U1. Code assertion required.

> Why this is byte-causal: `c_i` is a coarse state whose receptive field ends
> strictly before byte `i`; `h_0[i]` is E's fine state at byte `i` which by
> E1 depends only on bytes `≤ i`. The sum is therefore byte-causal at index `i`.

### 3.5 PresentHead

**Signature:** `Head : (B, T_0, D) → (B, T_0, V)`.
Linear `D → |V_byte|`. Optional `head.tie_weights` to E's per-byte table
(only valid for `embed.kind = "per_byte"` and `mode = "broadcast_linear"`;
asserted in code).

---

## 4. Causality contract — invariants and tests

Four invariants. Each has a test in `tests/` (§11).

- **C0 (loss masks).** Padding bytes never contribute to training loss or to
  validation bpb. Test: `tests/test_loss_mask.py`.
- **C1 (byte causality, end-to-end).** For every config `cfg`, every batch,
  every position `i`: changing any `u_j` with `j > i` does not change
  `logits[:, i, :]`. Test: `tests/test_causality_e2e.py` (parametrised over
  the matrix in §10.2/10.3).
- **C2 (compressor causality).** For every compressor kind, the static
  receptive-field map `e_s(j)` is non-decreasing and the implementation
  matches the declared map.
  Test: `tests/test_compressor_mask.py`.
- **C3 (FLOP counter sanity).** Closed-form FLOP count is within ±10% of
  `torch.profiler` for a representative config of each `layer_op` and each
  `compress.kind`. Test: `tests/test_flop_sanity.py` (Phase-0 gate).

Test methodology for C1 (canonical):
```python
def test_c1(cfg):
    model = build_model(cfg).eval()
    x = random_bytes(B=2, U=cfg.data.seq_len_bytes)
    with torch.no_grad():
        y_ref = model(x)
    for trial in range(8):
        i = random.randint(0, cfg.data.seq_len_bytes - 2)
        x_perturbed = x.clone()
        x_perturbed[:, i+1:] = random_bytes_like(x[:, i+1:])
        y = model(x_perturbed)
        assert torch.allclose(y[:, :i+1], y_ref[:, :i+1], atol=1e-5)
```

---

## 5. Backbone composition

### 5.1 Module graph (axis-parameterised)

```
u (bytes, length U)
    |
    v
ElementEmbedder E [embed.kind]                  ->  h_0 ∈ (B, T_0, D)     # T_0 = U
    |
    v
for s in 0..n_stages-1:
    for ℓ in 0..n_layers-1:
        h_s ← StageOp [layer_op] (h_s)
    if s < n_stages-1:
        h_{s+1} ← Compressor [compress.kind] (h_s)
    |
    v
Upsampler U(h_{S-1}, h_0)                       ->  g ∈ (B, T_0, D)
    |
    v
PresentHead                                     ->  logits ∈ (B, T_0, V)
```

If `compress.enabled = False` then `n_stages = 1` and the upsampler is a
**no-op identity** (its own degenerate path: `g = h_0_after_stages`).
If `embed.kind = "per_byte"` then `T_0 = U` and E is just a lookup;
the rest of the graph is unchanged.

### 5.2 Axis configuration → ablation row

The matrix is generated mechanically from three flags:

| Row     | `embed.kind` | `layer_op`       | `compress.enabled` | Tests   |
|---------|--------------|------------------|--------------------|---------|
| **B0**  | per_byte     | full_attn        | false              | H₀      |
| **E**   | element_txf  | full_attn        | false              | H1 alone |
| **C**   | per_byte     | full_attn        | true               | H2 alone |
| **F**   | per_byte     | fractal_cell     | false              | H3 alone |
| **EC**  | element_txf  | full_attn        | true               | H1+H2 |
| **EF**  | element_txf  | fractal_cell     | false              | H1+H3 |
| **CF**  | per_byte     | fractal_cell     | true               | H2+H3 |
| **Ingot**  | element_txf | fractal_cell  | true (xattn)       | headline (H4) |
| **Ingot+** | element_txf | fractal_cell  | true (xattn, n_aux=128) | expressive |

**Param-budget parity.** B0 uses `n_layers = 4`. To match Ingot's parameter
count (which is reduced by F's weight-sharing), B0's `n_layers` is bumped
configurably (see §10.2). Logged in `summary.json` as `param_count`.

### 5.3 Residual to upsampler

The graph above shows the upsampler taking both `h_{S-1}` (post-compression)
and `h_0` (pre-stage). The fine-resolution residual is what makes
byte-causality work cleanly when `compress.enabled = True`. Implementation:
the backbone caches `h_0` (E's output) and passes it forward to `U`; the
stage stack does **not** see `h_0` after stage 0.

---

## 6. Datasets

### 6.1 byte-level TinyStories (P0 — primary)

- Source: `roneneldan/TinyStories` (HF hub).
- Vocab: 256 + `{<bos>=256, <eos>=257, <pad>=258}`.
- Packing: concatenate stories with `<eos>` between, prepend `<bos>` to the
  packed sequence, slice into `seq_len_bytes` (default **2048**, not 1024) chunks.
- Padding: pad final chunk per batch with `<pad>`; mask in loss (C0).
- Splits: 99/1 train/val by row-hash (md5 of story text mod 100 < 1).
- Cache: `experiments/data_cache/tinystories_bytes/<preproc_hash>/{train,val}.npy`.

**Why seq_len 2048 (not 1024):** with `W = 16`, `T_0 = 128`, and `cell_M =
32`, F windowing is non-trivial (4 non-overlapping windows; 7 with stride 16).
At seq_len 1024 it degenerates (T_0 = 64 ≈ 2 × M). Per-run cost: 16M bytes ×
batch 8 × 5000 steps = 80M bytes ≈ 30 min on A100.

### 6.2 enwik8 (P1 — gated, Phase 4)

Standard 90M/5M/5M byte split. Byte-level only. Reports bpb (= bpc on the
ASCII subset). Seq_len 2048 default; sweep up to 4096 if memory allows.

### 6.3 CIFAR pixels (P2 — deferred, Phase 4 only)

Spec hooks via `embed.kind = "element_pixel"` and `head.kind = "pixel"`.
Implementation deferred until G3 passes.

---

## 7. Training & optimisation

### 7.1 Optimiser and schedule

- AdamW: `lr = 3e-4`, `betas = (0.9, 0.95)`, `weight_decay = 0.1`, `eps = 1e-8`.
- Schedule: linear warmup over `warmup_frac × max_steps` (default 5%);
  cosine decay to `0.1 × lr`.
- Grad clip: L2 norm 1.0.
- Precision: `bfloat16` on CUDA (A100); `float32` on MPS.
  Cell forward is autocast-safe.
- Gradient accumulation: `accum_steps` supported.

### 7.2 Defaults (Phase-0 / Phase-1 base, byte TinyStories)

| field            | B0 default | Ingot default |
|------------------|------------|---------------|
| `seq_len_bytes`  | 2048       | 2048          |
| `batch_size`     | 8          | 8             |
| `d_model`        | 256        | 256           |
| `n_heads`        | 4          | 4             |
| `mlp_ratio`      | 4          | 4             |
| `n_layers`       | 4          | 4             |
| `n_stages`       | 1          | 3             |
| `cell_M`         | —          | 32            |
| `cell_stride`    | —          | 16            |
| `d_cell_stack`   | —          | 1 (Phase 0/1), 2 (Phase 3) |
| `W`              | 1          | 16            |
| `n_embed_layers` | 0          | 2             |
| `target_ratio`   | —          | 0.7           |
| `compress.kind`  | —          | xattn         |
| `max_steps`      | 5000 (P0/P1) | 5000 (P0/P1) |

Phase-3 headline runs: `max_steps = 20000`, `batch_size = 16`, 5 seeds.

### 7.3 Run artefacts

Per-run directory `experiments/runs/<run_id>/`:

- `config.yaml` — fully resolved (defaults filled).
- `metrics.jsonl` — one line per eval: `{step, bytes, flops, train_loss,
  val_bpb, peak_vram, wall_seconds}`.
- `summary.json` — final and best `val_bpb`, `param_count`, total wall time,
  `precision_used`.
- `samples.txt` — optional decoded generations for sanity (8 samples × 200
  bytes each).
- `checkpoints/last.pt`, `checkpoints/best.pt` — gitignored.

`run_id` format: `ingot_<row>_<seed>_<YYYYMMDD-HHMMSS>_<short_hash>`
(short_hash = first 6 chars of `sha256(resolved_config_yaml)`).

---

## 8. FLOP accounting

### 8.1 Per-step FLOPs formula

```
FLOPs_step =
    FLOPs_E
  + Σ_{s=0..S-1} [ n_layers · FLOPs_stage_op(s) ]
  + Σ_{s=0..S-2}    FLOPs_compress(s)
  + FLOPs_upsample
  + FLOPs_head
```

Each term is closed-form. Concretely, with `D = d_model`, `H = n_heads`,
`R = mlp_ratio`:

- `FLOPs_block_full_attn(T) = 4·D² T (proj qkv+o) + 2·H·T²·(D/H) (attn) + 2·R·D²·T (mlp)`
  — the standard 12·T·D²·(1+R/3) approximation **plus** the `2·H·T²·(D/H)` attention term, which is the term F is trying to reduce. Both terms must be logged separately for the FLOPs Pareto comparison to be meaningful.
- `FLOPs_block_fractal_cell(T, M, S_stride, d_stack)` =
  `num_windows(T, M, S_stride) · d_stack · FLOPs_block_full_attn(M)`
  where `num_windows(T, M, S_stride) = (T - M) // S_stride + 1` plus 1 if
  `pad_last and (T - M) % S_stride != 0`.
- `FLOPs_xattn(T_in, T_out) = 2·D² · (T_in + T_out) (kv+q proj) + 2·T_in·T_out·D (attn) + 2·D²·T_out (out proj)`.
- `FLOPs_upsample = T_0 · D · (3D + W) (broadcast_linear) | + 2·T_0·D² (mlp)`.
- `FLOPs_head = T_0 · D · |V_byte|`.
- `FLOPs_E_per_byte = T_0 · D · |V_byte|` (just the lookup; trivially zero).
- `FLOPs_E_element_txf = T_0/W · n_layers_embed · FLOPs_block_full_attn(W)` over
  `d_embed`, then `T_0 · D · d_embed` projection.

Both forward and backward are counted: `FLOPs_step ≈ 3 × FLOPs_forward_step`
(standard 1× forward + 2× backward approximation; documented with the formula).

### 8.2 Counter implementation

`src/ingot/training/flop_counter.py` exposes:
- `flops_forward(cfg, T) -> dict` returning a dict broken down by component.
- `flops_step(cfg, T) -> int` returning total `(forward × 3)`.
- `verify_against_profiler(cfg, T) -> float` returning the max-component
  relative error vs. `torch.profiler.profile` on a single forward+backward
  pass. Used by `test_flop_sanity.py` (C3) at Phase 0 gate.

### 8.3 Cumulative-FLOPs logging

`metrics.jsonl` records `flops` (cumulative) per eval row. Computed as
`step × flops_step(cfg, seq_len_bytes) × batch_size × accum_steps`.

---

## 9. Parity protocols

### 9.1 Equal-tokens

Two runs at the same `total_bytes = max_steps × batch_size × seq_len_bytes ×
accum_steps`. Default comparison mode for Phase 1.

### 9.2 Equal-FLOPs (direction-agnostic)

Goal: compare two runs at matched cumulative FLOPs.

Algorithm:
1. Identify the **cheaper** run (lower FLOPs at the same step count); call
   it `R_cheap`. The other is `R_dense`.
2. Extend `R_cheap.max_steps` until `R_cheap.cumulative_flops ≥
   R_dense.cumulative_flops`.
3. Re-evaluate `val_bpb` at the matched FLOP point on both runs.
4. If the cheap run is the variant (e.g., F succeeds at being cheaper),
   extend the variant. If the cheap run is B0 (e.g., F is more expensive than
   expected), extend B0. **The protocol does not assume direction.**

This **resolves the v1.0 protocol bug** that hard-coded "extend B0".

Implementation: `flop_parity.match_to_run` in `RunConfig` points at a peer
run's `metrics.jsonl`. The trainer extends `max_steps` lazily until peer
FLOPs are matched, then writes a final eval and stops.

### 9.3 Param-count parity (auxiliary)

Logged but not enforced for cell-vs-non-cell comparisons (F intentionally has
fewer params via weight sharing). For non-F variants, `param_count(B0) ≈
param_count(variant) ± 15%` is enforced by tuning `n_layers` or `d_embed`.
Logged in `summary.json`.

---

## 10. Phased experiment plan

### 10.1 Phase 0 — Sanity (≈ 10 GPU-hr)

**Target.** B0 at `d_model=256, n_layers=4, seq_len=2048, batch=8,
max_steps=5000, 3 seeds`. Reproduce a known TinyStories byte-NTP number
(reference target: `val_bpb ≈ 1.4` ± 0.1; locked in `experiments/refs/`
once measured once).

**Required outputs:**
- B0 reproduces ref ± 0.05 bpb on 3 seeds.
- All causality tests pass (C0–C2).
- C3 (FLOP counter vs. profiler) ≤ 10% error on B0.
- One full Ingot config builds, forwards/backwards, and trains for 100 steps
  without NaN/inf — purely a smoke test, not a result.

**Gate G0:** all four bullets pass → unlock Phase 1.

### 10.2 Phase 1 — Singletons (≈ 15 GPU-hr)

Three runs versus B0, one axis at a time. 3 seeds each. `max_steps = 5000`.

| Row | Config stem | Hypothesis tested | Pass criterion |
|-----|-------------|-------------------|----------------|
| E   | `byte_e_only.yaml`   | H1 (char-level embed) | `val_bpb_E ≤ val_bpb_B0` at equal FLOPs (Pareto-tied or better, ≥ 1 seed-std) |
| C   | `byte_c_only.yaml`   | H2 (depth-wise compression) | same with at least 20% FLOP saving |
| F   | `byte_f_only.yaml`   | H3 (fractal cell) | same with at least 30% FLOP saving |

**Gate G1:** ≥ 1 row passes its criterion → unlock Phase 2 (with passing axis
plus B0 for matched-FLOP comparisons). Failing axes are deprecated; their
sub-sweeps are abandoned in v1.

> Why singleton gates have FLOPs requirements: an axis that ties B0 in
> bpb but doesn't reduce FLOPs is not interesting on its own; it would need
> to compose super-additively to be worth keeping. We give it a chance in
> Phase 2 only if its tied bpb is within 0.5 seed-std.

### 10.3 Phase 2 — Pairs (≈ 10 GPU-hr)

For each pair `XY` where both `X` and `Y` passed (or near-passed) in Phase 1:
run `byte_<xy>.yaml` × 3 seeds × 5000 steps.

**Pass criterion:** pair's val_bpb ≤ better-of-singletons - (-1)·seed-std,
i.e., **no catastrophic interaction**. Super-additivity is not required at
this gate (it's H4 territory, tested at Phase 3).

**Gate G2:** ≥ 1 pair passes → unlock Phase 3.

### 10.4 Phase 3 — Full Ingot + sweeps (≈ 20 GPU-hr)

- `byte_ingot_default.yaml` × **5 seeds** × 20000 steps. Equal-tokens vs B0.
- B0 extended at matched FLOPs (§9.2).
- Compressor sub-sweep on Ingot: `compress.kind ∈ {xattn, merge,
  pool_prefix}`, `target_ratio ∈ {0.5, 0.7}`. 6 cells × 3 seeds.
- Cell sub-sweep on Ingot: `cell_M ∈ {32, 64}`, `cell_stride ∈ {M/2, M}`,
  `d_cell_stack ∈ {1, 2}`. 8 cells × 3 seeds.
- `byte_ingot_plus.yaml` × 3 seeds × 20000 steps (`compress.n_aux = 128`).

**Gate G3:** Ingot wins B0 at parity by ≥ 3× seed-std on ≥ 1 of {equal-FLOPs,
Pareto, LLM-judge}. If failed, write up negative result.

### 10.5 Phase 4 — Scale & transfer (≈ 40 GPU-hr, gated on G3)

- enwik8 sanity at seq_len 2048 → 4096; equal-tokens vs B0; 3 seeds.
- CIFAR pixel Ingot (deferred design; not specified in v1.1).
- Larger `d_model` (256 → 384) on TinyStories headline; 3 seeds.

---

## 11. Test suite (pytest)

`pytest tests/` must pass at every commit. CI runs Phase-0 smoke training
(100 steps) on every PR.

| File | Tests | Phase |
|------|-------|-------|
| `tests/test_loss_mask.py` | C0: pad bytes never contribute | 0 |
| `tests/test_e_causality.py` | E1 per-byte and element_txf variants | 0 |
| `tests/test_compressor_mask.py` | C2 for {xattn, merge, pool_prefix} | 0 |
| `tests/test_upsampler_causality.py` | U1 for both modes | 0 |
| `tests/test_causality_e2e.py` | C1 over §5.2 matrix (parametrised) | 0 |
| `tests/test_flop_sanity.py` | C3: counter vs profiler ≤ 10% | 0 |
| `tests/test_overlap_residual.py` | F's overlap-aware residual averages correctly | 0 |
| `tests/test_param_count.py` | param_count ± 15% across rows where applicable | 0 |
| `tests/test_smoke_train.py` | each config trains 100 steps without NaN | 0 (CI) |
| `tests/test_resume.py` | trainer can resume from checkpoint, run_id stable | 0 |
| `tests/test_flop_parity.py` | §9.2 algorithm extends the cheaper side correctly | 1 |
| `tests/test_metrics_io.py` | metrics.jsonl readable, summary.json schema | 0 |
| `tests/test_seeding.py` | full reproducibility on fixed seed/config | 0 |

`tests/test_causality_e2e.py` is the **most important** test. It is
parametrised over the 9 rows of §5.2 and runs C1's permutation check
against random configs:

```python
@pytest.mark.parametrize("row", ["B0","E","C","F","EC","EF","CF","Ingot","Ingot+"])
def test_c1_e2e(row):
    cfg = load_config(f"configs/byte_{row.lower()}.yaml")
    cfg = scale_down_for_test(cfg)   # d=64, T_0=64, n_layers=2
    model = build_model(cfg).eval()
    assert_byte_causal(model, n_trials=8, atol=1e-5)
```

`scale_down_for_test` is in `tests/utils.py` and shrinks a config to
parameters that fit on CPU in <30s.

---

## 12. Repo layout

```
src/ingot/
  data/
    bytes/tinystories.py    — HF load, pack, cache, DataLoader
    bytes/enwik8.py         — Phase 4
  models/
    embedder.py             — ElementEmbedder (per_byte | element_txf)
    stage_op.py             — full_attn block + FractalCell
    fractal_cell.py         — FractalCell + windowed apply (overlap-aware)
    compress.py             — Compressor (xattn | merge | pool_prefix)
    upsampler.py            — Upsampler (broadcast_linear | mlp)
    backbone.py             — IngotBackbone (composes all of the above)
    head.py                 — PresentHead
    build.py                — build_model(cfg) → IngotBackbone
  training/
    trainer.py              — loop, eval, checkpoint, resume
    flop_counter.py         — closed-form FLOPs + profiler verification
    optim.py                — AdamW + cosine-with-warmup factory
  eval/
    bpb.py                  — val bpb computation
    coherence.py            — LLM-judge harness (lazy import)
    probes.py               — long-range fact-recall probe
    parity.py               — equal-FLOPs matching (§9.2)
  utils/
    config.py               — RunConfig (pydantic), YAML load/dump
    seed.py                 — seed_everything
    logging.py              — rich logger + JSONL writer
configs/                    — one YAML per row + sweep templates
  byte_b0.yaml
  byte_e.yaml
  byte_c.yaml
  byte_f.yaml
  byte_ec.yaml
  byte_ef.yaml
  byte_cf.yaml
  byte_ingot.yaml
  byte_ingot_plus.yaml
  sweeps/compress.yaml      — sweep config (referenced by sweep launcher)
  sweeps/cell.yaml
scripts/
  train.py                  — fire CLI
  eval.py                   — eval-only on a checkpoint
  sweep.py                  — sweep launcher (forge or local)
  forge_launch.py           — thin forge submit wrapper
tests/
  utils.py                  — scale_down_for_test, helpers
  test_*.py                 — see §11
experiments/
  data_cache/               — gitignored
  refs/                     — locked reference numbers (e.g. b0_tinystories.json)
  runs/                     — per-run artefacts (checkpoints gitignored)
```

`build_model(cfg)` is the **only** entry point that constructs a backbone.
Tests, train scripts, eval scripts all go through it. Modules never
import each other; they are composed in `backbone.py` exclusively.

---

## 13. YAML schema

Top-level YAML maps to `RunConfig` (pydantic).

```yaml
run_name: "byte_ingot"           # used in run_id; matches matrix row
seed: 42

data:
  name: "tinystories"             # tinystories | enwik8
  seq_len_bytes: 2048
  batch_size: 8
  num_workers: 2

embed:
  kind: "element_txf"            # per_byte | element_txf | element_txf_window
  window_size: 16                 # ignored if kind=per_byte (always 1)
  n_layers: 2                     # ignored if kind=per_byte
  d_embed: 192                    # ignored if kind=per_byte

backbone:
  d_model: 256
  n_heads: 4
  mlp_ratio: 4
  layer_op: "fractal_cell"       # full_attn | fractal_cell
  n_layers: 4                     # layers per stage
  dropout: 0.0
  pos_embed: "rope"

fractal:                          # ignored if layer_op=full_attn
  cell_M: 32
  cell_stride: 16
  d_cell_stack: 1
  depth_cond: true
  pad_last: true

compress:
  enabled: true
  kind: "xattn"                  # xattn | merge | pool_prefix
  target_ratio: 0.7               # per-stage ratio
  n_stages: 3                     # number of stages (so n_stages-1 compressors)
  n_aux: 0                        # 0 or 128 for Ingot+

upsample:
  mode: "broadcast_linear"       # broadcast_linear | mlp | broadcast_only
  mlp_hidden: 512                 # only if mode=mlp

head:
  tie_weights: false              # asserted compatible per §3.5

train:
  max_steps: 5000
  warmup_frac: 0.05
  lr: 3.0e-4
  weight_decay: 0.1
  beta1: 0.9
  beta2: 0.95
  grad_clip: 1.0
  accum_steps: 1
  precision: "auto"              # auto | bf16 | fp32

eval:
  every_steps: 500
  val_batches: 50
  generate_samples: true
  n_samples: 8
  llm_judge: false                # turned on at Phase 3

flop_parity:
  match_to_run: null              # path to peer metrics.jsonl
```

`RunConfig.validate()` runs structural checks at load time:
- if `embed.kind == per_byte`, `window_size = 1` and `n_layers = 0`
  (force-overridden, with a warning)
- if `compress.enabled = false`, `n_stages = 1` (force-overridden)
- if `head.tie_weights`, then `embed.kind = per_byte` and
  `upsample.mode = broadcast_linear`.

The trainer writes the **fully resolved** config (after validate) to
`config.yaml` in the run dir.

---

## 14. Compute budget by phase

| Phase | Runs | GPU-hr each | Subtotal |
|-------|------|-------------|----------|
| 0 (sanity) | 3 (B0) + 1 (Ingot smoke) + tests | ~2 | ~10 |
| 1 (singletons) | 3 rows × 3 seeds × 1 (each ~1.5h) | 1.5 | ~14 |
| 2 (pairs) | up to 3 rows × 3 seeds | 1.5 | ~14 (alloc 10) |
| 3 (Ingot + sweeps) | 5 + 18 + 24 = ~47 runs at 0.4h | 0.4 | ~20 |
| 4 (scale, gated) | enwik8 + scale + pixels | varies | ~40 |
| **Subtotal phases 0–3** | | | **~58 GPU-hr** |
| **Total if Phase 4 runs** | | | **~98 GPU-hr** |

Single A100-40GB via forge throughout.

---

## 15. Risks and mitigations

| Risk | Detection | Mitigation |
|------|-----------|------------|
| R1 — E underperforms BPE / per_byte | Phase 1 gate G1 | Sweep `W ∈ {8, 16, 32}`, `d_embed ∈ {128, 192, 256}` if near-pass |
| R2 — C over-pools, late layers starve | per-stage hidden-norm collapse `< 0.1·input_norm` for 1k steps → abort training | residual summary path; sweep `target_ratio` |
| R3 — F underfits | Phase-0 ingot smoke shows `train_loss` plateau or grad norm collapse on `Θ_cell` | enable `depth_cond`, bump `d_cell_stack` to 2 |
| R4 — Windowed F can't propagate global info | Long-range fact-recall probe collapse at `d ≥ 500` | overlap (S < M); ensure compressor is on (cross-window mixing via C) |
| R5 — Upsampler bottleneck | Ingot val_bpb diverges vs F at matched FLOPs | switch `upsample.mode` from broadcast_linear → mlp |
| R6 — Seed noise > 0.05 bpb | computed at Phase 0 | bump seeds 3 → 5 for any claim |
| R7 — FLOP counter mismatches reality | C3 test, periodic profiler check (one per phase) | fix counter formula; log wall-clock as second axis |
| R8 — Scope creep | review at every gate | Phase 4 strictly gated on G3 |
| R9 — Cell weight sharing causes optimisation pathology | grad-norm starvation on `Θ_cell` | `depth_cond` mitigates; LR warmup tuned per cell |
| R10 — Causality leaks despite tests | C1 fails on a sub-sweep config not in default test set | `test_causality_e2e.py` parametrised over the matrix (§11) |

---

## 16. Reproducibility

- `seed_everything(seed)` for `random`, `numpy`, `torch`, CUDA, MPS.
- `uv` + committed `uv.lock`.
- Dataset cache keyed by SHA256 of preprocessing config.
- `run_id` includes 6-char hash of the resolved config YAML.
- Forge launcher records repo SHA + command line into `summary.json`.
- `experiments/refs/b0_tinystories.json` locks the Phase-0 reference number
  once measured. Phase-0 reproduction is comparison against that file.

---

## 17. Differences from v1.0

For reviewers familiar with the prior draft:

- **Reframed around three independent axes** (`embed.kind`,
  `backbone.layer_op`, `compress.enabled`), each composable in any subset.
- **B0 becomes the `(per_byte, full_attn, off)` corner of the same backbone**;
  no separate `b0_baseline.py`.
- **`d_cell` symbol removed.** Cell width is fixed to `D`; cell depth is
  `d_cell_stack`.
- **Defaults changed** so F windowing is non-trivial: `seq_len 2048`,
  `cell_M 32`, `W 16`. (v1.0 defaults degenerated F to single-window.)
- **Overlap-aware residual** in F (count-normalised) replaces v1.0's
  unspecified accumulation.
- **Pre-norm fixed in writing** (residual *outside* the LN). The v1.0 spec
  was internally contradictory.
- **Upsampler causality (U1)** specified explicitly; default now reads
  strictly-prior coarse + fine residual, byte-causal by construction.
- **Equal-FLOPs protocol** is direction-agnostic (extends the cheaper run);
  v1.0 hard-coded "extend B0", which was backwards under H3.
- **C-only and F-only rows** are buildable from the matrix without
  contortion; v1.0 disallowed full-attn + compress.
- **Test suite codified** (§11) and required to pass before phase advance.
- **Phased gates G0–G3** replace v1.0's single success criterion.
- **Risks R1, R7 restored** from proposal (FLOP counter, scope creep, etc.).

---

## 18. Versioning

**v1.1** — implementation-ready, gate-driven, three independent axes.

Material changes (new dataset on the critical path, new objective, change to
the causality contract) bump the minor; default tweaks edit in place with a
short note in `git log`.

[proposal.md](proposal.md) holds the scientific motivation; this SPEC is the
build contract.
