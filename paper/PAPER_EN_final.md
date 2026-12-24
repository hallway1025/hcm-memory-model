# Hippocampal–Cortical Complementary Memory (HCM): An Executable Reference Implementation, Mechanism Ablations, and Failure Boundaries

**Abstract.** We present HCM (Hippocampal–Cortical Complementary Memory), a biologically inspired computational memory model accompanied by a seed-reproducible, NumPy-only reference implementation and a systematic benchmark suite. HCM factorises memory into nine computable operators: input/context space, encoder, episodic fast store, semantic slow store, working memory, consolidation, retrieval control, forgetting, and neuromodulatory gating. Rather than claiming a novel learning rule or universal retrieval superiority, we evaluate which mechanisms are genuinely load-bearing, redundant, or inert across five synthetic generator families and two real dialogue corpora (154,104 private Chinese messages and 87,170 public English DailyDialog utterances). Four findings summarise the empirical boundaries. (1) **Gain sensitivity and instrument attribution.** Low retrieval inverse temperature (β = 20) triggers contrast collapse as library size and candidate overlap grow; two earlier negative results (residual harm with scale and L1 denoising failure) were mis-set β artifacts that vanish at β = 100 (dose–response and an external clustered soft-retrieval replication, Sec. 4.12, Appendix F), and a fixed β = 100 single-seed 10⁶-item operating point reaches 60/60 at 0% and 25% dropout under sampled write auditing (Sec. 7). At the same time, a dense sweep on structured synthetic corpora places the empirical knee well below the worst-case analytic lower bound (knee·gap = 1.0–1.41 < ln N = 7.60, Sec. 4.21, Appendix G), and a fixed large β = 2500 matches grid-optimal performance in same-corpus cross-encoder transfer (transfer ratio 0.9964, Sec. 4.22); we therefore bound this phenomenon as a gain-calibration regime rather than a universal log-N law. (2) **Dual readout and narrow-band pattern separation.** In high-overlap synthetic streams (mixing weight share 0.85–0.92, input cosine 0.965–0.991), expansion plus k-WTA sparsification fails to separate items (code cosine 0.872, recall 1/30), whereas subtracting an expectation-bank residual lowers code cosine to 0.308 and lifts exact recall to 25/30; on real dialogue corpora, this residual gain does not transfer (12/12 cells off ≥ on, Sec. 4.21). Reading out the same projection as a k-sparse code for writing and dense evidence for retrieval extends reliable dropout tolerance from ~45% to 60% (50/50 vs 39/50, Sec. 4.10), whereas multi-step Hopfield iteration (L = 3) yields no reliable net gain over single-step dense retrieval. (3) **Consolidation, temporal chaining, and forgetting boundaries.** Under shared coordinates and capacity pressure, omitting replay drops old-task recall to 0.00 ± 0.00/24 (20 seeds), uniform interleaved replay retains 13.85 ± 2.66/24, and fixed-tag prioritised replay (14.80 ± 3.96/24) does not differ detectably from uniform replay (paired permutation p = 0.32, Sec. 4.4). Pure content matching shows negligible forward temporal recall (next@5 ≤ 1%), whereas one-shot replay links paired with dual readout lift next@5 to 200/200 (Chinese) and 141/200 (DailyDialog) (Secs. 4.14, 4.20). Retrieval-induced suppression yields no below-baseline forgetting as a readout multiplier (Δ = −0.007) and couples below-baseline loss (0.158) to monotonic collapse of practised winners when moved to storage amplitudes (Secs. 4.16–4.17). (4) **External baselines and subsystem audit.** Systematic ablation classifies the nine operators as 6 load-bearing, 2 redundant (explicit context bias; neuromodulatory gating redundant with write deduplication), and 1 inert (forgetting/pruning, Sec. 4.8). On 9,033 real Chinese utterances, classical dense Hebbian Hopfield (2/200) and Kanerva SDM (0/200, including after correcting an overly wide initial activation radius) collapse, whereas HCM (48/200) matches inexpensive lexical and nearest-neighbour baselines (character BM25 50/200, TF-IDF kNN 49/200, S256 kNN 48/200, Sec. 4.19); at 92,760 stored items HCM recalls 129/200 at 30% dropout (200/200 at 2,000 items after correcting evaluation indexing artifacts, Sec. 4.13). The abstention gate separates heterogeneous probes well (d′ = 7.12; real-corpus calibrated AUC = 0.914) but inverts on homogeneous DailyDialog splits, showing that it acts as a distribution-shift detector rather than an in-store membership test (Secs. 4.15, 4.20). All experiments run on a NumPy-only reference implementation with automated verification scripts for numbers and citations.

**Keywords.** complementary learning systems; pattern separation; modern Hopfield networks; systems consolidation; sharp-wave ripples; continual learning; working memory; metacognition; reproducible benchmarking

---

## 1 Introduction

Memory research has long confronted a structural tension: **how can a single computational system rapidly memorise a one-shot experience while slowly extracting statistical regularities across experiences?** Complementary learning systems (CLS) theory answers with functional specialisation: the hippocampus encodes sparse, low-overlap episodic representations rapidly, the neocortex slowly extracts shared structure in overlapping distributed representations, and the two coordinate via offline replay [1] [2] [3]. While CLS has been remarkably productive in explaining amnesia, sleep-dependent consolidation, and semanticisation, engineering-executable models still face three recurring gaps: (1) subsystems often remain box-and-arrow diagrams or isolated toy demonstrations without unified operator definitions and parameter rationales; (2) mechanistic claims are rarely paired with falsifiable quantitative criteria and negative controls; and (3) failure boundaries on real text corpora and against inexpensive baselines are seldom reported in full.

This paper introduces HCM (Hippocampal–Cortical Complementary Memory), an executable nine-operator reference implementation spanning 12 NumPy-only modules, and systematically tests which CLS mechanisms are load-bearing, compensated by other components, or ineffective across five synthetic generator families and two real dialogue corpora. Rather than proposing a new learning rule, our contribution lies in **assembling literature-derived mechanisms into one closed loop and delimiting each mechanism's empirical domain and failure boundary through minimal decisive controls and external baselines**.

Four main findings organise the paper:

1. **Relocating pattern separation and dual readout.** On high-overlap synthetic streams (mixing weight share = 0.90), expansion plus k-WTA sparsification does not improve separability on its own (code cosine 0.872, recall 1/30). Subtracting an expectation-bank residual drives separation (code cosine 0.308, exact recall 25/30), yet this gain is confined to a narrow synthetic band and does not transfer to real dialogue corpora (Secs. 4.2, 4.11, 4.21). Using the same linear projection as a k-sparse code for writing and un-thresholded dense evidence for retrieval extends reliable dropout tolerance from ~45% to 60% (Sec. 4.10), whereas multi-step Hopfield iteration (L = 3) offers no reliable net benefit on single-step content lookup.
2. **Conditional boundaries for consolidation, temporal chaining, and forgetting.** Under shared output coordinates and capacity pressure, uniform interleaved replay lifts old-task retention from 0.00/24 to 13.85/24, while fixed-tag prioritised replay (14.80/24) shows no detectable advantage (20-seed paired p = 0.32, Sec. 4.4); when capacity is ample or target codes are nearly orthogonal, sequential training does not automatically cause catastrophic forgetting. Forward temporal association does not emerge from content similarity alone and requires explicit one-shot replay links with dual readout (Secs. 4.14, 4.20). Retrieval-induced suppression is inert at the readout level and triggers global winner collapse when moved into storage amplitudes (Secs. 4.16–4.17).
3. **Gain sensitivity and instrument-first evaluation forensics.** We show that a fixed low inverse temperature (β = 20) manufactures apparent negative results ("residual harm with scale" and L1 denoising failure) that disappear at β = 100 (Sec. 4.12), and we document four evaluation-script artifacts on real Chinese dialogue that turned ceiling-level retrieval (200/200) into apparent 0/200 collapse (Sec. 4.13.2). Dense sweeps and cross-encoder controls further bound β calibration as an empirical operating regime rather than a universal log-N law (Secs. 4.21–4.22, Appendix G).
4. **End-to-end reproducibility, external baselines, and honest auditing.** We release a pure-NumPy implementation, fixed-seed benchmark scripts, and four automated verification guards (claim traceability, citation verification, citation closure, and SHA-256 manifest), report measured complexity transparently (O(N²) default writes due to deduplication scans, with an opt-in sparse inverted-index fastpath in Appendix D), document a 10⁶-item single-operating-point test (Sec. 7), and benchmark directly against both classical associative memories and inexpensive lexical/vector baselines (Sec. 4.19).

---

## 2 Related Work

**Complementary learning systems.** McClelland, McNaughton, and O'Reilly formalised the principle that fast learning requires sparse, low-overlap codes to avoid interference while slow learning requires overlapping distributed representations to extract statistical structure [1]. Kumaran et al. highlight replay and generative modelling as complementary capacities [3]; Squire and Zola dissociated episodic and semantic substrates via amnesic studies [4]. HCM retains this fast–slow division, implementing the fast store as a column-stored modern Hopfield network and the slow store as a low-rank feedforward net with a scalar cascade-plasticity proxy [5] [6].

**Pattern separation.** The dentate gyrus (DG) is widely viewed as the anatomical locus of pattern separation: Leutgeb et al. showed in vivo that DG decorrelates similar inputs relative to CA3 [7], Neunuebel and Knierim demonstrated CA3 pattern completion from degraded cues [8], Yassa and Stark reviewed human fMRI and behavioural evidence [9], and Rolls surveyed computational mechanisms [10]. Our controlled sweeps refine this picture: when inputs share a strong slow component, expansion and sparsification supply short supports but do not reduce code cosine without prior residual subtraction.

**Attractors and sparse codes.** Classical Hopfield capacity scales as ~0.138N [11], whereas modern Hopfield networks use softmax updates with exponential capacity [12]. Ramsauer et al. unified continuous modern Hopfield dynamics with Transformer attention and classified fixed points into global averages, metastable sets, and single patterns [13]; Bricken and Pehlevan connected attention to Kanerva's Sparse Distributed Memory (SDM) [14]. Low-β contrast collapse in our episodic store corresponds to the regime where updates collapse toward a global-average fixed point.

**Softmax sharpness and extreme-value interference.** Veličković et al. showed theoretically that fixed-temperature softmax cannot robustly approximate sharp retrieval functions as test-time item counts grow [15]. Ghaffari et al. formalised distractor-induced degradation as extreme-value interference in attention, proving that maintaining a fixed accuracy target under a softmax retrieval abstraction requires an evidence margin scaling as $\Omega(\sqrt{\log N})$ [16]. That work (public 2026-08-12, predating our scale measurements) shares the same phenomenon domain and extreme-value statistical framework as Sec. 4.12 and Appendices E–G: Ghaffari et al. bound worst-case degradation, whereas we report structured-corpus gain dose–response curves, an external clustered replication, and empirical evidence that the worst-case bound substantially overshoots observed knees. Because our experiments postdate that release, we state this priority explicitly.

**Systems consolidation and replay.** Reactivation within hippocampal sharp-wave ripples (SWRs) during sleep underpins systems consolidation [17] [18], occurring in both forward and reverse directions [19] [20]; disrupting ripples impairs spatial memory [21]. Macroscopic time courses and transformation views are reviewed in [22] [23] [24] [25]. We dissect interleaving versus prioritisation computationally and position our negative result on static-tag prioritisation relative to recent work on adaptive compression, uniform scheduling, and reinforcement-learning metacontrol [26] [27] [28] [29] [30].

**Timing decisions for writing and retrieval.** Treating encoding and retrieval timing as controlled decisions has direct precedents: Lu, Hasson, and Norman trained recurrent agents to decide when to encode and when to retrieve episodic memories [31], and Spens and Burgess used error-gated storage in a generative memory model while noting the trade-off between write flexibility and capacity [32]. Rather than claiming novelty for write gating, we subject a four-channel neuromodulatory gate to controlled ablation and report its functional redundancy with content deduplication (Sec. 4.8).

**Continual learning.** Catastrophic forgetting is reviewed in [33], with major mitigations including weight regularisation (EWC [34]), replay, and architectural isolation. Saxena et al. examined similarity-weighted interleaved learning in coupled architectures [35]. Our controls emphasise that catastrophic forgetting in this model is conditional on shared representation coordinates combined with capacity pressure rather than an automatic consequence of sequential learning.

**Working memory and metacognition.** Classic 7±2 [36] and 4±1 [37] capacity accounts are bridged by theta–gamma nested oscillation models [38]. Expected-value-of-control theory frames cognitive control allocation as cost minimisation [39], with neural foundations of metacognition reviewed in [40]. HCM adopts cost-sensitive three-way retrieval control and audits the actual discriminability and distribution-shift limits of its confidence signals.

**LLM agent memory systems (system identification).** Since 2023, several engineering systems have packaged external storage as "memory" for LLM agents (noted here for scope positioning rather than as biological evidence): virtual-context paging in MemGPT [41], experience streams with periodic reflection in Generative Agents [42], fact extraction and CRUD maintenance in Mem0 [43], bi-temporal knowledge graphs in Zep [44], hippocampal-indexing-inspired retrieval in HippoRAG and its continual-learning extension [45] [46], and Zettelkasten note evolution in A-MEM [47], surveyed in [48]. These systems rely on frozen pretrained embeddings and optimise product latency and QA benchmarks, leaving dynamical questions—write-gate redundancy, interleaved consolidation, retrieval-induced suppression trade-offs, and calibrated abstention—largely unablated. The two lines operate at different layers and are complementary.

---

## 3 The Model: HCM

![Figure 1: The nine operators of HCM and their data flow](figures/fig1_architecture.png)

*Figure 1. The nine operators of HCM and their data flow.*

### 3.1 Formal definition

HCM is defined as a nine-tuple:

    M = <X, Φ, E, S, W, Ψ, Π, Γ, G>

where X is the input/context space, Φ the encoder, E the episodic fast store, S the semantic slow store, W the working-memory buffer, Ψ the consolidation operator, Π the retrieval-control policy, Γ the forgetting operator, and G the neuromodulatory gate. Table 1 summarises each operator and its biological correspondence (see Appendix A for explicit alignments and departures).

**Table 1.** The nine operators of HCM and their computational and biological counterparts.

| Operator | Computational entity | Biological counterpart | Key references |
|---|---|---|---|
| X | content vector + context vector c + time index τ | entorhinal grid/border and temporal inputs | [49] [50] |
| Φ | expectation-bank residual + expansion + k-WTA | entorhinal cortex II/III → dentate granule cells | [7] [9] |
| E | sparse column store + modern Hopfield iteration | CA3 recurrent collaterals | [11] [12] |
| S | low-rank feedforward + cascade-plasticity proxy | neocortical pyramidal cells and semantic hubs | [1] [5] |
| W | C slots, k-WTA competition | prefrontal theta–gamma nesting | [38] [36] |
| Ψ | interleaved replay + weighted relearning | hippocampal SWR and cortical slow waves | [17] [18] |
| Π | three-way cost-sensitive decision | prefrontal–hippocampal retrieval control | [39] [40] |
| Γ | importance pruning + retrieval-induced suppression | prefrontal active suppression and decay | [51] |
| G | novelty/reward/salience/activation gating | VTA, amygdala, locus coeruleus | [38] [52] |

### 3.2 Encoder Φ: expectation-bank residual, expansion, and dual readout

The encoder comprises three stages.

**Stage 1: expectation-bank residual.** Given input stream x_t, the system maintains a compact bank MU = {μ_1, …, μ_B} (B ≤ 8; typically 2–3 templates active), where each template tracks a stationary segment via an exponential moving average:

    u_t = unit(x_t − μ_j),   μ_j ← γ μ_j + (1 − γ) x_t   (γ = 0.9; selected template only)

Here γ = 0.9 yields a time constant τ = 1/(1 − γ) = 10 samples (~29 samples for 95% admixture); "slowly varying" is relative to one-shot episodic writing rather than biological seconds-to-minutes timescales. A new template is allocated when distance jumps d_t = ||x_t − μ_j|| > 1.5·ν̄ (where ν̄ is the template's error EMA) or direction reverses cos(x_t, μ_j) < 0.3 with ||μ_j|| > 0.3. Using a template bank instead of a single mean avoids cross-task drift: on a two-task stream (20 items each, means separated by 94°), a single mean drifts toward task B and lowers task A write–query cosine from 1.000 to 0.290 (recall 13/20), whereas the bank maintains 20/20 on both tasks at 25% feature dropout.

**Stage 2: expansion projection and k-WTA.** The residual is expanded ρ-fold by a fixed random orthogonal projection (d_h = ρ·d_x, default ρ = 8), shifted by a frozen homeostatic threshold θ, and truncated to top-k:

    s_t = W_e u_t + b_e
    h_t = unit(relu_kwta(s_t − θ, k)),   k = ⌈α d_h⌉, α = 0.02 (L0: k = 20)

Updating θ online breaks compatibility with previously written codes, so θ is fitted once during a development phase and then frozen (or set to θ ≡ 0 when developmental homeostasis is omitted; see `docs/MODEL.md`).

**Stage 3: dual readout from a single projection.** Writing stores the k-sparse code h_t (controlling write support and interference), while retrieval reads the un-thresholded dense evidence s_t (preserving sub-threshold coordinates under dropout). As Sec. 4.10 shows, dense readout extends reliable dropout tolerance from ~45% to 60%. Crucially, expansion plus sparsification alone does not reduce code cosine under high overlap; separation is driven by the expectation residual (Secs. 4.2, 4.11).

### 3.3 Episodic store E: one-shot writing and modern Hopfield retrieval

Each admitted item is appended as a column record:

    E ← E ∪ {(h_t, t, g_t, r_t, s_t, c_t, τ_t)}

storing the normalised sparse code h_t, timestamp t, gate value g_t, reward r_t, dense evidence s_t, context c_t, and time-cell code τ_t (context bias off by default). Retrieval iterates continuous softmax updates:

    z_0 = unit(relu(s_q))
    a^(0) = softmax_β(M^T z_0)
    z^(l+1) = unit(M a^(l))
    a^(l+1) = softmax_β(M^T z^(l+1) + ebias),   l = 0, …, L − 1
    output a = a^(L) / Σ a^(L)

where columns of M are normalised item codes and ebias = 0 by default (when enabled, ebias = κ·z(b_ctx); Sec. 4.18). Default L0 parameters are β = 20, L = 3; for N ≥ 4,000, β must be raised to ≥ 100 to prevent contrast collapse (Sec. 4.12). Three implementation constraints matter: (1) initialising from dense evidence rather than sparse codes lifts recall at overlap 0.75 / 20% dropout from 17/30 to 27/30; (2) re-applying top-k truncation inside the loop causes metastable drift; and (3) annealing upward from low β degrades single-item convergence. At the same time, our benchmarks show that L = 3 iteration yields no reliable net improvement over single-step L = 0 dense matching and can slightly hurt high-overlap recall (Secs. 4.2, 4.9, 4.10).

### 3.4 Semantic store S: low-rank feedforward net with cascade plasticity

The semantic slow store is a two-layer low-rank network:

    f(x) = B tanh(A x),   A ∈ R^(d_z × d_x), B ∈ R^(d_h × d_z), d_z ≪ d_h

trained with per-sample manual backpropagation modulated by a scalar proxy ω for Benna–Fusi cascade plasticity:

    diff = f(x) − h_target
    dB = 2 · diff ⊗ tanh(A x),   dz = (B^T · 2 diff) ⊙ (1 − tanh^2(A x)),   dA = dz ⊗ x
    η_ij = η / (1 + κ ω_ij),     ω_ij ← ω_ij + u_meta · 1[|dA_ij| > 0] · (1 − ω_ij)

Stability guards include gradient clipping (diff clipped to ±3, dA/dB to ±1) and synaptic turnover (resetting ω to 0 if ω > 0.9 under sustained drive).

### 3.5 Working memory W

Working memory maintains C slots (default C = 4, following Cowan [37]). Incoming codes update the closest slot with rate η_w = 0.35 when cosine exceeds θ_same = 0.90, or otherwise compete against the weakest slot. C is an explicit capacity parameter rather than an emergent limit (Sec. 4.5).

### 3.6 Neuromodulatory gate G

Write admission combines four channels:

    g_t = σ(w · [ν_t, r_t, ε_t, a_t] + b),   w = (2.2, 1.4, 0.6, 0.8), b = −1.2

where ν_t = clip[(1 − cos(x_t, μ)) / EMA(1 − cos(x_t, μ)), 0, 2] is normalised novelty mismatch, r_t is a reward-prediction-error proxy, ε_t is salience, and a_t = ||h||_1 / √k is overall activation. Under default weights the gate stays open for novel streams (L0 smoke mean 0.947) and closes on repeats; Sec. 4.8 audits its redundancy with deduplication threshold θ_dup.

### 3.7 Consolidation Ψ

Offline consolidation samples n_r = 32 episodic items with probability p_i ∝ recency_i · surprise_i · reward_i (or uniformly in the uniform control), interleaves them at ratio interleave = 0.5 with a recent rehearsal buffer, and updates S for epochs = 3 mini-epochs. Interleaving co-trains old and new tasks on shared hidden coordinates (Sec. 4.4).

### 3.8 Retrieval control Π

Retrieval control maps confidence and margin to three outputs:

    RECALL    if  m_1 ≥ θ_rec  and  margin ≥ δ
    SEPARATE  if  m_1 ≥ θ_rec  and  margin <  δ
    ABSTAIN   otherwise

with defaults θ_rec = 0.25 and δ = 0.06. As Sec. 4.6 shows, the blended score m_1 does not predict correctness (AUC = 0.458); the informative signal is attractor-reconstruction match `raw_evidence` and its calibrated variants (Secs. 4.6, 4.15).

### 3.9 Forgetting Γ

Four mechanisms are implemented: (a) importance pruning ordered by g·exp(−Δt/τ_f)·(1 + use); (b) retrieval-induced suppression discounting top-k competitors via a readout multiplier sup ← (1 − ρ_rif)·sup (ρ_rif ∈ [0.05, 0.3], inspired by prefrontal active suppression [51]); (c) plasticity restoration on unused semantic coordinates; and (d) disinhibition resetting sup to 1. Causal controls show that readout-level suppression produces no below-baseline forgetting, whereas moving suppression to storage amplitudes induces global winner collapse (Secs. 4.16–4.17).

### 3.10 Full execution loop

~~~text
Init: orthogonal random W_e; fit and freeze θ (or set θ = 0); MU = ∅, E = ∅, random S
for each step t:
    x_t, c_t, r_t ← input
    (j, u_t) ← expectation bank: select μ_j, update μ_j, compute residual u_t
    s_t ← W_e u_t + b_e
    h_t ← unit(relu_kwta(s_t − θ, k))
    ν_t ← clip[(1 − cos(x_t, μ)) / EMA(1 − cos(x_t, μ)), 0, 2]
    g_t ← σ(w · [ν_t, r_t, ε_t, a_t] + b)
    if g_t > 0.5 and not duplicate:  E ← E ∪ {(h_t, t, g_t, r_t, s_t, c_t, τ_t)}
    update W with h_t
    if querying:
        q ← cue → expectation bank (read-only) → s_q
        (a, z, ev) ← Hopfield(M, s_q, β, L)
        branch ← Π(raw_evidence, margin)
        if RECALL: return argmax a; if ABSTAIN: abstain; if SEPARATE: encode new trace
if offline consolidation phase:
    for cycle in 1..CYC:
        sample n_r episodes → interleave with rehearsal buffer → update S for epochs steps
        importance prune E; decay semantic usage; disinhibit competitors
~~~

---

## 4 Experiments

### 4.1 Setup, generators, and evaluation discipline

**Implementation.** All benchmarks run on a pure-NumPy reference codebase (`src/hcm/`, 12 modules) with fixed seeds and no deep-learning framework. At L0 (d_x = 128, d_h = 1,024, k = 20), core synthetic suites finish in minutes on single-threaded CPU; the full 24-step script `bench/reproduce_all.py` takes ~30–40 minutes (dominated by fine-grid κ calibration).

**Data scope.** Evaluation spans two layers: (1) five synthetic generator families (`src/hcm/data.py`: random patterns, controlled overlap pairs, overlap sets, sequences, and two-task clusters) to isolate single mechanisms; and (2) two real dialogue corpora—six author-exported Chinese WeChat conversations (154,104 messages, Secs. 4.13–4.19, 4.21–4.22) and the public English multi-turn corpus DailyDialog (87,170 utterances, Sec. 4.20)—to test real-text transfer and failure boundaries.

**Exact definition of the synthetic overlap generator.** All overlap experiments construct inputs via mixing weight `share`:

~~~text
shared ~ N(0, I_d)
x_i = unit(share * shared + (1 - share) * priv_i),   priv_i ~ N(0, I_d)
~~~

Critically, the `overlap` parameter is the mixing weight `share`, not pairwise input cosine. At `share = 0.90`, realised pairwise input cosine is **0.986 ± 0.004** (range 0.981–0.990). Reconstructing inputs with literal input cosine 0.90 lands in a much easier regime (~share 0.80) where baselines without residuals behave differently (Sec. 4.11).

**Metrics and discipline.** Retrieval suites report top-1 hits under exact and degraded cues alongside pairwise code cosine and support usage. Code cosine alone does not guarantee retrievability, and near-zero scores are always audited first via exact-cue and slot-alignment self-checks before making mechanistic claims (Sec. 4.13.2).

### 4.2 Locating pattern separation (RQ1)

Fixing d_x = 128, d_h = 1,024, k = 20 (α ≈ 0.0195), and 30 stored items, we sweep mixing weight share ∈ {0, 0.50, 0.75, 0.90} across 0% / 20% / 35% feature dropout, comparing no-residual (L = 0), residual without iteration (L = 0), and residual with 3-step Hopfield iteration (L = 3) (Table 2, Figure 2).

![Figure 2: Overlap, residual subtraction, and recall](figures/fig2_separation.png)

*Figure 2. Joint effect of input overlap, expectation residual, and cue degradation on recall.*

**Table 2.** Top-1 recall out of 30 across overlap and dropout (triplets = 0% / 20% / 35% dropout; `results/exp1_separation.json`).

| Mixing weight `share` | Code cosine (off → on) | Residual off, L = 0 | Residual on, L = 0 | Residual on, L = 3 |
|---|---|---|---|---|
| 0.00 | 0.020 → 0.016 | 30 / 30 / 30 | 30 / 30 / 30 | 30 / 30 / 30 |
| 0.50 | 0.131 → 0.027 | 29 / 28 / 27 | 30 / 30 / 30 | 30 / 30 / 30 |
| 0.75 | 0.581 → 0.084 | 3 / 3 / 2 | 30 / 17 / 6 | 30 / 17 / 4 |
| 0.90 | 0.872 → 0.308 | 1 / 0 / 1 | 25 / 0 / 0 | 20 / 0 / 0 |

Four observations follow: (1) for share ≤ 0.50, both arms sit near ceiling; (2) share = 0.75 marks the transition where the no-residual arm collapses to 3/3/2 (code cosine 0.581) while residual subtraction lowers cosine to 0.084 and restores 30/30 exact and 17/30 at 20% dropout (6/30 at 35%); (3) at share = 0.90, residual lifts exact recall from 1/30 to 25/30, but both arms hit 0/30 at ≥ 20% dropout; and (4) 3-step Hopfield iteration (L = 3) never improves over L = 0 and slightly lowers recall at share = 0.75 (35% dropout 6 → 4) and share = 0.90 (exact 25 → 20).

### 4.3 Capacity edge, denoising collapse, and the role of β (RQ2)

Scanning library size N from 30 to 16,000 at d_h = 1,024, k = 20, θ ≡ 0, and initial default β = 20 yields Table 3 and Figure 3 (20 exact and 20 degraded 25% cues per cell).

![Figure 3: Capacity sweep under β = 20](figures/fig3_capacity.png)

*Figure 3. Exact and degraded recall across library sizes under baseline β = 20.*

**Table 3.** Episodic capacity sweep (d_h = 1,024, k = 20, β = 20; `results/exp2c_capacity_edge.json`).

| N (stored items) | Load N·k/d_h | Exact top-1 (off / on) | 25% dropout top-1 (off / on) |
|---|---|---|---|
| 30 – 1,600 | 0.6 – 31 | 30/30 vs 30/30 | 30/30 vs 30/30 |
| 2,000 | 39 | 20/20 vs 20/20 | 20/20 vs 20/20 |
| 4,000 | 78 | 20/20 vs 20/20 | 19/20 vs 19/20 |
| 8,000 | 156 | 20/20 vs 20/20 | 19/20 vs 15/20 |
| 16,000 | 312 | 20/20 vs 20/20 | 8/20 vs 3/20 |

An 8-seed sweep on unstructured random inputs (`bench/exp14_resid_harmful.py`, still at β = 20) amplified the split: at 25% dropout, N = 4,000 scored 0.997 ± 0.006 (off) vs 0.975 ± 0.021 (on); N = 8,000 fell to 0.938 ± 0.024 vs 0.822 ± 0.038; and N = 16,000 dropped to 0.569 ± 0.066 vs 0.291 ± 0.040 (exact with residual also dipped to 0.972 ± 0.011).

**Gain re-audit (`bench/exp20b_resid_beta_l0.py`).** This apparent "residual harm with scale" turned out to be purely a mis-set β = 20 artifact. Re-running the identical 8-seed protocol with **β = 100** restored both arms to **1.000 ± 0.000** on both exact and 25% dropout queries at N ∈ {4,000, 8,000, 16,000}, while the script's β = 20 anchor reproduced the original drop (N = 8,000: 0.900 off / 0.775 on; N = 16,000: 0.575 off / 0.275 on). Even at load 312, exact matching remains intact; the bottleneck was retrieval contrast under low β, which hit the slightly noisier residual arm first (Sec. 4.12).

### 4.4 Interleaved replay and conditions for catastrophic forgetting (RQ3)

![Figure 4: Interleaved replay and continual learning](figures/fig4_replay.png)

*Figure 4. Old- and new-task retention across continual-learning strategies.*

We train S (d_z = 64) sequentially on tasks A and B (4 classes × 12 noisy samples per task, noise 0.35, 8 random 128-d prototypes) for 12 cycles, strictly equalising total updates per cycle to 48 across all three arms and evaluating on 24 held-out items per task (Table 4).

**Table 4.** Continual-learning 20-seed statistics (mean ± SD out of 24; 48 updates/cycle in every arm; `results/exp15_priority_power.json`).

| Training strategy | Task A (old, /24) | Task B (new, /24) |
|---|---|---|
| blocked (train B only, resampled to 48) | **0.00 ± 0.00** | 21.90 ± 1.02 |
| uniform (B + uniform interleaved replay of A) | **13.85 ± 2.66** | 19.40 ± 1.82 |
| priority (B + recency × surprise weighted replay) | **14.80 ± 3.96** | 18.75 ± 2.69 |

Two conclusions stand out: (1) **interleaving is essential**—omitting replay drops old-task accuracy to 0.00 ± 0.00/24 across all 20 seeds (higher B accuracy in `blocked` reflects spending all 48 updates on B), while uniform interleaving retains 13.85 ± 2.66/24; (2) **fixed-tag prioritised replay provides no detectable gain**—the paired difference uniform − priority is −0.95 ± 3.98 (200,000 sign-flip permutations, p = 0.32, Cohen d_z = −0.24; achieving 80% power for an effect of this size would require ~140 seeds). (Note: an early 3-seed draft accidentally ran identical code in uniform and priority arms with unequal update counts; Table 4 corrects weighted sampling, equalises budgets, and expands to 20 seeds.) Under tight replay buffers (Table 5, 4 old + 4 new per cycle), priority slightly trails uniform at small buffers.

**Table 5.** Constrained replay buffer comparison (Task A / Task B; `results/exp6b_buffer.json`).

| Buffer size | uniform (A / B) | priority (A / B) |
|---|---|---|
| 6 | 6 / 19 | 3 / 11 |
| 12 | 5 / 20 | 3 / 11 |
| 24 | 6 / 14 | 8 / 12 |

**Table 6.** Three designs with ample capacity or near-orthogonal targets showing no catastrophic collapse (`results/exp4c_capacity_pressure.json`, `exp5_paired.json`).

| Design | Old task (after) | New task |
|---|---|---|
| 200 random orthogonal items/task (d_z = 64), blocked | 56 → 43 (/200) | 84 (/200) |
| Same, priority replay | 56 → 36 (/200) | 82 (/200) |
| Same cue → two near-orthogonal target codes (d_z = 256), blocked | 20 → 20 (/20) | 20/20 |

Table 6 confirms that when capacity is sufficient and target codes are near-orthogonal (cross-cosine 0.02–0.07), even mapping identical cues to two different targets causes zero collapse. In this architecture, catastrophic forgetting requires **shared target coordinates combined with capacity pressure**.

### 4.5 Working-memory slot capacity (RQ4)

![Figure 5: Working-memory capacity and risk-coverage curve](figures/fig5_wm_confidence.png)

*Figure 5. Left: working-memory retention vs slot parameter C. Right: synthetic risk–coverage curve.*

Feeding L = 8 sequential items into W with C ∈ {1, 2, 3, 4, 5, 6, 8} yields mean retained counts of 1.00, 2.00, 2.67, 3.67, 4.83, 5.17, and 7.33 (Figure 5 left; `results/exp7_wm.json`), tracking min(C, L). Standalone operator checks (`results/exp58_wm_capacity.json`, C ∈ {2, 4, 8, 16}, 3 seeds) confirm retention of the most recent C items. **This elbow is directly set by the structural parameter C; it is not an emergent capacity and does not independently test biological limits.**

### 4.6 Confidence signals and risk–coverage (RQ5)

Sweeping the abstention threshold on a synthetic benchmark (60 in-store + 60 novel cues, 35% dropout; Figure 5 right, `results/exp8_meta.json`) reduces error monotonically from 0.500 at coverage 1.000 to 0.000 at coverage 0.500 (intermediate points: risk 0.322 at coverage 0.738, 0.024 at 0.512). Signal decomposition (`results/exp13_confidence.json`) isolates the active cue:

| Signal | Correlation with correctness | AUC |
|---|---|---|
| Blended score m_1 | −0.0697 | 0.458 |
| **raw_evidence (attractor match)** | **0.9745** | **1.000** |

While m_1 is near chance, `raw_evidence` separates in-store (mean 0.809) from novel cues (0.412) with d′ = 7.12. However, Secs. 4.15 and 4.20 show that synthetic AUC = 1.000 reflects an unrealistically wide distribution gap and does not survive homogeneous real-text splits.

### 4.7 Summary of confirmed negative results

We record ten negative findings alongside positive results:

1. **Expansion plus k-WTA alone does not separate high-overlap inputs** (share = 0.90 code cosine 0.872 without residual).
2. **Reconstruction-trained sparse autoencoders worsen separation** (pushing code cosine from 0.883 to 1.000 by preserving shared components).
3. **Whitening is ineffective** (covariance eigenvalues at high overlap sit near 1e-3, reducing whitening to near-identity).
4. **Competitive learning / online k-means collapses** (all items collapse onto one 8-unit subset at k = 8, cosine 1.000).
5. **Online homeostatic thresholds produce a short-code illusion** (cosine falls to 0.226 at k = 8 while using only 49/1,024 units).
6. **Fixed-tag prioritised replay does not beat uniform replay** (20-seed p = 0.32; trails at small buffers, Sec. 4.4).
7. **Extreme overlap (share ≥ 0.90) is unusable at ≥ 20% dropout** (Secs. 4.2, 4.11).
8. **Expectation residuals do not transfer to real dialogue corpora** (12/12 cells off ≥ on, Sec. 4.21; meanwhile, earlier synthetic "residual harm with scale" proved to be a β = 20 gain artifact vanishing at β = 100, Sec. 4.12).
9. **Readout-level retrieval-induced suppression yields no below-baseline forgetting** (paired causal Δ = −0.007, 95% CI [−0.050, +0.037], Sec. 4.16).
10. **Storage-amplitude suppression cannot achieve selective forgetting without global collateral damage** (0.158 below-baseline loss coupled to monotonic practised-winner collapse 0.080 → 0.430, Sec. 4.17).

### 4.8 Nine-subsystem ablation ledger

Disabling each operator one by one across four shared metrics (separation, denoising, continual learning, working memory) and dedicated subsystem readouts yields **6 LOAD-BEARING, 2 REDUNDANT, and 1 INERT** (Table 7; `results/g4_ledger.json`, `exp41_m7_gate.json`, `exp42_forget_benefit.json`).

**Table 7.** Nine-subsystem ablation verdicts.

| Module | Mechanism | Verdict | Key evidence |
|---|---|---|---|
| M1_SEP | Expectation residual + sparse expansion | LOAD-BEARING | Synthetic high overlap drops 20/30 → 1/30 without residual; 0/30 without sparsity |
| M2_EPI | One-shot writing + episodic retrieval | LOAD-BEARING | Capacity = 1 drops 20/30 → 0/30 (iteration itself has no reliable net gain) |
| M3_CTX | Explicit context bias | **REDUNDANT** | Strict context test A 8/8, B 7/7 unchanged at κ = 0; compensated by expectation-bank templates |
| M4_CON | Systems consolidation (interleaved replay) | LOAD-BEARING | Old task 0.00/24 without interleaving vs 13.85/24 with interleaving (20 seeds) |
| M5_SEM | Slow neocortical learning | LOAD-BEARING | Freezing S after A yields old 13/24, new 8/24 vs unfrozen old 15/24, new 23/24 |
| M6_WM | Working-memory slots | LOAD-BEARING | Setting C = 1 lowers retention 3.75 → 1.00 (parametric, not emergent) |
| M7_NEU | Neuromodulatory write gate | **REDUNDANT** | Duplicate filtering fully redundant with θ_dup (2×2 writes 1/1/1/10); reward selectivity FS = 0.05 < 0.15 |
| M8_FOR | Retrieval suppression & pruning | **INERT** | Readout suppression unchanged top-1 (20 → 20) and zero causal forgetting; 4 pruning rules do not beat random (exp42) |
| M0_META | Metacognitive abstention | LOAD-BEARING | Risk-adjusted score 27.3 → 0.0 (depends on c_abst = 0.3; fails on homogeneous splits) |

Four clarifications apply: (1) M3_CTX appears active only until ablated—expectation templates separate contexts implicitly; (2) in `exp41` (5 seeds), either M7_NEU or θ_dup alone handles duplicate filtering, while continuous reward shifts Δg ≈ 0.2 are absorbed by the binary write threshold 0.5; (3) in `exp42` (N = 180, capacity 60, 5 seeds), none of four pruning policies outperforms random pruning; and (4) M0_META's load-bearing verdict holds only under heterogeneous probe distributions (Sec. 4.20).

### 4.9 Multi-seed statistical robustness

Repeating core separation conditions over 12 independent seeds confirms clean separation of the main effect and confirms no net gain from L = 3 Hopfield iteration (Table 8; `results/exp10_stats.json`).

**Table 8.** Twelve-seed recall summary (mean ± 95% CI out of 30).

| Condition | mean ± 95% CI | Mean written |
|---|---|---|
| share = 0.90, residual off, exact | **1.08 ± 0.16** | 23.1 |
| share = 0.90, residual on, exact | **24.42 ± 1.61** | 30.0 |
| share = 0.75, residual off, exact | 1.25 ± 0.49 | 30.0 |
| share = 0.75, residual on, exact | 29.83 ± 0.22 | 30.0 |
| share = 0.75, residual on, 20% dropout | 17.25 ± 1.66 | 30.0 |
| share = 0.75, residual on + Hopfield (L = 3), 20% dropout | 15.33 ± 2.12 | 30.0 |

### 4.10 Direct comparison of dual readout

Testing three readout modes on 60 stored items (50 queries per dropout level; `results/exp11_readout.json`):

| Feature dropout | Sparse code readout | Dense single-step | Dense + Hopfield (L = 3) |
|---|---|---|---|
| 30% | 50/50 | 50/50 | 50/50 |
| 45% | 48/50 | 49/50 | 49/50 |
| **60%** | **39/50** | **50/50** | **50/50** |
| 70% | 36/50 | 44/50 | 44/50 |

At ≤ 45% dropout all three readouts match; dense readout raises the reliable ceiling from ~45% to 60% (all degrade at 70%). Dense single-step and dense + Hopfield (L = 3) tie identically across every level, confirming no extra denoising gain from iteration on this task.

### 4.11 Generator sensitivity: narrow band of residual separation

Sweeping `share` from 0.80 to 0.999 (`results/exp12_sensitivity.json`):

| `share` | Realised input cosine | Code cos (off) | Code cos (on) | Recall (off) | Recall (on) | Written (off) | Written (on) |
|---|---|---|---|---|---|---|---|
| 0.80 | 0.933 | 0.698 | 0.122 | 1/30 | **30/30** | 30 | 30 |
| 0.85 | 0.965 | 0.804 | 0.181 | 1/30 | **30/30** | 29 | 30 |
| **0.90** | **0.986** | 0.872 | 0.308 | **1/30** | **25/30** | 18 | 30 |
| 0.92 | 0.991 | 0.886 | 0.361 | 1/30 | 0/30 | 13 | 29 |
| 0.95 | 0.997 | 0.919 | 0.515 | 1/30 | 0/30 | 6 | 27 |
| 0.98 | 1.000 | 0.929 | 0.764 | 1/30 | 1/30 | 3 | 18 |
| 0.999 | 1.000 | — | — | 1/30 | 1/30 | 1 | 1 |

Two boundaries emerge: (1) residual benefit is confined to realised input cosine ~**[0.96, 0.99]** (share 0.85–0.90), failing by share ≥ 0.92 and triggering write-deduplication rejection above 0.95; and (2) the no-residual 1/30 mixes encoding collision with deduplication rejection (only 18/30 written at share = 0.90), requiring separate reporting of write counts.

### 4.12 Gain sensitivity of retrieval contrast: β dose–response and re-audit

An initial L1 pilot (N = 2×10⁴) reported severe denoising failure that worsened with residuals. Channel-by-channel diagnostics (`exp19`–`exp20`) ruled out context noise, gating, initialisation, and suppression, isolating insufficient inverse temperature β = 20 as the sole cause (Table 9).

**Table 9.** Effect of inverse temperature β on 25% dropout recall at L0 and L1 (`exp14`, `exp20`, `exp20b`).

| Scale | β | Residual off (deg25) | Residual on (deg25) | Source |
|---|---|---|---|---|
| L0 N = 4×10³ | 20 | 0.975 ± 0.021 | 0.997 ± 0.006 | exp14 (8 seeds) |
| L0 N = 8×10³ | 20 | 0.938 ± 0.024 | 0.822 ± 0.038 | exp14 (8 seeds) |
| L0 N = 8×10³ | 100 | 1.000 ± 0.000 | 1.000 ± 0.000 | exp20b (8 seeds) |
| L0 N = 8×10³ | 20 | 0.900 (anchor) | 0.775 (anchor) | exp20b |
| L0 N = 1.6×10⁴ | 100 | 1.000 ± 0.000 | 1.000 ± 0.000 | exp20b (8 seeds) |
| L0 N = 1.6×10⁴ | 20 | 0.575 (anchor) | 0.275 (anchor) | exp20b |
| L1 N = 2×10⁴ | 20 | 8–12/40 | 1–2/40 | exp16 / exp20 anchor |
| L1 N = 2×10⁴ | 100 | 40/40 (deg 0–35%) | 40/40 (deg 0–35%) | exp20 (4 seeds) |

On the full L1 pipeline (N = 2×10⁴), β = 20 drops across 10%/25%/35% dropout as 39/8/0, whereas β ∈ {100, 500, 2500} achieve 40/40/40 with zero abstention; measured true-vs-top-competitor score gap averages 0.435 (p10 = 0.372), too narrow for β = 20 across 20,000 candidates.

**Mechanism and boundary.** An external zero-HCM vanilla soft-retrieval replication (Appendix F, `exp25`) shows that iid Gaussian keys without shared structure remain immune at β = 2 up to N = 10⁶, whereas 16-cluster shared-centroid keys collapse at β = 2 from 73.5% (10³) to 0% (10⁵), shifting β* from 2 to 5. Thus collapse is triggered by **candidate shared structure combined with scale**, consistent with softmax-sharpness theory [15] [16]. Because β* in the clustered replication rises only from 2 to 5 over 10³–10⁶ and dense sweeps show worst-case logarithmic bounds overshooting empirical knees (Sec. 4.21, Appendix G), we frame this result as a **gain-calibration boundary** rather than an exact universal log-N law.

### 4.13 Real Chinese dialogue: end-to-end retrieval, evaluation forensics, and learned encoding

#### 4.13.1 Corpus and end-to-end recall

Six author-exported Chinese WeChat conversations (154,104 messages across 4 group chats and 2 private chats spanning 5.7–11.7 months; chronological 80/20 split giving 123,281 training items; sender IDs SHA-256 anonymised; raw text excluded from public distribution) serve as the primary real-text testbed. On the first 2,000 messages of private session `peer-01`, we probe the first 200 stored items having < 0.5 character overlap with the rest of the store under 30% and 50% character masking (Table 10).

**Table 10.** End-to-end recall on 2,000 real Chinese messages across judging criteria.

| Configuration | Judging criterion | deg = 0.3 | deg = 0.5 |
|---|---|---|---|
| Random projection R512, λ = 1.0 (attractor only) | Canonical slot map (`exp22p`) | 200/200 | 197/200 |
| Random projection R512, λ = 0.6 (semantic blend) | Canonical slot map | 200/200 | 197/200 |
| Learned SVD-256 (corpus-fit, 1,457 written) | Canonical slot map (`exp23c`) | 199/200 | 181/200 |
| Identical R512 runs (`exp21` / `exp22o`) | Unpatched index artifact | 0/200 | 0/200 |

Scale caveat: while 2,000 items reach ceiling (200/200) under canonical slot mapping, scaling the same encoder to the full 92,760-item store (`exp29`) lowers 30% dropout recall to **129/200** (156/200 undegraded), reflecting real colloquial ambiguity at scale.

#### 4.13.2 Evaluation forensics: four instrument artifacts

Early real-corpus evaluations reported near-zero recall (0–4/200), which staged diagnostics traced entirely to four evaluation-script bugs rather than model failure: (1) **index-space shift**—assuming input i occupies slot i despite deduplication rejecting 545/2,000 writes, fixed by mapping slots to observation IDs via write timestamps (`obs_of`); (2) **untrained semantic soloing**—setting λ = 0 routed queries solely through an untrained semantic net; (3) **inverted lookup keys**—indexing observation dictionaries by slot IDs; and (4) **re-export recurrence**—legacy scripts (`exp21` / `exp22o`) retained `o['idx'] == i` and scored 0/200 on the exact runs that scored 200/200 and 197/200 under `exp22p`. This establishes a practical rule: **whenever write gating is active, evaluation scripts must embed slot-alignment self-checks and rule out instrument bugs before diagnosing mechanisms.**

#### 4.13.3 Learned character encoder: representation semantics vs retrieval gain

Fitting local character co-occurrence PPMI + truncated SVD (r = 256) yields three clear findings: (1) **small-sample degeneracy and zero-support fallback**—fitting on only 2,000 items gives no synonym separation over random projections (0.3598 vs 0.3568, n = 12, t = 0.08), and emoji-only messages reduced to empty strings hit zero-support dead rows, motivating a deterministic unit-vector fallback; (2) **representation-level semantics without retrieval advantage**—full-corpus fitting (123,281 items) separates synonym pairs (0.4656 vs 0.3568, t = 2.26) and zero-char-overlap pairs (0.0952 vs 0.0439, t = 2.78), yet on 300 paraphrase queries × 3 seeds (`exp29-F3`), although target cosine rises +0.206 (t = 28.3, p ≈ 1e-86; 0.703 vs 0.497), 83% is common-mode inflation across all candidates, leaving a net margin gain of only +0.035 (vs per-query SD 0.38), exact hit Δ = −0.01 (p = 0.648), and 11–27 pp worse degradation robustness (post-write code cosine 0.094 vs 0.027); and (3) **parity with cheap lexical baselines**—on 100 paraphrase queries, character bigrams (hit@1 38, hit@5 50), trigrams (32/40), and lightweight BM25 (41/54) match both HCM arms (hit@1 41–43), losing only on zero-character-overlap pairs.

#### 4.13.4 Context disambiguation for repeated utterances and event-identity fix

In the first 3,000 messages of `peer-01`, the high-frequency token "OK" occurs 155 times with pairwise content cosine 1.0, causing default deduplication to collapse all instances into one record. Bypassing deduplication to store K = 40 occurrences (chance 2.5%): no-context cues score 0/40 (all routed to SEPARATE); exact context scores 40/40; time-cell cues 38/40; 3-turn truncated EMA cues 6/40; and swapped-neighbour context 0/40 (100% hitting the cued neighbour). To resolve duplicate-event collapse structurally, `exp30` decouples **reusable content codes from append-only event records** (storing timestamps, sender, and session pointers), passing verification in `results/exp30a_event_identity.json` with 100/100 duplicate pairs and 20/20 triplets retrieved in their target time windows (vs 0/100 under deduplication).

### 4.14 Temporal association chains: negative baseline and one-shot replay links

On 9,033 `peer-02` training messages (7,340 stored, corpus-fit PPMI-SVD, same-session transductive setup), we sample 200 cross-speaker temporally adjacent pairs (i, j = i + 1, gap ≤ 30 s).

**Negative baseline (`exp27`).** Pure content completion achieves 200/200 self-recall but only 1/200 (0.5%) forward `next@5` (random control 0/200; median successor rank 2,666 vs control 3,170–4,006) across β ∈ {100, 500} and 0%/30% degradation—**forward temporal association does not emerge from content similarity alone.**

**One-shot replay links with dual readout (`exp28`).** Incrementing directed synaptic links W[slot_j, slot_i] += 1 during offline replay and separating a current readout a_1 from a successor readout a_2 = softmax(β·(scores + w·W·a_1)) produces Table 11.

**Table 11.** Dose–response of one-shot replay links with dual readout (out of 200; `results/exp28_replay_chain.json`).

| Link gain w | Dropout | self@1 (a_1) | next@1 (a_2) | next@5 | Joint (self & next) |
|---|---|---|---|---|---|
| 0 | 0% | 200/200 | 0/200 | 3/200 | 0/200 |
| 0 | 30% | 200/200 | 0/200 | 1/200 | 0/200 |
| 0.5 | 0% | 200/200 | 0/200 | 194/200 | 0/200 |
| 0.5 | 30% | 200/200 | 115/200 | 198/200 | 115/200 |
| 1.0 | 0% | 200/200 | 200/200 | 200/200 | 200/200 |
| 1.0 | 30% | 200/200 | 200/200 | 200/200 | 200/200 |
| 2.0 | 0% | 200/200 | 200/200 | 200/200 | 200/200 |
| 2.0 | 30% | 200/200 | 200/200 | 200/200 | 200/200 |

Dual readout prevents self-vs-next interference (a_1 stays 200/200 throughout), and the flip threshold follows the zero-free-parameter rule w* ≈ self_score − cos(code_j, code_i) (~1.0 at exact cues; lower at 30% dropout, where w = 0.5 already flips 115/200). This mechanism is an explicit transition-storage readout rather than link-free emergence; branching and missing-link stress tests remain open.

### 4.15 Confidence calibration and code-coherence features on real text

To test whether synthetic AUC = 1.000 overstates real-world metacognition, we evaluate 550 four-class probes on `peer-02` (150 clean, 150 deg30, 150 out-of-store, 100 frozen paraphrases; stratified 275/275 dev/eval split; `exp35` / `exp35b`) with logistic calibration over three feature sets: A (`raw_evidence`), B (+ mean/SD over 5×15% cue perturbations), and C (+ mean pairwise cosine of top-5 activated codes, i.e., code coherence):

| Feature set | AUC (eval) | ECE (eval) | Brier (eval) |
|---|---|---|---|
| A: single raw_evidence | 0.8713 | 0.0633 | 0.125 |
| B: + perturbation stats | 0.8754 | 0.1149 | 0.119 |
| C: + code coherence | **0.9140** | **0.0509** | **0.117** |

Three findings emerge: (1) uncalibrated `raw_evidence` is strongly overconfident (ECE = 0.283), and hard-subset AUC (deg30 + para + out, n = 400) is 0.883, confirming synthetic AUC = 1.000 was an easy-task artifact; (2) parameter-free code coherence raises eval AUC to 0.9140 and lowers ECE to 0.0509; and (3) at an explicit cost operating point (c_err = 1.0, c_abst = 0.25; `exp35b`), the calibrated threshold 0.768 cuts expected eval cost by 55% from 0.408 (cov 0.909, risk 0.424) to 0.182 (cov 0.418, risk 0.087, ECE = 0.047), yet fails the stricter pre-registered gate requiring pointwise non-inferiority across the entire coverage grid (strong risk reduction for cov ≤ 0.4, e.g., 0.200 → 0.0625 at cov 0.2, but up to +0.043 risk degradation around cov 0.5–0.7 and 0.9). Both outcomes are reported verbatim.

### 4.16 Pre-registered causal test of retrieval-induced suppression (negative result)

Adapting the retrieval-practice paradigm [53] [54] at N = 2,000 across `peer-02` and synthetic overlaps 0.3/0.6/0.9 (4 cells × 2 arms × 12 seeds = 96 runs; readout multiplier `sup ← (1 − ρ)·sup`, ρ = 0.15 on top-5 competitors vs off arm; `results/exp34_rif_causal.json`):

| Condition | Rp− hit (on) | Nrp hit (on) | Nrp hit (off) | Obs deficit (on) | Placebo (off) | Paired causal Δ (on − off) | Reversibility |
|---|---|---|---|---|---|---|---|
| peer-02 | 1.000 ± 0.000 | 0.843 ± 0.064 | 0.850 ± 0.041 | −0.157 [−0.192, −0.123] | −0.150 [−0.172, −0.127] | **−0.007 [−0.050, +0.037]** | 1.000 |
| syn o = 0.3 / 0.6 | 1.000 (ceil) | 1.000 | 1.000 | 0 | 0 | 0 | 1.000 |
| syn o = 0.9 | 0.332 (floor) | 0.343 ± 0.356 | 0.362 ± 0.329 | +0.012 [−0.035, +0.058] | +0.017 [−0.027, +0.063] | −0.023 [−0.073, +0.032] | 0.332 |

On `peer-02` (the sole cell with dynamic range), paired causal Δ = −0.007 (95% CI [−0.050, +0.037] spans zero; an earlier corpus pass likewise gave −0.023 [−0.052, +0.005]). The negative observational deficit (−0.157) matches the off placebo (−0.150) because strong competitors are intrinsically easier to recall. Under exponential softmax sharpening, forced top-1 retrieval is insensitive to readout multipliers; M8 readout suppression therefore serves only as an instantaneous retrieval gate, not a below-baseline forgetting mechanism.

### 4.17 An empirical trilemma for storage-amplitude suppression

Moving suppression into stored column amplitudes (`M[:, j] ← (1 − ρ)·M[:, j]`, exempting practised winners; `peer-02` N = 2,000, 4 doses × 12 seeds = 48 runs; `results/exp34b_storage_rif.json`):

| Pre-registered criterion | Measured result | Verdict |
|---|---|---|
| Below-baseline forgetting (ρ = 0.15) | Deficit 0.158 ± 0.096, 95% CI [0.107, 0.210] > 0 (placebo −0.150) | Pass |
| Exempt practised-winner collapse (ρ = 0.30) | Collapse 0.157 ± 0.039, 95% CI [0.137, 0.178] | Pass |
| Hub-slot formation (modal share ≥ 0.180) | 0.085–0.102 across arms | Fail |
| Full inverse-amplitude restoration | Restored to 0.880 (control 0.880, gap = 0.000) | Pass |
| Dose monotonicity (ρ = 0.15 / 0.30 / 0.50) | Deficit 0.158 → 0.290 → 0.705; winners 0.880 → 0.800 → 0.723 → 0.450 | Holds |

Together with Sec. 4.16, cosine-geometry attractor stores face an **empirical trilemma**: (a) readout multipliers are reversible but produce zero forgetting; (b) storage-amplitude decay creates real below-baseline forgetting (0.158) but couples it to monotonic collateral collapse of exempt winners (cost/benefit ratio rising 0.38 → 0.46 → 0.62), and any post-decay renormalisation cancels the effect entirely (isomorphic to homeostatic synaptic scaling [55]); (c) altering code directions is equivalent to deletion. Zero restoration gap confirms the effect is 100% amplitude-driven.

### 4.18 Context as a retrieval cue: energy-bias calibration and multi-timescale negative result

On `peer-01` (8,844 training items), we construct 200 cross-era content-neighbour pairs (i, j) with four probes: P1 era anchoring (content j + era context i → target i), P2 shuffled-context control, P3 ceiling, and P4 era-swap protection (content i + neighbour context → retain i). Four staged experiments (`exp36`–`exp36d`) show that injecting context into pre-retrieval evidence (`ev` channel) scores 0/135 on P1 even at gain κ = 32 because attractor iterations wash out initial pre-bias; injecting per-iteration **energy bias** (`ebias = κ·z(b_ctx)`) activates the channel immediately, within a narrow operating window κ ∈ [0.03, 0.08] at β = 100.

Fine-grid calibration (`exp36d`, 51 dev probes, 93 test probes × 3 seeds) compares single-slow-scale context (γ = 0.95) against multi-timescale context (τ ∈ {1, 10, 100, 1000}): single-scale at κ = 0.05 reaches dev P1 = 0.765 / P4 = 0.922 and test P1 = 0.806 / 0.806 / 0.774 (P4 ≥ 0.946), whereas multi-timescale collapses content protection P4 to 0.353 at κ = 0.05 and yields test P1 of only 0.247 / 0.194 / 0.183 at its sole valid point κ* = 0.03 (~59 pp below single-scale, failing the pre-registered gain gate). Slow components inflate cross-era z-score variance so wrong-era cues override content margins prematurely.

### 4.19 External baselines: classical associative memories vs inexpensive modern retrieval

On identical `peer-02` training data (N = 9,033, S256 encoding, 200 degraded probes), we benchmark HCM alongside both (1) **classical associative memories**—dense Hebbian Hopfield [11] and Kanerva SDM [56] (`exp38`, `exp47b`)—and (2) **inexpensive modern lexical and vector baselines**—character unigram/bigram BM25, TF-IDF kNN, and S256 vector kNN (`exp47`, `exp47b`) (Table 12).

**Table 12.** External baseline comparison on N = 9,033 real Chinese utterances (out of 200; `exp38_baselines.json`, `exp47_fair_retrieval.json`, `exp47b_collapse_baselines_m2.json`).

| Architecture / baseline | Stored items | deg = 0.3 | deg = 0.5 | Exact self@1 | Chain next@5 |
|---|---|---|---|---|---|
| Dense Hebbian Hopfield (`exp38`) | 9,033 | 2/200 (1.0%) | 2/200 (1.0%) | 0/200 | 0/200 |
| Kanerva SDM (`exp38` r = 146 / `exp47b` fixed r = 109) | 9,033 | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 | 0/200 |
| Character 1-gram BM25 (`exp47`) | 9,033 | **50/200 (25.0%)** | **50/200 (25.0%)** | — | — |
| Character 2-gram BM25 (`exp47`) | 9,033 | 47/200 (23.5%) | 33/200 (16.5%) | — | — |
| TF-IDF kNN (`exp47`) | 9,033 | 49/200 (24.5%) | 46/200 (23.0%) | — | — |
| S256 vector kNN (`exp47`) | 9,033 | 48/200 (24.0%) | 43/200 (21.5%) | — | — |
| **HCM (`exp38` / `exp47_hcm_ceiling`)** | 7,340 | 48/200 (24.0%) | 45/200 (22.5%) | 175/175 | 2/175 |

Three honest conclusions follow:

1. **Clear capacity gain over classical dense attractors, with implementation disclosure.** A 256-d Hebbian Hopfield net saturates near ~35 items [11] and collapses to 0/200 exact at N = 9,033. We explicitly disclose that `exp38` used SDM Hamming radius r = 146 (98.97% random-address activation, a degenerate setting); correcting the radius in `exp47b` to Kanerva's r = 109 (~1.03% activation) still gives 0/200 across all tiers from N = 8,656 to 92,760. All three architectures show near-zero `next@5`, confirming the temporal-chain vacuum is not specific to HCM.
2. **No single-step retrieval accuracy advantage over cheap lexical or kNN baselines.** On identical data and probes, character 1-gram BM25 (50/200), TF-IDF kNN (49/200), and S256 kNN (48/200) match or slightly exceed HCM (48/200). Across scale tiers (N = 8,656 → 92,760 in `exp47b`), modern lexical/vector baselines stay nearly flat at 22%–24.5% (slope −0.007 to −0.017 per decade), whereas classical Hopfield and SDM remain at 0%–1%.
3. **Positioning.** We do **not** claim HCM outperforms BM25 or exact kNN on single-step text lookup; its value is as an executable dynamical testbed spanning gating, consolidation, replay links, context bias, and abstention (for the modern attention–Hopfield–SDM lineage, see [13] [14]).

### 4.20 Public-corpus external test: completion, chaining, and abstention failure on DailyDialog

Repeating completion, chaining, and abstention on the public English dialogue corpus DailyDialog [57] (68,994 train, 18,176 test, CC BY 4.0; β = 100, L = 3, α = 0.02, use_resid = False):

- **Pattern completion.** Over N ∈ {2,000, 8,000, 20,000} (100 probes at 30% dropout), learned character encoder NEW256 hits 3 / 14 / 27 and R512 hits 3 / 11 / 20 (50% dropout: 3/12/24 vs 2/9/17), reflecting English's small 99-character alphabet and heavy surface overlap.
- **Temporal vacuum and replay-link transfer (`exp50`).** Across 200 cross-speaker adjacent turns, link-free `next@5` is 1/200–2/200 (self@1: 134/200 NEW256, 27/200 R512), replicating the temporal vacuum a third time. Adding the same one-shot replay links (w = 1.0) raises `next@5` to **141/200 (70.5%, Δ = +0.695, 200,000-permutation p = 0)** and retains 96/200 (48%) at 30% dropout (saturating at w = 3.0), confirming cross-lingual transfer.
- **Abstention inversion (negative result, `exp51`).** Comparing 100 degraded in-store probes against 100 unseen same-source test messages yields Mann–Whitney AUCs for `raw_evidence` of **0.335** on NEW256 (in-store mean 0.857 < out-of-store 0.894) and **0.063** on R512 (0.768 vs 0.933)—both inverted below chance. Switching to top1 − top2 retrieval margin (`exp51`, N = 8,000) still yields AUC 0.408 (deg 0.3, p = 0.999) and 0.541 (deg 0.5, p = 0.132). M0_META is therefore **a distribution-shift detector rather than an in-store membership detector** and fails on homogeneous splits.

### 4.21 Cross-encoder robustness, residual boundary, and synthetic dense sweep

Sweeping 2 encoders (R512 / S256) × 3 sparsities (α ∈ {0.01, 0.02, 0.04}) × 2 sizes (N ∈ {4,000, 9,033}) on 9,033 Chinese utterances (100 deg 0.3 probes):

**Part A: residual gain does not transfer to real text.**

| Encoder | α | N = 4,000 (on / off, Δ) | N = 9,033 (on / off, Δ) |
|---|---|---|---|
| R512 | 0.01 | 22 / 25 (−3) | 22 / 25 (−3) |
| R512 | 0.02 | 24 / 25 (−1) | 24 / 25 (−1) |
| R512 | 0.04 | 23 / 25 (−2) | 23 / 25 (−2) |
| S256 | 0.01 | 21 / 23 (−2) | 20 / 23 (−3) |
| S256 | 0.02 | 21 / 23 (−2) | 20 / 22 (−2) |
| S256 | 0.04 | 21 / 22 (−1) | 21 / 22 (−1) |

In all 12/12 cells, residual off ≥ residual on (mean −2/100), failing the pre-registered residual-advantage gate while increasing write counts by 21%–40%. Residual separation is therefore confined to the synthetic high-overlap band of Sec. 4.11.

**Part B: real-corpus β collapse knee (residual off, α = 0.02, N = 9,033).**

| Encoder | β = 5 | 10 | 20 | 50 | 100 | 200 | Plateau |
|---|---|---|---|---|---|---|---|
| R512 | 0 | 0 | 24 | 25 | 25 | 25 | 25 |
| S256 | 0 | 0 | 15 | 22 | 22 | 22 | 22 |

Both encoders exhibit a sharp transition around β ≈ 20 (zero hits at β ≤ 10; 22–25/100 plateau at β ≥ 50). Because real-text plateaus sit below the synthetic 0.9×n pre-registered threshold, the formal β* gate does not pass, while the qualitative low-β collapse replicates across encoders.

**Part C: synthetic staircase and dense-sweep falsification of the worst-case bound (`exp_g3_staircase.py`, `exp_g3br_prime.py`).** Across 5 overlaps × 2 sizes (2,000 and 20,000) × 3 seeds (30 cells), pooled Spearman correlation between overlap and minimal optimal β* is **ρ = 0.838** (stratified 0.901 at 2,000; 0.891 at 20,000), narrowly missing the pre-registered 0.90 cutoff; mean β*(o) runs 20/40/50/50/200 (N = 2,000) and 50/50/50/100/167 (N = 20,000), reaching 1,193/1,200 across all 30 cells for β ∈ [200, 2500] (direct raw cosine on retained input vectors reaches 1,194/1,200). A dense ×√2 sweep at o = 0.2, N = 2,000 (`G-R3b-prime`) measures true knees of 20 / 28.3 / 28.3, giving **knee·gap = 1.0–1.41 < ln N = 7.60** (5.4–7.6× below the worst-case lower bound; see Appendix G).

### 4.22 Same-corpus cross-encoder β* transfer

In `exp45` (3 seeds, 11 incremental checkpoints up to 9.5×10⁴ items, 64 queries at 30% dropout per checkpoint, with character encoder S256 and a learned semantic encoder trained on the **same corpus**), transferring β* ∈ [100, 500] calibrated on encoder A directly to encoder B achieves a transfer-to-grid-optimal ratio of **0.9964** (per-seed 0.9982 / 0.9912 / 1.0000; 1,669/2,112 hits vs 1,675/2,112 grid optimal), passing the pre-registered 0.90 threshold.

Two boundaries must be stated alongside this ratio: (1) both libraries share the **same training corpus** under different encoders rather than testing transfer to an unseen session; and (2) a fixed large **β = 2500** without calibration also attains grid-optimal performance across all 33 cells (1,675/2,112). The result therefore shows that per-encoder β retuning is unnecessary on a shared corpus, not that dynamic β* outperforms a sufficiently large fixed β.

---

## 5 Discussion

### 5.1 Separation comes from subtraction, not expansion alone

Dentate expansion and sparse firing are frequently equated with pattern separation [7] [9] [10]. Our synthetic controls show that order-preserving expansion plus top-k truncation cannot push apart items sharing a dominant slow component; subtracting an expectation-bank residual does. Yet real dialogue controls (Sec. 4.21) impose an equally important constraint: natural conversation lacks a single dominant shared direction, so expectation residuals give no retrieval benefit on real text and should not be enabled unconditionally.

### 5.2 Divergence between dual readout and attractor iteration

Decoupling sparse-code writing from dense-evidence retrieval extends reliable dropout tolerance from ~45% to 60%, showing that storage encoding and retrieval readout are distinct design axes. In contrast, multi-step Hopfield iteration (L = 3) provides no reliable net advantage over single-step dense matching in our single-item lookup tasks and can occasionally flip correct top-1 items under high overlap. Understanding when iterative attractor dynamics genuinely outperform one-step matching—and how to achieve equal-byte dual-store complementarity [32]—remains an open algorithmic problem.

### 5.3 Interleaving drives consolidation; static-tag prioritisation fails

Recent systems-consolidation models span selective encoding [26], uniform scheduling [27], and RL-driven online value scheduling [28] [29] (paralleling prioritised experience replay [30]). Our 20-seed result and constrained-buffer controls mark the failure boundary of **static write-time tags**: weighting replay by a frozen surprise score over-samples outliers without outperforming uniform interleaving; effective prioritisation requires value estimates updated online as the slow store learns. Table 6 further underscores that continual-learning evaluations must construct genuine coordinate contention to avoid placebo results.

### 5.4 Evaluation forensics and cheap-baseline discipline

Developing this benchmark surfaced four real-corpus judging artifacts (turning 200/200 into 0/200), a gain-calibration artifact (β = 20 mimicking residual harm), a degenerate SDM activation radius, and an early replay branch bug. Two transferable practices follow: (1) **audit instruments before attributing mechanisms** whenever a negative result appears; and (2) **report inexpensive lexical and nearest-neighbour baselines (BM25, kNN) on the exact same data and probes** alongside any neural memory model.

---

## 6 Limitations and Honest Scope

1. **Corpus coverage and real-text transfer.** Mechanistic attribution relies primarily on five synthetic generators; real-text evaluation covers only personal Chinese WeChat logs and English DailyDialog, without image, long-document, or multi-task continual real streams. Residual separation gains, learned-encoder retrieval gains, and homogeneous-split abstention do not transfer from synthetic benchmarks to real dialogue.
2. **Gain-calibration regime rather than a universal log-N law.** Although low-β collapse replicates across scales and in an external clustered soft-retrieval model, dense synthetic sweeps place empirical knees 5.4–7.6× below the worst-case bound (Sec. 4.21, Appendix G), fixed β = 2500 matches grid-optimal cross-encoder transfer (Sec. 4.22), and N = 10⁶ tests only a single fixed β = 100 operating point (Sec. 7).
3. **No reliable net gain from attractor iteration or over cheap baselines.** Multi-step Hopfield iteration (L = 3) does not reliably outperform single-step dense retrieval (L = 0), and on 9,033 real Chinese utterances HCM merely matches character BM25 and kNN (Sec. 4.19).
4. **Subsystem imbalance and unclosed equal-byte CLS test.** Ablation confirms M3 (context bias) and M7 (write gate) are redundant, M8 (forgetting/pruning) is inert, and M6 (working memory) is parametrically hard-coded. A strict equal-byte comparison showing two-tier consolidation outperforming the strongest single-buffer baseline (`exp31`) remains open, and the slow store is a two-layer low-rank network rather than a deep backbone.
5. **Complexity and scale limits.** Default writes are O(N²) due to linear deduplication scans (the opt-in inverted index is not wired into the default write API), and tier L3 (N = 2×10⁷) is a design and resource-accounting protocol rather than an executed run.
6. **No independent third-party human reproduction.** All code, experiments, automated guards, and manuscript revisions were produced within an author-directed automated workflow; internal audits and guards provide engineering QA, not independent peer review or third-party replication. Automated citation checks verify existence, metadata, and venue tiers; semantic alignment rests with the author.
7. **Scope of automated guards.** Guards G1–G4 verify consistency between registered assertions and JSON outputs, offline citation metadata, reference closure, and file hashes; they do not substitute for independent methodological review. Full build history is logged in `docs/REVISIONS.md`.

---

## 7 Scale Measurements and Supercomputer Protocol (L0–L3)

HCM's storage and core operations exploit sparse or low-rank structure across four scale tiers (Table 13).

**Table 13.** Scale protocol L0–L3 and current execution status.

| Tier | d_x | d_h | k | Episodic items N | Semantic d_z | Status |
|---|---|---|---|---|---|---|
| L0 | 128 | 1,024 | 20 | 2×10³ – 1.6×10⁴ | 64 | Executed (laptop CPU, seconds–minutes) |
| L1 | 512 | 4,096 | 82 | 2×10⁴ | 256 | Executed (laptop CPU, β = 100 ceiling) |
| L2 | 2,048 | 16,384 | 328 | 10⁵ – 10⁶ | 1,024 | Fixed β = 100 operating points executed (see below) |
| L3 | 8,192 | 65,536 | 1,311 | 2×10⁷ | 4,096 | Design protocol (not executed) |

**Memory accounting.** At L3 (d_h = 65,536, k = 1,311, N = 2×10⁷), sparse column storage for M requires **~210 GB** (vs ~5.24 TB dense). However, the dense evidence matrix D (~51% non-zero, write-time state dependent) still requires ~5.24 TB in fp32 and prototype matrix P ~655 GB, bringing full-system L3 memory to ~6.1 TB (~3.5 TB with fp16 D and externalised P); sparse M is necessary but not the sole memory bottleneck (`docs/MODEL.md`).

**L1 and L2 / 10⁶ measurements (`exp20`, `exp52`).**
- **L1 (N = 2×10⁴, d_h = 4,096).** At β = 100 across 4 seeds, both arms score 40/40 across 0%/10%/25%/35% dropout (448–453 s write, 2.5 s/query), overturning the earlier β = 20 L1 failure report.
- **L2 step-lock equivalence (`exp52`, N = 2×10⁵, seed 0, β = 100).** The sparse fastpath matches the reference path item-by-item (`hard_mismatch = 0`, `max_d_raw = 2.1×10⁻⁷`, zero abstention) at ~0.60 s/item write and 52.7 GB peak RAM.
- **10⁶ single-operating-point check (`exp52`, N = 10⁶, seed 0, fixed β = 100).** Writes are audited via sampled gate/deduplication checks every 1,000 items (1,000 checks, 0 anomalies); both residual arms score **60/60** at 0% and 25% dropout across 60 evenly spaced probes (zero abstention), using 3.75 GB CSR index, 75.2 GB peak RAM, and 158.8–178.8 s/query. **Scope bound:** because this run uses a single seed and a single fixed β = 100 without sweeping β, it verifies 10⁶ engineering feasibility at one operating point and does not test a β*(10⁶) scaling law or cross-seed generalisation.

**Open architectural gaps and large-scale questions.** The duplicate-event collapse noted in earlier reviews was resolved and verified in `exp30` / `exp30a` (100/100 duplicate pairs recalled in time windows, Sec. 4.13.4), whereas strict equal-byte CLS complementarity (`exp31`) and branching/missing-link temporal chains (`exp33`) remain open. Large-scale questions for future work include: (1) joint (d_h, N) denoising boundaries with multi-β sweeps; (2) whether modified iterative attractor rules yield net gains at high load; (3) interaction of interleave ratio, buffer size, and consolidation schedule at scale; and (4) scalable calibrated uncertainty estimation on both heterogeneous and homogeneous streams.

---

## 8 Methods and Reproducibility

**Repository layout and tools:**
- Reference model: `src/hcm/` (12 pure-NumPy modules: `ops`, `encoder`, `episodic`, `semantic`, `wm`, `gate`, `consolidate`, `control`, `data`, `model`, `text_encoder`, `fastpath`).
- Benchmarks: `bench/` (`exp1`–`exp59` plus one-command runner `bench/reproduce_all.py`).
- Verification and build tools: `tools/build_paper.py` (citation compilation and auto-generated module evidence appendix), `tools/check_claims.py` (numeric traceability and wording scan), `tools/verify_citations.py` (six-channel offline-cached citation audit), `tools/update_cited_ids.py` (bidirectional reference closure), `tools/make_figures.py` (5 main figures), `tools/export_docx.py` / `tools/export_html.py` (document export), and `repro/run_guards.py` (guards G1–G4).

**Default L0 hyperparameters** (rationales in `docs/MODEL.md`): ρ = 8, α ≈ 0.0195 (k = 20), β = 20 (small-library default; raise to β ≥ 100 for N ≥ 4,000), L = 3, C = 4, η_w = 0.35, θ_same = 0.90, κ = 8.0, u_meta = 0.02, n_r = 32, epochs = 3, interleave = 0.5, θ_rec = 0.25, δ = 0.06, ρ_rif = 0.15.

**Reproduction and verification commands:**

~~~text
# 1. Create isolated environment with pinned dependencies (Python 3.11+, tested 3.14.0)
python -m venv .venv-repro
.venv-repro\Scripts\pip install -r repro\requirements.txt

# 2. Run end-to-end reproduction (24 steps: benchmarks, figures, paper build, exports)
.venv-repro\Scripts\python bench\reproduce_all.py

# 3. Run all four automated verification guards (claims, citations, closure, SHA-256)
.venv-repro\Scripts\python repro\run_guards.py
~~~

**Citation verification pipeline.** All 448 bibliography records were retrieved and cached offline via Crossref, PubMed, Europe PMC, OpenAlex, and arXiv APIs (zero manually typed DOIs); `tools/build_paper.py` fails hard on any unresolved citation token.

**AI-assisted research disclosure.** Under the human author's continuous direction, LLM-based coding and research agents were used to implement reference code, execute benchmarks, and draft and revise the manuscript. The human author determined the research direction, scope, real-corpus anonymisation, and boundary decisions, and takes full responsibility for all claims, code, and exposition. AI systems are not listed as authors. Automated guards and internal adversarial audits constitute engineering QA and do not replace independent human peer review.

---

## Appendix A: Biological Correspondences and Departures

| Model component | Biological counterpart | Alignment | Explicit departure |
|---|---|---|---|
| Expectation-bank residual | Adaptation / habituation / feedforward inhibition | Subtractive decorrelation | Max 8 templates; no cortical hierarchy |
| Expansion + k-WTA | Dentate gyrus granule cells | ~2% sparsity (α = 0.02) | No granule-cell neurogenesis/maturation |
| Dual readout | Projection to CA3 and CA1 | Sparse writing vs dense retrieval | No CA1 comparator microcircuit |
| Modern Hopfield | CA3 recurrent collaterals | Attractor dynamics | Softmax update is a mathematical idealisation |
| Cascade plasticity | Synaptic cascade model | Per-coordinate plasticity protection | Scalar proxy ω rather than multi-state cascade |
| Interleaved replay | SWR + cortical slow waves | Offline interleaved reactivation | Event-level sampling, not millisecond sequences |
| Three-way control | Prefrontal–hippocampal control | Abstention as a first-class output | Single confidence scalar and static thresholds |
| Four forgetting modes | Active suppression + synaptic decay | Distinguishes modulation vs pruning | No molecular plasticity mechanism |

## Appendix B: Primary Result File Index

All JSON result files (with conditions and seeds) reside in `results/`:
- Core synthetic benchmarks: `exp1_separation.json`, `exp2c_capacity_edge.json`, `exp4c_capacity_pressure.json`, `exp5_paired.json`, `exp6_continual.json`, `exp6b_buffer.json`, `exp7_wm.json`, `exp8_meta.json`, `exp10_stats.json`, `exp11_readout.json`, `exp12_sensitivity.json`, `exp13_confidence.json`, `exp14_resid_harmful.json`, `exp15_priority_power.json`.
- Scale, sparsity, and gain diagnostics: `exp17_sparse_index.json`, `exp18_false_alarm.json`, `exp19_denoising_diagnosis.json`, `exp20_resid_beta_l1.json`, `exp20b_resid_beta_l0.json`, `exp25_collapse_external.json`, `g3_staircase_cells.json`, `g3_analysis.json`, `g3br_prime.json`, `exp45_analyze.json`, `exp52_analyze.json`.
- Ablations, real corpora, and external baselines: `g4_ledger.json`, `exp22p_*.json`, `exp27_*.json`, `exp28_replay_chain.json`, `exp29_*.json`, `exp30a_event_identity.json`, `exp34_rif_causal.json`, `exp34b_storage_rif.json`, `exp35_calibration.json`, `exp35b_operating_points.json`, `exp36d_*.json`, `exp38_baselines.json`, `exp41_m7_gate.json`, `exp42_forget_benefit.json`, `exp47_fair_retrieval.json`, `exp47b_collapse_baselines_m2.json`, `exp50_*.json`, `exp51_*.json`, `exp58_wm_capacity.json`.

## Appendix C: Citation Verification Report

All 448 bibliography records are verified offline from six-channel API caches (Crossref, PubMed E-utilities, Europe PMC, OpenAlex, arXiv API, and book/web cross-checks): 100% resolved, 0 retracted, 0 cited rejects, 0 untiered journals, and 79.5% T1+T2 share (T1 = 258, T2 = 98, T3 = 92; full log in `audit/citations-report.md`). Any metadata mismatch, retraction, or cited rejection causes a non-zero gate exit.

## Appendix D: Engineering Feasibility — Sparse Storage and Inverted Index

Retrieval is dominated by $M_n^\top v$ ($d_h \times N$) and Hopfield iteration $M_n a$. Because every column stores exactly k = 20 non-zeros, $M_n$ can be represented losslessly as column value pairs plus a CSR inverted index. Equivalence verification across 3 seeds × N ∈ {2,000, 16,000} (300 queries; `results/exp17_sparse_index.json`) gives max absolute error ≤ 2.2×10⁻⁶ and 100% top-1 identity:

| N | matvec dense/sparse (µs) | Hopfield L = 3 dense/sparse (ms) | RAM dense/sparse (MB) | Compression |
|---|---|---|---|---|
| 2,000 | 137–211 / 162–322 | 31–57 / 27–65 | 8.2 / 0.8 | 10.1× |
| 16,000 | 1,672–1,961 / 3,247–3,984 | 272–315 / 225–391 | 65.5 / 6.4 | 10.2× |

Sparse storage is numerically equivalent and provides ~10× memory compression (~17× inverted-only), which is critical for L2/L3 M storage, though at N = 16,000 on laptop CPU dense BLAS streaming remains ~2× faster than random scatter until larger scales, candidate pruning, or GPU CSR kernels apply.

## Appendix E: Theory — Analytic False-Alarm Bound for k-Sparse Codes

**Model.** Support overlap $S_j = |\mathrm{supp}(c_j) \cap \mathrm{supp}(h)|$ between an out-of-store query code $h$ and a random stored code $c_j$ follows $S \sim \mathrm{Hypergeom}(d_h, k, k)$ (mean $k^2/d_h$), yielding uniform-code score $S/k$ and max false-alarm CDF $F_S(x)^N$ over $N$ independent items.

**Verification** (`bench/exp18_false_alarm.py`, `results/exp18_false_alarm.json`):

| $d_h$ | $N$ | Single-pair KS | Max mean (emp / analytic median) | Max p99 (emp / analytic) |
|---|---|---|---|---|
| 1,024 | 2,000 | 0.0140 | 0.187 / 0.20 | 0.25 / 0.25 |
| 1,024 | 16,000 | 0.0072 | 0.222 / 0.20 | 0.30 / 0.30 |
| 1,024 | 200,000 | 0.0023 | 0.264 / 0.25 | 0.30 / 0.30 |
| 4,096 | 2,000 | 0.0030 | 0.112 / 0.10 | 0.15 / 0.15 |
| 4,096 | 16,000 | 0.0003 | 0.145 / 0.15 | 0.20 / 0.20 |
| 4,096 | 200,000 | 0.0003 | 0.170 / 0.15 | 0.20 / 0.20 |

On the actual encoder path (orthogonal $W_e$, truncated top-k), max out-of-store score vs in-store self-match is 0.192 vs 0.998 (margin 0.81) at $d_h = 1,024$ and 0.120 vs 0.999 (margin 0.88) at $d_h = 4,096$. By union bound $N \cdot P(S \ge s^*) \ll 1$, the critical library size where random false alarms reach half self-match ($S \ge 10$) is $N^* \approx 1.3\times 10^{11}$ ($d_h = 1,024$) and $3.2\times 10^{16}$ ($d_h = 4,096$), confirming Sec. 4.3: the practical bottleneck is degraded self-match dropping into the false-alarm band, not rapid false-alarm growth.

**Relation to extreme-value interference theory.** This union bound characterises worst-case false-alarm capacity for independent sparse codes; in the same family, Ghaffari et al. derive an $\Omega(\sqrt{\log N})$ evidence-margin lower bound for softmax retrieval under accumulating distractors [16]. Our β dose–response measurements (Sec. 4.12, Appendix G) sit on the gain-compensation side of that framework, with structured sparse corpora showing empirical knees far below worst-case analytic bounds.

## Appendix F: External Replication — Shared-Structure Low-β Collapse Outside HCM

To rule out HCM code artifacts, we test a zero-HCM vanilla soft retriever ($a = \mathrm{softmax}(\beta K q)$, $r = \mathrm{unit}(a^\top K)$, predicted by $\arg\max(Kr)$; `bench/exp25_collapse_external.py`, `results/exp25_collapse_external.json`) across three key geometries and $N \in \{10^3, 10^4, 10^5, 10^6\}$ (50 probes at $10^6$, 200 elsewhere):

| Key geometry | β*(N) across N | hit@1 at β = 2 across N |
|---|---|---|
| iid Gaussian keys (no shared structure) | 2, 2, 2, 2 (no collapse) | 98.5%, 100%, 100%, 100% |
| Binary k-sparse codes (hypergeometric) | 2, 2, 2, 2 (near-immune) | 89.5%, 100%, 88%, 88% |
| 16-cluster shared-centroid keys | **2, 5, 5, 5** | **73.5%, 8.5%, 0%, 4%** |

Trigger conditions separate cleanly: (1) unstructured random keys are immune to low β; (2) shared cluster centroids cause β = 2 recall to collapse from 73.5% to 0%–4% as N grows, requiring higher β; and (3) discrete atomic sparse codes stay largely immune, indicating HCM's collapse involves semantic/neighbour coupling. Because clustered β* rises only from 2 to 5 between $10^3$ and $10^6$, the data support shared-structure temperature sensitivity rather than a tight logarithmic fit.

## Appendix G: Why the Analytic Lower Bound Overshoots the Empirical Staircase (G-R3b Analysis and Dense Sweep)

In the synthetic staircase (`exp_g3_staircase.py`), the pre-registered worst-case bound $\beta \ge \ln N / \mathrm{gap}$ (152 at N = 2×10³; 198.1 at N = 2×10⁴) prices the hardest probe to beat its nearest competitor at false-alarm rate ≤ 1/N. Empirical β* falls 2–7.6× below this bound across low- and mid-overlap cells (exceeding it only at o = 0.8, N = 2×10³; narrowing to 1.0–2.0× at high overlap and larger N). Three mechanisms explain **why the analytic lower bound overshoots**:

1. **Typical vs worst-case competition.** The bound prices adversarial worst-case overlap, whereas 40-probe empirical β* is governed by typical competition under star-shaped shared pools where most distractors sit far from the cue.
2. **Dual readout shifts the saturation knee.** Because retrieval sharpens dense evidence, recall hits ceiling at a **saturation knee** once β exceeds readout noise, well below the worst-case capacity bound at low load.
3. **Coarse-grid floor masking.** Where cells are not pinned to the grid floor, growth tracks the expected direction—at o = 0, a 10× jump in N shifts β* from 20 to 50 (**ratio 2.5 vs ln 10** ≈ 2.30), and at o = 0.6 from 50 to 100 (ratio 2.0)—whereas at o = 0.2 (mean 40 → 50, ratio 1.25) and o = 0.4 (50 → 50) grid quantisation masks the shift.

**G-R3b-prime dense sweep (added in v1.4, `bench/exp_g3br_prime.py`, `results/g3br_prime.json`).** Sweeping 12 β values in ×√2 steps (7.07 → 320) at o = 0.2, N = 2×10³ (3 seeds, deg 0.3, 40 probes) returns a clean negative verdict on the revised survival condition: true knees occur at 20 / 28.3 / 28.3 (recall 0.0 across all seeds at β = 14.1, jumping to 1.00 / 0.975 / 0.975 at β = 20 and 1.00 across all seeds at β = 28.3, with score margin jumping from 0.386–0.388 to 0.788–0.811). With gap = 1/k = 0.05, **knee·gap = 1.0–1.41 < ln N = 7.60** (5.4–7.6× below the bound). The worst-case bound thus acts only as an adversarial upper reference and does not predict empirical knees on structured sparse corpora.

**Cross-check against a real agent memory (Stage 0, descriptive).** For scale context, a single-day snapshot audit of one deployed agent memory store (2026-11-20; `results/stage0_retrieval_crosscheck.json`) found a retrieval pool of 132 entries with a median age of 43 days (89% in the 31–60 day bucket, 0 in 8–30 days); 11,171 recorded retrieval hits covered 44 unique entries (33.3% pool coverage) with a median hit age of 48 days and oldest hit at 76 days (zero hits in 8–30 days), whereas the underlying entity libraries had a median age of 25 days (both independently reconstructed libraries: median 25 days, oldest 67 days). Concentration of retrieval pressure on older entries is directionally consistent with the saturation dynamics above, though as a single-day descriptive snapshot it supports no longitudinal extrapolation.


---

## References

[1] McClelland et al. (1995). Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory. *Psychological Review*. doi:10.1037/0033-295x.102.3.419 PMID:7624455 〔T1〕

[2] Squire (1992). Memory and the hippocampus: A synthesis from findings with rats, monkeys, and humans. *Psychological Review*. doi:10.1037/0033-295x.99.2.195 PMID:1594723 〔T1〕

[3] Kumaran et al. (2016). What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated. *Trends in Cognitive Sciences*. doi:10.1016/j.tics.2016.05.004 PMID:27315762 〔T1〕

[4] Squire (1998). Episodic memory, semantic memory, and amnesia. *Hippocampus*. doi:10.1002/(sici)1098-1063(1998)8:3<205::aid-hipo3>3.0.co;2-i PMID:9662135 〔T2〕

[5] Fusi et al. (2005). Cascade Models of Synaptically Stored Memories. *Neuron*. doi:10.1016/j.neuron.2005.02.001 PMID:15721245 〔T1〕

[6] Benna (2016). Computational principles of synaptic memory consolidation. *Nature Neuroscience*. doi:10.1038/nn.4401 PMID:27694992 〔T1〕

[7] Leutgeb et al. (2007). Pattern Separation in the Dentate Gyrus and CA3 of the Hippocampus. *Science*. doi:10.1126/science.1135801 PMID:17303747 〔T1〕

[8] Neunuebel (2014). CA3 Retrieves Coherent Representations from Degraded Input: Direct Evidence for CA3 Pattern Completion and Dentate Gyrus Pattern Separation. *Neuron*. doi:10.1016/j.neuron.2013.11.017 PMID:24462102 〔T1〕

[9] Yassa (2011). Pattern separation in the hippocampus. *Trends in Neurosciences*. doi:10.1016/j.tins.2011.06.006 PMID:21788086 〔T1〕

[10] Rolls (2013). The mechanisms for pattern completion and pattern separation in the hippocampus. *Frontiers in Systems Neuroscience*. doi:10.3389/fnsys.2013.00074 PMID:24198767 〔T1〕

[11] Hopfield (1982). Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences*. doi:10.1073/pnas.79.8.2554 PMID:6953413 〔T1〕

[12] Demircigil (2017). On a Model of Associative Memory with Huge Storage Capacity. *Journal of Statistical Physics*. doi:10.1007/s10955-017-1806-y 〔T2〕

[13] Ramsauer et al. (2020). Hopfield Networks is All You Need. *arXiv preprint*. 〔T3〕

[14] Bricken (2021). Attention Approximates Sparse Distributed Memory. *Advances in Neural Information Processing Systems 34*. 〔T2〕

[15] Veličković et al. (2024). Softmax is not Enough (for Sharp Size Generalisation). *arXiv preprint*. 〔T3〕

[16] Ghaffari et al. (2026). Context Poisoning as Extreme-Value Attention Interference in Long-Context Language Models. *arXiv preprint*. 〔T3〕

[17] Wilson (1994). Reactivation of Hippocampal Ensemble Memories During Sleep. *Science*. doi:10.1126/science.8036517 PMID:8036517 〔T1〕

[18] Buzsáki (2015). Hippocampal sharp wave‐ripple: A cognitive biomarker for episodic memory and planning. *Hippocampus*. doi:10.1002/hipo.22488 PMID:26135716 〔T2〕

[19] Foster (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. doi:10.1038/nature04587 PMID:16474382 〔T1〕

[20] Diba (2007). Forward and reverse hippocampal place-cell sequences during ripples. *Nature Neuroscience*. doi:10.1038/nn1961 PMID:17828259 〔T1〕

[21] Girardeau et al. (2009). Selective suppression of hippocampal ripples impairs spatial memory. *Nature Neuroscience*. doi:10.1038/nn.2384 PMID:19749750 〔T1〕

[22] Frankland (2005). The organization of recent and remote memories. *Nature Reviews Neuroscience*. doi:10.1038/nrn1607 PMID:15685217 〔T1〕

[23] Klinzing et al. (2019). Mechanisms of systems memory consolidation during sleep. *Nature Neuroscience*. doi:10.1038/s41593-019-0467-3 PMID:31451802 〔T1〕

[24] Winocur (2011). Memory Transformation and Systems Consolidation. *Journal of the International Neuropsychological Society*. doi:10.1017/s1355617711000683 PMID:21729403 〔T2〕

[25] Sekeres et al. (2018). The hippocampus and related neocortical structures in memory transformation. *Neuroscience Letters*. doi:10.1016/j.neulet.2018.05.006 PMID:29733974 〔T1〕

[26] Nagy et al. (2025). Adaptive compression as a unifying framework for episodic and semantic memory. *Nature Reviews Psychology*. doi:10.1038/s44159-025-00458-6 〔T1〕

[27] Sun et al. (2023). Organizing memories for generalization in complementary learning systems. *Nature Neuroscience*. doi:10.1038/s41593-023-01382-9 PMID:37474639 〔T1〕

[28] Spens et al. (2025). Modelling the control of offline processing with reinforcement learning. *Advances in Neural Information Processing Systems 38*. doi:10.52202/085713-4913 〔T2〕

[29] Fountas et al. (2026). Why the Brain Consolidates: Predictive Forgetting for Optimal Generalisation. *arXiv preprint*. 〔T3〕

[30] Schaul et al. (2016). Prioritized Experience Replay. *arXiv preprint*. 〔T3〕

[31] Lu et al. (2022). A neural network model of when to retrieve and encode episodic memories. *eLife*. doi:10.7554/eLife.74445 PMID:35142289 〔T2〕

[32] Spens (2024). A generative model of memory construction and consolidation. *Nature Human Behaviour*. doi:10.1038/s41562-023-01799-z PMID:38242925 〔T1〕

[33] French (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*. doi:10.1016/s1364-6613(99)01294-2 PMID:10322466 〔T1〕

[34] Kirkpatrick (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences*. doi:10.1073/pnas.1611835114 PMID:28292907 〔T1〕

[35] Saxena et al. (2022). Learning in deep neural networks and brains with similarity-weighted interleaved learning. *Proceedings of the National Academy of Sciences*. doi:10.1073/pnas.2115229119 PMID:35759669 〔T1〕

[36] Miller (1956). The magical number seven, plus or minus two: Some limits on our capacity for processing information. *Psychological Review*. doi:10.1037/h0043158 〔T1〕

[37] Cowan (2001). The magical number 4 in short-term memory: A reconsideration of mental storage capacity. *Behavioral and Brain Sciences*. doi:10.1017/s0140525x01003922 PMID:11515286 〔T1〕

[38] Lisman (1995). Storage of 7 ± 2 Short-Term Memories in Oscillatory Subcycles. *Science*. doi:10.1126/science.7878473 PMID:7878473 〔T1〕

[39] Shenhav et al. (2013). The Expected Value of Control: An Integrative Theory of Anterior Cingulate Cortex Function. *Neuron*. doi:10.1016/j.neuron.2013.07.007 PMID:23889930 〔T1〕

[40] Fleming (2012). The neural basis of metacognitive ability. *Philosophical Transactions of the Royal Society B: Biological Sciences*. doi:10.1098/rstb.2011.0417 PMID:22492751 〔T1〕

[41] Packer et al. (2023). MemGPT: Towards LLMs as Operating Systems. *arXiv preprint*. 〔T3〕

[42] Park et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *arXiv preprint*. 〔T3〕

[43] Chhikara et al. (2025). Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. *arXiv preprint*. 〔T3〕

[44] Rasmussen et al. (2025). Zep: A Temporal Knowledge Graph Architecture for Agent Memory. *arXiv preprint*. 〔T3〕

[45] Gutiérrez et al. (2024). HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models. *Advances in Neural Information Processing Systems*. 〔T2〕

[46] Gutiérrez et al. (2025). From RAG to Memory: Non-Parametric Continual Learning for Large Language Models. *arXiv preprint*. 〔T3〕

[47] Xu et al. (2025). A-MEM: Agentic Memory for LLM Agents. *arXiv preprint*. 〔T3〕

[48] Zhang et al. (2024). A Survey on the Memory Mechanism of Large Language Model based Agents. *arXiv preprint*. 〔T3〕

[49] O'Keefe (1971). The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat. *Brain Research*. doi:10.1016/0006-8993(71)90358-1 PMID:5124915 〔T2〕

[50] Hafting (2005). Microstructure of a spatial map in the entorhinal cortex. *Nature*. doi:10.1038/nature03721 PMID:15965463 〔T1〕

[51] Medina (2018). Neural, Cellular and Molecular Mechanisms of Active Forgetting. *Frontiers in Systems Neuroscience*. doi:10.3389/fnsys.2018.00003 PMID:29467630 〔T1〕

[52] McGaugh (2004). THE AMYGDALA MODULATES THE CONSOLIDATION OF MEMORIES OF EMOTIONALLY AROUSING EXPERIENCES. *Annual Review of Neuroscience*. doi:10.1146/annurev.neuro.27.070203.144157 PMID:15217324 〔T1〕

[53] Anderson et al. (1994). Remembering can cause forgetting: Retrieval dynamics in long-term memory. *Journal of Experimental Psychology: Learning, Memory, and Cognition*. doi:10.1037/0278-7393.20.5.1063 PMID:7931095 〔T2〕

[54] Anderson (2001). Suppressing unwanted memories by executive control. *Nature*. doi:10.1038/35066572 PMID:11268212 〔T1〕

[55] Turrigiano et al. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature*. doi:10.1038/36103 PMID:9495341 〔T1〕

[56] Pentti Kanerva (1988). Sparse Distributed Memory. *MIT Press*. 〔T3〕

[57] Yanran Li et al. (2017). DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset. *arXiv preprint*. 〔T3〕


---

## Appendix H: Module Evidence Base (Auto-Generated)
Per model module, up to 8 representative high-authority sources in the citation bank (T1 first, excluding errata and author-less supplemental items).

This table does NOT claim each reference directly supports a specific claim of this paper; it only reports evidence-source coverage per module. Full fields (DOI, PMID, verification status, tier) live in `refs/refs.jsonl` and `audit/citations-report.md`.

**M0_META** (44 entries in bank, 8 representative shown)

- Cockburn (2026). Reliability-based arbitration reveals heterogeneous model-based and model-free reinforcement learning strategies linked to compulsivity and impulsivity. *Nature Communications*. 〔T1〕
- Yu (2026). Medial prefrontal cortex and ventrolateral orbitofrontal cortex inputs into the ventrolateral periaqueductal grey region differentially regulate pain and anxiety like behavior. *Neuroscience*. 〔T1〕
- Zheng (2025). Flexible Prefrontal Control over Hippocampal Episodic Memory for Goal-Directed Generalization. *Proceedings of Cognitive Computational Neuroscience 2025*. 〔T1〕
- Chen (2025). A Neural Network-Based Prediction Model for Students' Mathematical Metacognitive Monitoring Ability. *2025 7th International Conference on Computer Science and Technologies in Education (CSTE)*. 〔T1〕
- Boldt (2022). Partially Overlapping Neural Correlates of Metacognitive Monitoring and Metacognitive Control. *The Journal of Neuroscience*. 〔T1〕
- Farina (2020). Hippocampal and prefrontal contributions to memory retrieval: Examination of immediate early gene, NMDA receptor and environmental interactions. *European Journal of Neuroscience*. 〔T1〕
- Vassena (2020). Surprise, value and control in anterior cingulate cortex during speeded decision-making. *Nature Human Behaviour*. 〔T1〕
- Krueger (2018). Shaping Model-Free Reinforcement-Learning with Model-Based Pseudorewards. *2018 Conference on Cognitive Computational Neuroscience*. 〔T1〕

**M1_SEP** (49 entries in bank, 8 representative shown)

- Ouchi (2024). Predictive grid coding in the medial entorhinal cortex. *Science*. 〔T1〕
- Singh (2023). Mechanisms of Input-Frequency Dependent Pattern Separation in the Dentate Gyrus. *2023 Conference on Cognitive Computational Neuroscience*. 〔T1〕
- Bjornn (2022). The contributions of eye gaze fixations and target-lure similarity to behavioral and fMRI indices of pattern separation and pattern completion. *Cognitive Neuroscience*. 〔T1〕
- Suthana (2021). Pattern Separation in the Human Hippocampus: Response to Quiroga. *Trends in Cognitive Sciences*. 〔T1〕
- Kim (2020). Place cell maps slowly develop via competitive learning and conjunctive coding in the dentate gyrus. *Nature Communications*. 〔T1〕
- Chen (2018). It’s About Time: Temporal Dynamics of Dentate Gyrus Pattern Separation. *Neuron*. 〔T1〕
- Huffman (2017). Age-related impairment on a forced-choice version of the Mnemonic Similarity Task. *Behavioral Neuroscience*. 〔T1〕
- Gandy (2017). Pattern Separation: A Potential Marker of Impaired Hippocampal Adult Neurogenesis in Major Depressive Disorder. *Frontiers in Neuroscience*. 〔T1〕

**M2_EPI** (50 entries in bank, 8 representative shown)

- Li (2024). Mechanisms of memory-supporting neuronal dynamics in hippocampal area CA3. *Cell*. 〔T1〕
- Etter (2023). Optogenetic frequency scrambling of hippocampal theta oscillations dissociates working memory retrieval from hippocampal spatiotemporal codes. *Nature Communications*. 〔T1〕
- Grande (2019). Holistic Recollection via Pattern Completion Involves Hippocampal Subfield CA3. *The Journal of Neuroscience*. 〔T1〕
- GoodSmith (2019). Dentate Gyrus Mossy Cells Share a Role in Pattern Separation with Dentate Granule Cells and Proximal CA3 Pyramidal Cells. *The Journal of Neuroscience*. 〔T1〕
- Guzman (2016). Synaptic mechanisms of pattern completion in the hippocampal CA3 network. *Science*. 〔T1〕
- Gerstner (2014). Memory and attractor dynamics. *Neuronal Dynamics*. 〔T1〕
- Deuker (2014). Human neuroimaging studies on the hippocampal CA3 region – integrating evidence for pattern separation and completion. *Frontiers in Cellular Neuroscience*. 〔T1〕
- Rosay (2013). Cross-talk and transitions between multiple environments in an attractor neural network model of the hippocampus. *BMC Neuroscience*. 〔T1〕

**M3_CTX** (39 entries in bank, 8 representative shown)

- Ye (2026). Context-dependent abstraction of temporal relationships during naturalistic episodic memory. *iScience*. 〔T1〕
- Guardamagna (2025). Direct entorhinal control of CA1 temporal coding. *Nature Communications*. 〔T1〕
- Henke (2022). A virtual reality time reproduction task for rodents. *Frontiers in Behavioral Neuroscience*. 〔T1〕
- Yamamoto (2017). Direct Medial Entorhinal Cortex Input to Hippocampal CA1 Is Crucial for Extended Quiet Awake Replay. *Neuron*. 〔T1〕
- Stachenfeld (2017). The hippocampus as a predictive map. *Nature Neuroscience*. 〔T1〕
- Eichenbaum (2017). On the Integration of Space, Time, and Memory. *Neuron*. 〔T1〕
- Tsukerman (2015). A temporal ratio model of the episodic memory organization in the ECI-networks. *Contemporary Engineering Sciences*. 〔T1〕
- Watrous (2014). The Spectro-Contextual Encoding and Retrieval Theory of Episodic Memory. *Frontiers in Human Neuroscience*. 〔T1〕

**M4_CON** (66 entries in bank, 8 representative shown)

- Widloski (2025). Replay without sharp wave ripples in a spatial memory task. *Nature Communications*. 〔T1〕
- Yu (2025). From Metronomes to Memories: Coordinated Slow Oscillations, Spindles, and Ripples in Sleep-Dependent Memory. *Theoretical and Natural Science*. 〔T1〕
- Spens (2024). A generative model of memory construction and consolidation. *Nature Human Behaviour*. 〔T1〕
- Sun (2023). Organizing memories for generalization in complementary learning systems. *Nature Neuroscience*. 〔T1〕
- Singh (2022). A model of autonomous interactions between hippocampus and neocortex driving sleep-dependent memory consolidation. *Proceedings of the National Academy of Sciences*. 〔T1〕
- Mou (2022). Observational learning promotes hippocampal remote awake replay toward future reward locations. *Neuron*. 〔T1〕
- Wamsley (2022). Offline memory consolidation during waking rest. *Nature Reviews Psychology*. 〔T1〕
- Saxena (2022). Learning in deep neural networks and brains with similarity-weighted interleaved learning. *Proceedings of the National Academy of Sciences*. 〔T1〕

**M5_SEM** (56 entries in bank, 8 representative shown)

- Cai (2026). Sleep Deprivation, Memory Consolidation, and Cognitive Function: A Neuroscience Analysis. *Theoretical and Natural Science*. 〔T1〕
- Aceituno (2023). Learning cortical hierarchies with temporal Hebbian updates. *Frontiers in Computational Neuroscience*. 〔T1〕
- Goto (2022). Synaptic plasticity during systems memory consolidation. *Neuroscience Research*. 〔T1〕
- Gilboa (2021). No consolidation without representation: Correspondence between neural and psychological representations in recent and remote memory. *Neuron*. 〔T1〕
- Gallant (2020). Semantic Representation in the Human Brain under Rich, Naturalistic Conditions. *The Cognitive Neurosciences*. 〔T1〕
- Yamazaki (2019). Revisiting a theory of cerebellar cortex. *Neuroscience Research*. 〔T1〕
- Stern (2018). Memories are stored in synapses. *Science*. 〔T1〕
- Cheng (2017). Consolidation of Episodic Memory: An Epiphenomenon of Semantic Learning. *Studies in Neuroscience, Psychology and Behavioral Economics*. 〔T1〕

**M6_WM** (41 entries in bank, 8 representative shown)

- ZHANG (2026). Theta-gamma phase-amplitude coupling in the prefrontal-hippocampal- medial septal circuit: Mechanisms of cross-regional coordination and working memory regulation. *Advances in Psychological Science*. 〔T1〕
- Diedrich (2024). Boosting working memory in the elderly: driving prefrontal theta–gamma coupling via repeated neuromodulation. *GeroScience*. 〔T1〕
- Newman (2024). Working memory load impairs tacit coordination but not inter-brain EEG synchronization. *Social Cognitive and Affective Neuroscience*. 〔T1〕
- Funahashi (2022). Prefrontal Cortex and Working Memory. *Brain Science*. 〔T1〕
- Funahashi (2022). Working Memory and Prefrontal Functions. *Brain Science*. 〔T1〕
- Tamura (2017). Hippocampal-prefrontal theta-gamma coupling during performance of a spatial working memory task. *Nature Communications*. 〔T1〕
- Scharinger (2017). Comparison of the Working Memory Load in N-Back and Working Memory Span Tasks by Means of EEG Frequency Band Power and P300 Amplitude. *Frontiers in Human Neuroscience*. 〔T1〕
- Donkin (2013). Discrete-slots models of visual working-memory response times. *Psychological Review*. 〔T1〕

**M7_NEU** (43 entries in bank, 8 representative shown)

- Amo (2024). Glutamate inputs send prediction error of reward, but not negative value of aversive stimuli, to dopamine neurons. *Neuron*. 〔T1〕
- Tsetsenis (2023). Dopaminergic regulation of hippocampal plasticity, learning, and memory. *Frontiers in Behavioral Neuroscience*. 〔T1〕
- Farrell (2022). Midbrain dopamine neurons signal phasic and ramping reward prediction error during goal-directed navigation. *Cell Reports*. 〔T1〕
- Tanaka (2019). The cost of obtaining rewards enhances the reward prediction error signal of midbrain dopamine neurons. *Nature Communications*. 〔T1〕
- McGaugh (2018). Emotional arousal regulation of memory consolidation. *Current Opinion in Behavioral Sciences*. 〔T1〕
- Roozendaal (2018). The Amygdala and Emotional Arousal Effects on Object Recognition Memory. *Handbook of Behavioral Neuroscience*. 〔T1〕
- LI (2017). The neurobiological system for the influence of emotional arousal on memory consolidation. *Advances in Psychological Science*. 〔T1〕
- Roozendaal (2016). Importance of amygdala noradrenergic activity and large-scale neural networks in regulating emotional arousal effects on perception and memory. *Behavioral and Brain Sciences*. 〔T1〕

**M8_FOR** (38 entries in bank, 8 representative shown)

- Santangelo (2025). Altered brain activity during active forgetting in highly superior autobiographical memory: Evidence from an item-method directed forgetting. *iScience*. 〔T1〕
- Nagy (2025). Adaptive compression as a unifying framework for episodic and semantic memory. *Nature Reviews Psychology*. 〔T1〕
- Li (2024). Characteristics and neural mechanisms of active forgetting in patients with PTSD. *Theoretical and Natural Science*. 〔T1〕
- Manning (2021). Episodic memory: Mental time travel or a quantum “memory wave” function?. *Psychological Review*. 〔T1〕
- Orederu (2020). The Dynamic Memory Engram Life Cycle: Reactivation, Destabilization, and Reconsolidation. *The Cognitive Neurosciences*. 〔T1〕
- Medina (2018). Neural, Cellular and Molecular Mechanisms of Active Forgetting. *Frontiers in Systems Neuroscience*. 〔T1〕
- Osth (2015). Sources of interference in item and associative recognition memory. *Psychological Review*. 〔T1〕
- Bos (2014). Noradrenergic Blockade of Memory Reconsolidation: A Failure to Reduce Conditioned Fear Responding. *Frontiers in Behavioral Neuroscience*. 〔T1〕

**SYSTEM** (1 entries in bank, 1 representative shown)

- Yanran Li (2017). DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset. *arXiv preprint*. 〔T3〕

**related_work** (21 entries in bank, 8 representative shown)

- Goto (2026). Neuromodulation-inspired gated associative memory networks: Extended memory retrieval and emergent multistability. *Proceedings of the National Academy of Sciences*. 〔T1〕
- Mahendrakar (2026). Consolidation Without Weights: What the Complementary Learning Systems Analogy Licenses in LLM Agent Memory, and Why the Systems That Borrow Its Name Do Not Inherit Its Guarantee. *Zenodo preprint (record 22699102)*. 〔T2〕
- Gariépy (2026). Distributed Engrammics: Gradient-Free Transfer of a Persistent Fast-Weight Associative State Between Agents. *Zenodo preprint (record 20931468)*. 〔T2〕
- Gutiérrez (2024). HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models. *Advances in Neural Information Processing Systems*. 〔T2〕
- Song (2026). Hippo: Training-Free Agent Self-Evolution via Hippocampal Replay. *arXiv preprint*. 〔T3〕
- Hong (2026). Intuition with Evidence: Adaptive Dual Memory for Multimodal Agents. *arXiv preprint*. 〔T3〕
- Fu (2026). Can LLM Agents Organize Their Own Memory?. *arXiv preprint*. 〔T3〕
- Yang (2026). ENGRAM: From Agent Experience to Weights through Verified Consolidation. *arXiv preprint*. 〔T3〕
