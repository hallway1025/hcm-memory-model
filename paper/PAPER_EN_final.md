# Hippocampal–Cortical Complementary Memory (HCM): An Executable Reference Implementation, Mechanism Ablations, and Failure Boundaries

**Haowei Wang** (Independent Researcher · ORCID: 0009-0004-2241-5511 · wanghaowei37@gmail.com)

---

**Abstract.** Complementary learning systems (CLS) theory attributes rapid one-shot memorisation and slow statistical extraction to coordinated hippocampal and neocortical subsystems. Yet when multiple literature-derived memory mechanisms are assembled into one executable loop, it is seldom tested which operators genuinely carry load, which duplicate one another, and which fail to transfer from controlled synthetic streams to real language. We present HCM (Hippocampal–Cortical Complementary Memory), a seed-reproducible, NumPy-only reference implementation that formalises memory as nine computable operators—input/context space, encoder, episodic fast store, semantic slow store, working memory, systems consolidation, retrieval control, forgetting, and neuromodulatory gating—and audits each operator across five synthetic generator families and two real dialogue corpora (154,104 private Chinese messages and 87,170 public English DailyDialog utterances). Four empirical boundaries stand out. First, expansion plus top-k sparsification alone fails to separate high-overlap synthetic inputs (code cosine 0.872, recall 1/30); expectation-bank residual subtraction drives separation (code cosine 0.308, exact recall 25/30), but operates only within a narrow common-mode band and fails to transfer to real dialogue (0/12 configurations show a gain). Reading out the same projection as a sparse code for writing and dense evidence for retrieval extends reliable dropout tolerance from ~45% to 60% (50/50 vs 39/50), whereas multi-step modern Hopfield iteration adds no reliable net benefit. Second, low retrieval inverse temperature (β = 20) triggers contrast collapse as library size and shared candidate structure grow, explaining earlier apparent scale failures that vanish at β = 100 (verified up to a single-seed 10⁶-item operating point, 60/60); however, dense sweeps place empirical knees 5.4–7.6× below worst-case analytic bounds and fixed large β matches calibrated cross-encoder transfer, delimiting a gain-calibration regime rather than a universal logarithmic law. Third, under shared coordinates and capacity pressure, uniform interleaved replay lifts 20-seed old-task retention from 0.00 to 13.85/24 while static-tag prioritised replay (14.80/24) shows no detectable advantage (p = 0.32); forward temporal association does not emerge from content matching alone (≤1%) and requires explicit one-shot replay links with dual readout (200/200 in Chinese, 141/200 in DailyDialog); and retrieval-induced suppression faces an empirical trilemma—inert as a readout multiplier (Δ = −0.007) yet causing collateral winner collapse when moved to storage amplitudes. Fourth, ablation classifies the nine operators as 6 load-bearing, 2 redundant, and 1 inert; on 9,033 Chinese utterances, HCM (48/200) outperforms classical dense Hopfield (2/200) and Kanerva SDM (0/200) while matching character BM25 (50/200) and nearest-neighbour baselines (48–49/200), and its abstention gate behaves as a distribution-shift detector that inverts on homogeneous DailyDialog splits.

**Keywords.** complementary learning systems; pattern separation; modern Hopfield networks; systems consolidation; sharp-wave ripples; continual learning; working memory; metacognition; reproducible benchmarking

---

## 1 Introduction

Any system built for long-term memory faces a fundamental structural tension: **how can one architecture memorise an individual episode after a single exposure while slowly extracting statistical regularities across many episodes without letting the two processes destroy each other?** Complementary learning systems (CLS) theory offers a classic functional answer: the hippocampus rapidly encodes sparse, low-overlap episodic traces, the neocortex slowly extracts shared structure in overlapping distributed representations, and offline replay coordinates knowledge transfer between the two [1] [2] [3]. Over three decades, this framework has explained key phenomena in amnesia, sleep-dependent consolidation, and semanticisation.

When translating CLS and its companion hypotheses—pattern separation, modern attractor retrieval, neuromodulatory write gating, working-memory buffers, retrieval-induced suppression, and metacognitive abstention—into a unified executable model, however, three persistent gaps appear in the literature. First, individual mechanisms are frequently illustrated through conceptual diagrams or isolated toy tasks without specifying how nine coupled operators interact in a single closed loop. Second, empirical evaluations overwhelmingly showcase favourable regimes while rarely testing whether each module is genuinely load-bearing, silently compensated by another operator, or functionally inert. Third, whether mechanisms validated on synthetic Gaussian vectors transfer to natural dialogue corpora—and how they compare against inexpensive lexical and nearest-neighbour baselines—is seldom reported with full negative controls.

To address these gaps, we build HCM (Hippocampal–Cortical Complementary Memory), a self-contained pure-NumPy reference implementation spanning nine explicit operators across twelve modules, and subject every mechanism to falsifiable quantitative auditing over five synthetic generator families and two real dialogue corpora. We do not claim a novel learning rule or single-step retrieval superiority over classical text retrieval algorithms; rather, our goal is to **assemble literature-derived memory mechanisms into one reproducible closed loop and establish, through controlled ablations and external baselines, each mechanism's actual operating regime and failure boundaries**.

Four empirical threads structure the paper. First, we relocate the active mechanism of pattern separation and dissociate dual readout from iterative attractors: expansion plus top-k truncation does not separate strongly overlapping inputs on its own, whereas expectation-bank residual subtraction does—yet only within a narrow synthetic common-mode band that fails to transfer to real dialogue; meanwhile, pairing sparse writing with dense-evidence retrieval meaningfully widens dropout tolerance, while multi-step Hopfield iteration delivers no consistent net gain on single-item lookup. Second, we resolve apparent scale-dependent denoising failures as a low-gain inverse-temperature artifact while showing via dense sweeps and cross-encoder controls that worst-case logarithmic bounds overshoot empirical knees, framing gain scaling as a calibration regime rather than a universal law. Third, we chart the exact boundaries of continual learning, working memory, and active forgetting, isolating the conditions for catastrophic collapse, the failure of static-tag replay prioritisation, and an empirical trilemma governing retrieval-induced suppression in cosine-geometry stores. Fourth, we test temporal chaining, context energy bias, metacognitive abstention, learned character encoders, and external baselines on real Chinese and English dialogue corpora, concluding with a complete nine-operator ablation audit.

---

## 2 Related Work

**Complementary learning systems and pattern separation.** McClelland, McNaughton, and O'Reilly established the fast-sparse versus slow-distributed division of labour [1], Squire and Zola dissociated episodic and semantic substrates in amnesia [4], and Kumaran et al. emphasised replay and generative modelling as dual engines of generalisation [3]. At the circuit level, the dentate gyrus (DG) is widely linked to pattern separation—decorrelating similar inputs relative to CA3 [5]—while CA3 supports pattern completion from partial cues [6]; behavioural and computational surveys appear in [7] [8]. HCM retains this fast–slow split using a column-stored modern Hopfield fast store and a low-rank feedforward slow store with a scalar cascade-plasticity proxy [9] [10], while demonstrating that under strong shared input components, expansion and sparsification cannot lower code cosine without prior subtractive residualisation.

**Associative attractors, sparse memory, and softmax sharpness.** Classical Hebbian Hopfield capacity scales near 0.138N [11], whereas Kanerva's Sparse Distributed Memory (SDM) distributes patterns across high-dimensional binary addresses within a fixed Hamming radius [12]. Modern Hopfield networks introduce exponential interactions and softmax updates with exponential capacity [13]; Ramsauer et al. unified continuous modern Hopfield dynamics with Transformer attention and classified fixed points into global averages, metastable clusters, and single patterns [14], while Bricken and Pehlevan connected attention to SDM [15]. Concerning contrast degradation as candidates accumulate, Veličković et al. showed theoretically that fixed-temperature softmax cannot robustly approximate sharp selection as test-time item counts grow [16], and Ghaffari et al. formalised distractor accumulation as extreme-value interference, proving an Ω(√(log N)) worst-case evidence-margin lower bound [17]. Our scale analysis shares this extreme-value framework with Ghaffari et al. (released in August 2026, predating our scale measurements): they bound worst-case degradation, whereas we report structured-corpus gain ladders, an external model-free replication, and empirical evidence that observed knees fall well below worst-case bounds.

**Systems consolidation, continual learning, and write timing.** Forward and reverse sequence reactivation during hippocampal sharp-wave ripples (SWRs) is central to sleep-dependent consolidation [18] [19] [20] [21], and ripple disruption impairs spatial memory [22]; broader time-course and transformation accounts are reviewed in [23] [24] [25] [26]. In continual learning [27], key mitigations include weight regularisation (EWC [28]) and similarity-weighted interleaved learning [29]. Recent consolidation studies examine selective compression [30], uniform replay scheduling [31], and reinforcement-learning metacontrol [32] [33] (paralleling prioritised experience replay [34]), while timing decisions for encoding and retrieval have been explicitly modelled by Lu, Hasson, and Norman [35] and by Spens and Burgess's error-gated generative memory [36]. Rather than claiming novelty for write gates or replay scheduling, we isolate the redundancy of static write gating and the failure boundary of static-tag replay prioritisation.

**Working memory, metacognition, and active forgetting.** Classic 7±2 [37] and 4±1 [38] capacity estimates are bridged by prefrontal theta–gamma nested oscillation models [39]. Expected-value-of-control theory formalises cognitive control allocation as cost minimisation [40], with neural correlates of metacognition reviewed in [41]. In active forgetting, retrieval-practice paradigms document below-baseline forgetting of competing traces [42] [43], linked to prefrontal active suppression [44] and balanced against homeostatic synaptic scaling [45]. We test all three mechanisms under controlled causal protocols in cosine-geometry stores.

**Engineering memory systems for LLM agents.** Since 2023, a parallel engineering literature has developed external memory layers for LLM agents—virtual-context paging (MemGPT [46]), experience streams with periodic reflection (Generative Agents [47]), fact extraction and CRUD updates (Mem0 [48]), bi-temporal knowledge graphs (Zep [49]), hippocampal-indexing graph retrieval and its continual-learning extension (HippoRAG [50] [51]), and Zettelkasten note evolution (A-MEM [52]), surveyed in [53]. These systems generally operate over frozen pretrained embeddings and target product latency and question-answering benchmarks, leaving low-level dynamical questions—write-gate redundancy, interleaving requirements, suppression trade-offs, and calibrated abstention—largely unablated. The two lines operate at complementary levels of abstraction.

---

## 3 The HCM Reference Architecture

### 3.1 Formal specification

HCM formalises encoding, storage, consolidation, retrieval, and control as a nine-tuple:

    M = ⟨X, Φ, E, S, W, Ψ, Π, Γ, G⟩

comprising input/context space X, encoder Φ, episodic fast store E, semantic slow store S, working-memory buffer W, consolidation operator Ψ, retrieval controller Π, forgetting operator Γ, and neuromodulatory gate G. Figure 1 illustrates the closed-loop data flow, and Table 1 summarises each operator's computational form and biological counterpart (explicit alignments and departures are tabulated in Appendix A).

![Figure 1: The nine operators of HCM and their data flow](figures/fig1_architecture.png)

*Figure 1. Closed-loop architecture and information flow across the nine operators of HCM.*

**Table 1.** Computational entities, biological counterparts, and key references for the nine operators of HCM.

| Operator | Computational entity | Biological counterpart | Key references |
|---|---|---|---|
| Input space X | Content vector + context c + time index τ | Entorhinal grid/border and temporal inputs | [54] [55] |
| Encoder Φ | Expectation-bank residual + expansion + top-k sparsity | Entorhinal cortex II/III → dentate granule cells | [5] [7] |
| Episodic store E | Sparse column store + modern Hopfield iteration | Hippocampal CA3 recurrent collaterals | [11] [13] |
| Semantic store S | Low-rank feedforward net + cascade-plasticity proxy | Neocortical pyramidal cells and semantic hubs | [1] [9] |
| Working memory W | C competitive slots | Prefrontal θ–γ nested oscillations | [39] [37] |
| Consolidation Ψ | Interleaved replay + weighted relearning | Hippocampal sharp-wave ripples and slow waves | [18] [19] |
| Retrieval control Π | Three-way cost-sensitive decision | Prefrontal–hippocampal retrieval control | [40] [41] |
| Forgetting Γ | Importance pruning + retrieval-induced suppression | Prefrontal active suppression and synaptic decay | [44] |
| Write gate G | Four-channel novelty/reward/salience/activation gate | VTA, amygdala, and locus coeruleus | [39] [56] |

### 3.2 Encoder Φ: expectation-bank residual, sparse expansion, and dual readout

The encoder executes three sequential stages designed to decouple common-mode subtraction, sparse storage, and dense cue matching.

**Expectation-bank residual.** Given an input stream x_t, the model maintains a small bank of up to B = 8 templates MU = {μ_1, …, μ_B} (typically 2–3 active), each tracking a stationary stretch via an exponential moving average:

    u_t = unit(x_t − μ_j),    μ_j ← γ μ_j + (1 − γ) x_t   (γ = 0.9; selected template only)

With γ = 0.9, the decay time constant is τ = 1/(1 − γ) = 10 samples (~29 samples for 95% admixture); "slowly varying" is relative to one-shot episodic writing rather than biological seconds-to-minutes timescales. A new template is opened upon a distance jump ||x_t − μ_j|| > 1.5·ν̄ (where ν̄ is the template's error EMA) or a directional shift cos(x_t, μ_j) < 0.3 with ||μ_j|| > 0.3. Using a template bank rather than a single global mean prevents cross-task drift: on a two-task stream (20 items per task, task means separated by 94°), a single mean drifts toward the second task, lowering write–query cosine on the first task from 1.000 to 0.290 (recall 13/20), whereas the bank maintains 20/20 on both tasks at 25% feature dropout.

**Expansion projection and frozen homeostasis.** The residual u_t is expanded ρ-fold through a fixed random orthogonal projection (d_h = ρ·d_x, default ρ = 8), shifted by a frozen homeostatic threshold θ, and truncated to its top-k positive coordinates:

    s_t = W_e u_t + b_e
    h_t = unit(ReLU_topk(s_t − θ, k)),    k = ⌈α d_h⌉,  α = 0.02

Updating θ online invalidates previously written codes by shifting coordinate baselines; θ is therefore fitted once during a developmental pass and frozen (or fixed at θ ≡ 0 in controls without developmental homeostasis).

**Dual readout from a single projection.** Writing commits the k-sparse code h_t to keep storage compact and support overlap small, whereas retrieval reads the un-thresholded dense evidence s_t to preserve sub-threshold signal under cue corruption. Section 5.1 quantifies where these two readouts diverge.

### 3.3 Episodic fast store E and semantic slow store S

**Episodic store E.** Each admitted experience is appended as a column record E ← E ∪ {(h_t, t, g_t, r_t, s_t, c_t, τ_t)} holding the normalised sparse code, timestamp, gate value, external reward, dense evidence, context vector, and time-cell code. Retrieval initialises continuous modern Hopfield dynamics from dense evidence:

    z^(0) = unit(ReLU(s_q)),        a^(0) = softmax_β(M^T z^(0))
    z^(l+1) = unit(M a^(l)),        a^(l+1) = softmax_β(M^T z^(l+1) + e_bias),   l = 0, …, L − 1

where columns of M are normalised stored codes and e_bias = 0 by default (when context guidance is enabled, e_bias = κ·z(b_ctx); Sec. 5.4). Standard small-library settings use β = 20 and L = 3; libraries with N ≥ 4,000 require β ≥ 100 (Sec. 5.2). Three implementation choices strongly govern convergence: initialising from dense evidence rather than sparse codes lifts high-overlap degraded recall from 17/30 to 27/30; re-applying top-k truncation inside the loop induces metastable drift; and annealing upward from low β degrades single-pattern convergence.

**Semantic store S.** The slow store is a two-layer low-rank network f(x) = B tanh(A x) (A ∈ R^(d_z × d_x), B ∈ R^(d_h × d_z), d_z ≪ d_h) trained by per-sample backpropagation modulated by a scalar proxy ω for Benna–Fusi cascade plasticity:

    η_ij = η / (1 + κ ω_ij),    ω_ij ← ω_ij + u_meta · 1[|ΔA_ij| > 0] · (1 − ω_ij)

Numerical stability is maintained by clipping residuals to ±3 and weight updates to ±1, plus synaptic turnover that resets ω_ij to zero whenever ω_ij > 0.9 persists under continued drive.

### 3.4 Control operators and execution loop

Five auxiliary operators close the loop. **Working memory W** holds C competitive slots (default C = 4, following Cowan [38]), blending an incoming code into the nearest slot at rate η_w = 0.35 if cosine exceeds θ_same = 0.90, and otherwise displacing the weakest slot. **Write gate G** combines normalised novelty mismatch ν_t, reward proxy r_t, salience ε_t, and activation a_t = ||h||_1 / √k via g_t = σ(w · [ν_t, r_t, ε_t, a_t] + b) (default w = (2.2, 1.4, 0.6, 0.8), b = −1.2), staying nearly open on novel inputs (mean activation 0.947 under default settings) and closing on repetition. **Consolidation Ψ** samples n_r = 32 episodic traces with probability p_i ∝ recency_i · surprise_i · reward_i (or uniformly in controls), interleaves them at ratio 0.5 with a recent rehearsal buffer, and updates S for 3 mini-epochs. **Retrieval controller Π** maps confidence and top-two margin into RECALL, SEPARATE, or ABSTAIN (default θ_rec = 0.25, δ = 0.06). **Forgetting Γ** provides importance pruning ordered by g·exp(−Δt/τ_f)·(1 + use), readout-level competitor suppression sup ← (1 − ρ_rif)·sup (default ρ_rif = 0.15), semantic plasticity restoration, and disinhibition. Algorithm 1 summarises the full online and offline cycle.

~~~text
Algorithm 1: Online Encoding/Retrieval and Offline Consolidation Loop
Init: orthogonal random W_e; fit and freeze θ (or set θ = 0); MU ← ∅, E ← ∅, random S
for each time step t do
    observe (x_t, c_t, r_t)
    select or allocate expectation template μ_j; update μ_j; compute u_t = unit(x_t − μ_j)
    project s_t ← W_e u_t + b_e and h_t ← unit(ReLU_topk(s_t − θ, k))
    compute four-channel gate g_t; if g_t > 0.5 and not duplicate, append trace to E
    update competitive working-memory buffer W with h_t
    if query q arrives then
        pass q read-only through expectation bank to obtain dense evidence s_q
        run L modern Hopfield steps to obtain distribution a and reconstruction evidence
        route via Π to RECALL (argmax a), SEPARATE (ambiguity), or ABSTAIN
if offline consolidation phase then
    repeat over consolidation cycles: sample n_r episodes, interleave with rehearsal buffer,
    update S, prune E if over budget, decay semantic usage, and disinhibit competitors
~~~

---

## 4 Experimental Design and Evaluation Protocol

### 4.1 Implementation, synthetic generators, and real dialogue corpora

All experiments run on the pure-NumPy reference implementation (`src/hcm/`, 12 modules) with fixed random seeds and no deep-learning dependencies. At the default small scale (L0: d_x = 128, d_h = 1,024, k = 20, d_z = 64), core synthetic suites finish in minutes on a single CPU thread, and the complete 24-step reproduction pipeline runs in ~30–40 minutes. To keep the main text readable, exact script filenames and result JSON paths are indexed by section in Appendix B.

Our evaluation spans synthetic and real-text regimes. Five synthetic generator families (random patterns, controlled overlap pairs, overlap sets, temporal sequences, and two-task clusters) isolate individual mechanisms. In all high-overlap suites, inputs are constructed via a linear mixing weight `share`: drawing a shared vector `shared ~ N(0, I_d)` and item-specific vectors `priv_i ~ N(0, I_d)`, we set `x_i = unit(share · shared + (1 − share) · priv_i)`. Crucially, `share` is a mixing weight rather than a literal pairwise cosine: at `share = 0.90`, realised pairwise input cosine is **0.986 ± 0.004** (range 0.981–0.990), whereas constructing inputs with literal cosine 0.90 lands in a markedly easier regime (near `share ≈ 0.80`).

Real-text transfer is tested on two multi-turn dialogue corpora: (1) six author-exported Chinese WeChat conversations (4 group chats and 2 private chats, 154,104 messages spanning 5.7–11.7 months; strict chronological 80/20 split giving 123,281 training items; sender identities SHA-256 anonymised; raw personal text withheld from public distribution; the two private threads are referred to below as **Private Session A** and **Private Session B**); and (2) the public English multi-turn corpus DailyDialog [57] (CC BY 4.0, 68,994 training and 18,176 test utterances) for cross-lingual, publicly reproducible external verification.

### 4.2 Evaluation forensics: slot-alignment discipline under write gating

Before presenting empirical results, we highlight a methodological finding that proved essential across all real-text experiments. Early evaluations on 2,000 messages from Private Session A repeatedly reported near-zero recall (0/200 to 4/200). Staged diagnostics revealed that the retrieval model itself was functioning properly; the apparent collapse was manufactured entirely by four evaluation-script artifacts:

1. **Index-space misalignment under deduplication**: content deduplication rejected 545 highly repetitive utterances out of 2,000, shifting storage slots relative to input order; scoring scripts that compared returned slot indices directly against input indices marked valid hits as misses. Correct evaluation maps every stored slot back to its original observation index via write timestamps.
2. **Untrained semantic pathway dominating retrieval**: diagnostic settings that set episodic weight to zero routed queries exclusively through an untrained semantic network.
3. **Inverted lookup keys**: auxiliary scripts accidentally queried observation dictionaries using slot indices.
4. **Legacy criteria persisting after corpus re-export**: on identical random-projection runs, legacy index-based criteria still scored 0/200, whereas canonical timestamp-based slot mapping yielded **200/200** (30% character masking) and **197/200** (50% character masking).

This experience establishes a binding evaluation rule for gated memory systems: **every benchmark with active write gating or deduplication must embed exact-cue and slot-alignment self-checks, and apparent negative results must be audited for instrument or calibration artifacts before making mechanistic claims.**

---

## 5 Empirical Findings and Mechanism Boundaries

### 5.1 Pattern separation, dual readout, and the limits of iterative attractors

We begin on the L0 synthetic benchmark (d_x = 128, d_h = 1,024, k = 20, 30 stored items), sweeping mixing weight share ∈ {0, 0.50, 0.75, 0.90} and feature dropout {0%, 20%, 35%} across three retrieval paths: no residual single-step (L = 0), residual single-step (L = 0), and residual plus 3-step modern Hopfield iteration (L = 3) (Figure 2, Table 2).

![Figure 2: Overlap, residual subtraction, and recall](figures/fig2_separation.png)

*Figure 2. Joint effect of input overlap, expectation-bank residual subtraction, and cue dropout on top-1 recall.*

**Table 2.** Top-1 recall out of 30 across overlap weights and feature dropout (triplets = 0% / 20% / 35% dropout).

| Mixing weight `share` | Code cosine (off → on) | Residual off (L = 0) | Residual on (L = 0) | Residual on + Hopfield (L = 3) |
|---|---|---|---|---|
| 0.00 | 0.020 → 0.016 | 30 / 30 / 30 | 30 / 30 / 30 | 30 / 30 / 30 |
| 0.50 | 0.131 → 0.027 | 29 / 28 / 27 | 30 / 30 / 30 | 30 / 30 / 30 |
| 0.75 | 0.581 → 0.084 | 3 / 3 / 2 | 30 / 17 / 6 | 30 / 17 / 4 |
| 0.90 | 0.872 → 0.308 | 1 / 0 / 1 | 25 / 0 / 0 | 20 / 0 / 0 |

The contrast relocates pattern separation cleanly. Once inputs share a strong common component (share ≥ 0.75), eight-fold expansion plus top-20 truncation cannot pull representations apart: at share = 0.90, pairwise code cosine remains 0.872 without residuals and exact recall falls to 1/30; subtracting the expectation-bank residual drops code cosine to 0.308 and restores exact recall to 25/30. Across 12 independent random seeds (Table 3), the main effect is cleanly separated: 1.08 ± 0.16 (95% CI) without residuals versus 24.42 ± 1.61 with residuals at share = 0.90.

**Table 3.** Twelve-seed statistical summary of pattern separation (mean ± 95% CI out of 30).

| Condition | Top-1 recall (mean ± 95% CI) | Mean items written |
|---|---|---|
| share = 0.90, residual off, exact cue | **1.08 ± 0.16** | 23.1 |
| share = 0.90, residual on, exact cue | **24.42 ± 1.61** | 30.0 |
| share = 0.75, residual off, exact cue | 1.25 ± 0.49 | 30.0 |
| share = 0.75, residual on, exact cue | 29.83 ± 0.22 | 30.0 |
| share = 0.75, residual on, 20% dropout | 17.25 ± 1.66 | 30.0 |
| share = 0.75, residual on + Hopfield (L = 3), 20% dropout | 15.33 ± 2.12 | 30.0 |

Fine-grained sensitivity sweeps (Table 4, left) and real-dialogue cross-checks (Table 4, right), however, impose two strict limits on residual separation. On synthetic streams, the positive effect is confined to a narrow band of realised input cosine near **[0.96, 0.99]** (exact recall viable at share 0.85–0.90), collapsing to 0/30 by share = 0.92 and triggering write-deduplication rejection above 0.95; moreover, the no-residual 1/30 conflates code crowding with rejected writes (only 18/30 stored). More decisively, across 12 configurations on 9,033 Chinese utterances—crossing two encoders (random projection R512 and learned S256), three sparsities (α ∈ {0.01, 0.02, 0.04}), and two sizes (4,000 and 9,033)—**disabling residuals matches or outperforms enabling them in all 12 configurations** (mean difference ~2/100 on 30% character-masked queries, while residuals inflate write volume by 21%–40% by loosening deduplication). Because natural conversation lacks a single dominant common-mode vector, subtractive residuals should not be enabled by default on real text.

**Table 4.** Narrow synthetic operating band of residual separation (left, out of 30) and 12-configuration real-dialogue check (right, out of 100 at 30% character masking).

| `share` (input cos) | Off recall / written | On recall / written | Real-text setting (encoder / α) | N = 4,000 (on / off) | N = 9,033 (on / off) |
|---|---|---|---|---|---|
| 0.80 (0.933) | 1 / 30 | 30 / 30 | R512 / 0.01 | 22 / 25 | 22 / 25 |
| 0.85 (0.965) | 1 / 29 | 30 / 30 | R512 / 0.02 | 24 / 25 | 24 / 25 |
| **0.90 (0.986)** | **1 / 18** | **25 / 30** | R512 / 0.04 | 23 / 25 | 23 / 25 |
| 0.92 (0.991) | 1 / 13 | 0 / 29 | S256 / 0.01 | 21 / 23 | 20 / 23 |
| 0.95 (0.997) | 1 / 6 | 0 / 27 | S256 / 0.02 | 21 / 23 | 20 / 22 |
| 0.98 (1.000) | 1 / 3 | 1 / 18 | S256 / 0.04 | 21 / 22 | 21 / 22 |

Dual readout and iterative attractors diverge sharply in the same benchmark family. On an independent 60-item dropout test (50 queries per level), sparse-code readout scores 50/50, 48/50, **39/50**, and 36/50 at 30%, 45%, 60%, and 70% feature dropout, whereas both single-step dense evidence and dense evidence followed by 3-step Hopfield iteration score identically at 50/50, 49/50, **50/50**, and 44/50. Dense readout thus extends the reliable dropout ceiling from ~45% to 60%, whereas multi-step Hopfield iteration (L = 3) produces no reliable net improvement over single-step dense retrieval across Table 2, Table 3 (15.33 vs 17.25), or the dropout sweep.

### 5.2 Retrieval gain calibration, scale stress tests, and analytic bounds

As library size N grows, an under-scaled inverse temperature β creates misleading negative results. Sweeping N from 30 to 16,000 at L0 with baseline β = 20 and θ ≡ 0 (Figure 3) preserves 20/20 exact recall throughout, yet 25% dropout recall drops sharply at N = 8,000 and 16,000 (from 19/20 to 8/20 without residuals, and from 15/20 to 3/20 with residuals). An 8-seed sweep on unstructured random items widens the gap: at N = 4,000 / 8,000 / 16,000, 25% dropout recall falls as 0.997 / 0.938 / 0.569 without residuals versus 0.975 / 0.822 / 0.291 with residuals (exact recall with residuals dipping to 0.972), and an L1 pilot (N = 2×10⁴, d_h = 4,096) at β = 20 drops to 8–12/40 without residuals and 1–2/40 with residuals.

![Figure 3: Capacity sweep under baseline β = 20](figures/fig3_capacity.png)

*Figure 3. Contrast collapse on degraded queries as library size grows under baseline β = 20.*

Channel-by-channel diagnostics eliminated context noise, gating, initialisation, and suppression, proving that both "residual harm with scale" and L1 denoising collapse were **purely artifacts of setting β = 20**. Raising only the inverse temperature to **β = 100** under the identical 8-seed L0 protocol restored both arms to **1.000 ± 0.000** across exact and 25% dropout cues at N ∈ {4,000, 8,000, 16,000}, while the script's paired β = 20 baseline control reproduced the original drop (0.900 vs 0.775 at N = 8,000; 0.575 vs 0.275 at N = 16,000). On the full L1 pipeline (N = 2×10⁴, 4 seeds), β = 20 fell across 10%/25%/35% dropout as 39/8/0, whereas β ∈ {100, 500, 2500} held **40/40/40** with zero abstention (measured true-vs-top-competitor score gap at 25% dropout: mean 0.435, 10th percentile 0.372). Our hypergeometric false-alarm analysis (Appendix E) explains why: random false alarms do not approach half self-match until N* ≈ 1.3×10¹¹ (d_h = 1,024) or 3.2×10¹⁶ (d_h = 4,096); the failure was simply insufficient softmax sharpness to amplify a finite score gap over tens of thousands of candidates.

Table 5 summarises engineering scale tests from L0 to L3. At N = 2×10⁵ (seed 0, β = 100), the sparse inverted-index fastpath matches the reference implementation item-by-item (zero hard mismatches, max evidence discrepancy 2.1×10⁻⁷, zero abstention, ~0.60 s/item write, 52.7 GB peak RAM; see Appendix D for ~10× memory compression benchmarks). Scaling to **N = 10⁶** (single seed, fixed β = 100, sampled write/deduplication audit every 1,000 items with 0 anomalies in 1,000 checks) achieved **60/60** in both residual arms at 0% and 25% dropout (zero abstention, 3.75 GB CSR index, 75.2 GB peak RAM, 158.8–178.8 s/query). Full-system memory accounting for design tier L3 (N = 2×10⁷, d_h = 65,536, k = 1,311) shows that while sparse storage trims M from 5.24 TB to **~210 GB**, the dense evidence matrix D (~51% non-zero) still occupies ~5.24 TB in fp32 and prototypes P ~655 GB (~6.1 TB total, or ~3.5 TB with fp16 D and externalised P), making sparse M necessary but not the sole bottleneck.

**Table 5.** Scale protocol tiers L0–L3 and current execution status.

| Tier | d_x | d_h | k | Episodic size N | Semantic d_z | Execution status and key metrics |
|---|---|---|---|---|---|---|
| L0 | 128 | 1,024 | 20 | 2×10³–1.6×10⁴ | 64 | Executed (laptop CPU, 100% at β = 100) |
| L1 | 512 | 4,096 | 82 | 2×10⁴ | 256 | Executed (4 seeds, 40/40 at β = 100; 448–453 s write, 2.5 s/query) |
| L2 | 2,048 | 16,384 | 328 | 2×10⁵–10⁶ | 1,024 | Executed at fixed β = 100 (10⁶ both arms 60/60, sampled write audit) |
| L3 | 8,192 | 65,536 | 1,311 | 2×10⁷ | 4,096 | Design and memory-accounting protocol (not executed) |

While low-β collapse itself replicates reliably—both in a zero-HCM clustered soft-retrieval model (Appendix F: 16-cluster shared-centroid keys drop from 73.5% to 0%–4% at β = 2, whereas iid Gaussian keys stay near 100%) and across two encoders on 9,033 Chinese utterances (both R512 and S256 give zero hits at β ≤ 10, transition near β ≈ 20, and plateau at 22–25/100 for β ≥ 50)—**three controlled counter-findings rule out claiming a universal, exact log N scaling law**:

1. **Empirical knees sit far below worst-case analytic bounds.** Across a 30-cell synthetic staircase (5 overlaps × 2 sizes: 2,000 and 20,000 × 3 seeds), pooled Spearman correlation between overlap and minimal optimal β* is ρ = 0.838 (0.901 at 2,000; 0.891 at 20,000), narrowly below 0.90, with β ∈ [200, 2500] reaching 1,193/1,200 across all 30 cells (1,194/1,200 for direct raw cosine on retained inputs). A dense ×√2 sweep at o = 0.2, N = 2,000 locates true knees at 20 / 28.3 / 28.3, giving knee·gap = 1.00–1.41 versus ln N = 7.60—5.4–7.6× below the worst-case lower bound (analysed in Appendix G).
2. **Fixed large β matches calibrated cross-encoder transfer.** Across 11 incremental checkpoints up to 9.5×10⁴ items (3 seeds) on a shared training corpus, transferring β* ∈ [100, 500] from a character encoder to a learned semantic encoder achieves a **0.9964** ratio to grid-optimal performance (1,669/2,112 vs 1,675/2,112)—yet an uncalibrated fixed **β = 2500** attains the exact same 1,675/2,112 grid optimum across all 33 cells.
3. **The 10⁶ test is a single operating point.** Because N = 10⁶ uses one seed and a fixed β = 100 without sweeping β, it verifies engineering feasibility rather than a β*(10⁶) curve.

Accordingly, we bound this finding conservatively as a **shared-structure gain-calibration regime**: practitioners must avoid the low-β collapse cliff, without inferring an exact universal logarithmic law.

### 5.3 Continual learning, working memory, and the active-forgetting trilemma

To test systems consolidation in S (d_z = 64), we train sequentially on two four-class tasks (12 noisy samples per class, noise 0.35, 24 held-out items per task) for 12 cycles while strictly equalising total updates per cycle to 48 across all strategies over 20 independent seeds (Figure 4, Table 6).

![Figure 4: Interleaved replay and continual learning](figures/fig4_replay.png)

*Figure 4. Old- and new-task retention across continual-learning strategies under shared coordinates and capacity pressure.*

**Table 6.** Twenty-seed continual-learning accuracy out of 24 (left, 48 updates/cycle in every arm) and constrained-buffer comparison (right).

| Strategy | Task A (old, /24) | Task B (new, /24) | Buffer size | Uniform (A / B) | Priority (A / B) |
|---|---|---|---|---|---|
| Blocked (no replay) | **0.00 ± 0.00** | 21.90 ± 1.02 | 6 | 6 / 19 | 3 / 11 |
| Uniform interleaved replay | **13.85 ± 2.66** | 19.40 ± 1.82 | 12 | 5 / 20 | 3 / 11 |
| Static-tag prioritised replay | **14.80 ± 3.96** | 18.75 ± 2.69 | 24 | 6 / 14 | 8 / 12 |

Three clear conclusions emerge. First, interleaving is indispensable under coordinate contention and capacity pressure: blocked training drives old-task retention to 0.00 ± 0.00 across all 20 seeds (its higher Task B score simply reflects dedicating all 48 updates to B), whereas uniform interleaving retains 13.85 ± 2.66. Second, weighting replay by static write-time tags (recency × surprise) yields no detectable gain over uniform interleaving: the paired difference uniform − priority is −0.95 ± 3.98 (200,000 sign-flip permutations, p = 0.32, Cohen d_z = −0.24; achieving 80% power would require ~140 seeds), and priority trails uniform in tight 6- and 12-item buffers (an early 3-seed draft inadvertently ran identical sampling in both arms with unequal update budgets; Table 6 corrects both issues). Third, catastrophic forgetting is conditional rather than automatic: with 200 random orthogonal items per task (d_z = 64), blocked training drops old retention only mildly from 56 to 43 (priority drops it to 36), and mapping identical cues to two near-orthogonal target codebooks (d_z = 256, cross-cosine 0.02–0.07) suffers zero collapse (20/20 before and after). Catastrophic forgetting in this model therefore requires **shared target coordinates coupled with capacity pressure**.

Working-memory slot sweeps (Figure 5, left) show that presenting 8 sequential items across C ∈ {1, 2, 3, 4, 5, 6, 8} yields mean retentions of 1.00, 2.00, 2.67, 3.67, 4.83, 5.17, and 7.33, closely tracking min(C, 8); standalone operator tests (C ∈ {2, 4, 8, 16}, 3 seeds) confirm retention of the most recent C items. This elbow is directly enforced by the structural parameter C rather than emerging from dynamics and does not independently test biological capacity limits.

![Figure 5: Working-memory capacity and synthetic risk-coverage curve](figures/fig5_wm_confidence.png)

*Figure 5. Left: working-memory retention tracks slot limit C. Right: risk–coverage curve on heterogeneous synthetic probes.*

To audit active forgetting, we adapt the retrieval-practice paradigm [42] [43] at N = 2,000 across Private Session B and synthetic overlaps 0.3 / 0.6 / 0.9 (96 runs across 12 seeds), testing readout-level multipliers and storage-amplitude decay in two pre-registered stages (Table 7).

**Table 7.** Two-stage pre-registered causal audit of retrieval-induced suppression (Private Session B, N = 2,000, 12 seeds).

| Suppression level and setting | Measured outcome | Control / interval | Verdict |
|---|---|---|---|
| **Readout multiplier** (ρ = 0.15, top-5 competitors) | Observed deficit −0.157; off placebo −0.150; **paired causal Δ = −0.007** | 95% CI [−0.050, +0.037] (includes 0); reversibility 1.000 | No causal forgetting |
| **Storage amplitude** (ρ = 0.15, winners exempt) | Below-baseline forgetting deficit **0.158 ± 0.096** | 95% CI [0.107, 0.210] (excludes 0) | Forgetting emerges |
| **Storage amplitude** (ρ = 0.30, exempt collateral) | Practised-winner collapse **0.157 ± 0.039** | 95% CI [0.137, 0.178] | Collateral collapse |
| **Storage amplitude** (dose curve ρ = 0.15 / 0.30 / 0.50) | Deficit 0.158 → 0.290 → 0.705; winners 0.880 → 0.800 → 0.723 → 0.450 | Full inverse restoration 0.880 (gap 0.000); hub share 0.085–0.102 < 0.180 | Empirical trilemma |

Together, these two stages reveal an **empirical trilemma** for active forgetting in cosine-geometry stores: (1) readout multipliers are cleanly reversible yet produce zero causal forgetting under high-β forced selection (Δ = −0.007 on Private Session B; ceiling at synthetic overlap 0.3/0.6 and Δ = −0.023 spanning zero at 0.9; negative observational deficits reflect baseline memorability of strong competitors); (2) storage-amplitude decay yields real below-baseline forgetting (0.158), but its ratio of global collateral damage to selective forgetting worsens monotonically with dose (0.38 → 0.46 → 0.62), and any post-decay renormalisation erases the effect completely (geometrically isomorphic to homeostatic synaptic scaling [45]); and (3) modifying code directions reduces to permanent deletion. Exact inverse-amplitude restoration (gap 0.000) confirms that the damage is 100% amplitude-driven.

### 5.4 Temporal chaining, context energy bias, and metacognitive calibration

**Temporal association vacuum and one-shot replay links.** Sampling 200 cross-speaker temporally adjacent message pairs (gap ≤ 30 s) from Private Session B (9,033 training items, 7,340 stored, corpus-fit PPMI-SVD), pure content completion yields 200/200 self-recall but only 1/200 (0.5%) forward `next@5` (random control 0/200, median successor rank 2,666) across β ∈ {100, 500} and 0%/30% masking; on 200 adjacent turns in public English DailyDialog, link-free `next@5` is likewise 1–2/200. **Forward temporal recall does not emerge from content similarity.** Strengthening directed replay links once during offline replay (W[s_j, s_i] ← W[s_j, s_i] + 1) and separating current readout a_1 from successor readout a_2 = softmax(β·(scores + w·W·a_1)) (Table 8) preserves 200/200 self-recall without interference while lifting `next@1` to **200/200** at w = 1.0, following the parameter-free flip threshold w* ≈ self_score − cos(h_j, h_i) (where 30% masking lowers self-match so w = 0.5 already flips 115/200). Transferred untouched to DailyDialog, the same mechanism raises `next@5` to **141/200 (70.5%, Δ = +0.695, 200,000-permutation p = 0; 96/200 at 30% masking)**. This is an explicit transition-readout interface rather than link-free emergence; branching and missing-link stress tests remain open.

**Table 8.** Dose–response of one-shot replay links with dual readout on Private Session B (out of 200).

| Link gain w | Masking | Self recall `self@1` | Successor `next@1` | Successor `next@5` | Joint (self & next) |
|---|---|---|---|---|---|
| 0.0 | 0% / 30% | 200 / 200 | 0 / 0 | 3 / 1 | 0 / 0 |
| 0.5 | 0% / 30% | 200 / 200 | 0 / 115 | 194 / 198 | 0 / 115 |
| 1.0 | 0% / 30% | 200 / 200 | **200 / 200** | **200 / 200** | **200 / 200** |
| 2.0 | 0% / 30% | 200 / 200 | 200 / 200 | 200 / 200 | 200 / 200 |

**Event-identity decoupling and context energy bias.** Within the first 3,000 messages of Private Session A, the repeated utterance "OK" appears 155 times with pairwise content cosine 1.0, causing default deduplication to collapse all occurrences into one trace. Storing 40 occurrences without deduplication (chance 2.5%), uncued retrieval scores 0/40 (all routed to SEPARATE), exact context recovers 40/40, time-cell cues 38/40, 3-turn truncated EMA cues 6/40, and swapped-neighbour context 0/40 (100% hitting the cued neighbour). Decoupling **reusable content codes from append-only event records** (recording timestamp, sender, and session pointers) resolves duplicate-event collapse cleanly, recovering 100/100 duplicate pairs and 20/20 triplets in their target time windows (vs 0/100 under deduplication). Across 200 cross-era content-neighbour pairs in Private Session A (8,844 items), injecting context into pre-retrieval evidence scores 0/135 for era anchoring even at gain 32 because iterative content dynamics wash out pre-bias; injecting per-iteration **energy bias** e_bias = κ·z(b_ctx) activates the channel within κ ∈ [0.03, 0.08] at β = 100. Fine-grid calibration (51 dev probes, 93 test probes × 3 seeds) shows that single-slow-scale context (γ = 0.95, κ = 0.05) reaches test era anchoring of 0.806 / 0.806 / 0.774 with content protection ≥ 0.946, whereas multi-timescale context (τ ∈ {1, 10, 100, 1000}) amplifies cross-era score variance, dropping content protection to 0.353 at κ = 0.05 and yielding only 0.247 / 0.194 / 0.183 era anchoring at its sole admissible point κ* = 0.03 (~59 pp worse).

**Metacognitive abstention: calibration gains and homogeneous-corpus inversion.** On heterogeneous synthetic probes (60 in-store + 60 novel, 35% dropout; Figure 5, right), lowering coverage from 1.000 to 0.500 reduces error monotonically from 0.500 to 0.000 (risk 0.322 at coverage 0.738; 0.024 at 0.512). Signal decomposition reveals that the blended score m_1 is uninformative (correlation −0.0697, AUC = 0.458), whereas attractor reconstruction match `raw_evidence` carries the signal (correlation 0.9745, synthetic AUC = 1.000, in-store mean 0.809 vs novel 0.412, d′ = 7.12).

On real Chinese dialogue (Private Session B, 550 probes: 150 clean, 150 30%-masked, 150 out-of-store, 100 paraphrases; stratified 275/275 dev/eval split), however, raw evidence is severely overconfident (uncalibrated ECE = 0.283), and single-feature logistic calibration reaches eval AUC = 0.8713, ECE = 0.0633 (hard subset AUC = 0.883), showing that synthetic AUC = 1.000 reflected an unrealistically wide distribution gap. Adding 5×15% perturbation statistics worsens ECE to 0.1149 (AUC = 0.8754), whereas adding parameter-free **top-5 code coherence** (mean pairwise cosine among top-5 activated codes) raises eval AUC to **0.9140** and lowers ECE to **0.0509** (Brier 0.117). At an explicit cost operating point (error cost 1.0, abstention cost 0.25), the calibrated threshold 0.768 reduces expected eval cost by 55% from 0.408 (coverage 0.909, risk 0.424) to 0.182 (coverage 0.418, risk 0.087, ECE = 0.047), though it fails a stricter pointwise non-inferiority check across the full coverage grid (strong risk reduction for coverage ≤ 0.4, e.g., 0.200 → 0.0625 at coverage 0.2, but up to +0.043 degradation at coverages 0.5–0.7 and 0.9). Crucially, on public English DailyDialog (100 degraded in-store probes vs 100 unseen same-source test turns), Mann–Whitney AUC for `raw_evidence` inverts to **0.335** on the learned encoder (in-store mean 0.857 < out-of-store 0.894) and **0.063** on R512 (0.768 vs 0.933); top-two margin at N = 8,000 likewise stays near chance (AUC 0.408 at 30% masking, p = 0.999; 0.541 at 50%, p = 0.132). The abstention gate therefore functions as a **distribution-shift detector rather than an in-store membership test** and fails on homogeneous splits.

### 5.5 Real-text retrieval, learned character encoders, and external baselines

Under canonical slot alignment on 2,000 messages from Private Session A (200 probes with < 0.5 character overlap to the store), random projection R512 achieves **200/200** at 30% character masking and **197/200** at 50% (identical with semantic blending), while a corpus-fit SVD-256 encoder scores 199/200 and 181/200. Scaling to the full **92,760-item** store lowers 30% masked recall to **129/200** (156/200 unmasked). On public English DailyDialog (N ∈ {2,000, 8,000, 20,000}, 100 probes at 30% masking), English's 99-character alphabet induces heavy surface overlap, yielding 3 / 14 / 27 hits for the learned encoder and 3 / 11 / 20 for R512 (50% masking: 3/12/24 vs 2/9/17).

Testing whether learned representations overcome frozen random projections, we fit a character co-occurrence PPMI + truncated SVD encoder (r = 256) on all 123,281 Chinese training messages and observe a sharp dissociation between **representation-level semantics and retrieval accuracy**. Fitting on only 2,000 items yields no synonym gain over random projections (0.3598 vs 0.3568, n = 12, t = 0.08) and exposes zero-support dead rows for emoji-only messages (resolved via deterministic unit-vector fallback). Full-corpus fitting does separate synonym pairs (0.4656 vs 0.3568, t = 2.26) and zero-character-overlap pairs (0.0952 vs 0.0439, t = 2.78); yet across 300 paraphrase queries × 3 seeds, although target cosine rises +0.206 (t = 28.3, p ≈ 10⁻⁸⁶; 0.703 vs 0.497), 83% is common-mode inflation across all candidates, leaving a net margin gain of just +0.035 (vs per-query SD 0.38), exact-hit Δ = −0.01 (p = 0.648), and 11–27 pp worse degradation robustness (post-write code cosine 0.094 vs 0.027). On 100 paraphrase queries, character bigrams (hit@1 38 / hit@5 50), trigrams (32/40), and lightweight BM25 (41/54) match both HCM arms (hit@1 41–43), losing only on zero-character-overlap pairs.

Table 9 compares HCM directly against both classical associative memories (dense Hebbian Hopfield [11] and Kanerva SDM [12]) and inexpensive modern retrieval baselines (character 1-gram/2-gram BM25, TF-IDF kNN, and S256 vector kNN) on identical Private Session B data (N = 9,033, S256 encoding, 200 degraded probes).

**Table 9.** External baseline comparison on N = 9,033 real Chinese utterances (out of 200).

| Model / baseline | Items stored | 30% masking | 50% masking | Exact self@1 | Forward `next@5` |
|---|---|---|---|---|---|
| Dense Hebbian Hopfield | 9,033 | 2/200 (1.0%) | 2/200 (1.0%) | 0/200 | 0/200 |
| Kanerva SDM (initial r = 146 / fixed r = 109) | 9,033 | 0/200 (0.0%) | 0/200 (0.0%) | 0/200 | 0/200 |
| Character 1-gram BM25 | 9,033 | **50/200 (25.0%)** | **50/200 (25.0%)** | — | — |
| Character 2-gram BM25 | 9,033 | 47/200 (23.5%) | 33/200 (16.5%) | — | — |
| TF-IDF nearest neighbour (kNN) | 9,033 | 49/200 (24.5%) | 46/200 (23.0%) | — | — |
| S256 vector nearest neighbour (kNN) | 9,033 | 48/200 (24.0%) | 43/200 (21.5%) | — | — |
| **HCM reference implementation** | 7,340 | 48/200 (24.0%) | 45/200 (22.5%) | 175/175 | 2/175 |

Two sobering conclusions follow. First, HCM strongly outperforms classical dense associative memories: 256-d Hebbian Hopfield saturates near ~35 items and collapses completely at N = 9,033; we also explicitly disclose that an initial SDM run used an overly wide radius r = 146 (98.97% random-address activation), and correcting to Kanerva's r = 109 (~1.03% activation) still yields 0/200 across all scale tiers from N = 8,656 to 92,760. Second, **HCM offers no single-step retrieval accuracy advantage over cheap lexical or nearest-neighbour baselines**: character 1-gram BM25 (50/200), TF-IDF kNN (49/200), and S256 kNN (48/200) match or slightly edge out HCM (48/200), remaining flat at 22%–24.5% across N = 8,656 → 92,760 (slope −0.007 to −0.017 per decade).

### 5.6 Nine-subsystem ablation audit and summary of negative findings

Evaluating each operator across four shared metrics (separation, denoising, continual learning, working memory) and dedicated subsystem readouts produces the nine-operator audit in Table 10: **6 Load-bearing, 2 Redundant, and 1 Inert**.

**Table 10.** Nine-operator ablation audit (6 Load-bearing, 2 Redundant, 1 Inert).

| Operator | Mechanism | Verdict | Primary quantitative evidence |
|---|---|---|---|
| Encoder Φ | Expectation residual + sparse expansion | Load-bearing | Synthetic high overlap drops 20/30 → 1/30 without residual; 0/30 without sparsity (does not transfer to real text) |
| Episodic store E | One-shot writing + episodic retrieval | Load-bearing | Setting capacity = 1 drops 20/30 → 0/30 (iteration itself gives no reliable net gain) |
| Explicit context bias | Additive context weight | **Redundant** | Strict context test A 8/8, B 7/7 unchanged at κ = 0; implicitly handled by expectation templates |
| Consolidation Ψ | Interleaved replay | Load-bearing | Old task drops 13.85/24 → 0.00/24 without interleaving (20 seeds) |
| Semantic store S | Low-rank slow learning | Load-bearing | Freezing S after A yields old 13/24, new 8/24 vs unfrozen old 15/24, new 23/24 |
| Working memory W | Competitive slot buffer | Load-bearing | Setting C = 1 lowers retention 3.75 → 1.00 (parametric limit, not emergent) |
| Write gate G | Four-channel neuromodulatory gate | **Redundant** | Fully redundant with deduplication θ_dup (5-seed 2×2 writes 1/1/1/10); reward selectivity 0.05 < 0.15 |
| Forgetting Γ | Retrieval suppression & pruning | **Inert** | Readout suppression unchanged top-1 (20 → 20) and zero causal forgetting; 4 pruning rules do not beat random (N = 180 → 60, 5 seeds) |
| Retrieval control Π | Metacognitive abstention | Load-bearing (conditional) | Synthetic risk-adjusted score 27.3 → 0.0 (at c_abst = 0.3); inverts on homogeneous splits |

To keep falsified routes visible alongside positive findings, ten confirmed negative results are summarised here: (1) expansion plus top-k truncation alone does not reduce high-overlap code cosine; (2) reconstruction-trained sparse autoencoders worsen code cosine from 0.883 to 1.000 by preserving shared components; (3) whitening degenerates to near-identity under singular high-overlap covariances (eigenvalues ~10⁻³); (4) online competitive learning / k-means collapses onto a single 8-unit subset at k = 8 (cosine 1.000); (5) online homeostatic thresholds create a short-code illusion (cosine 0.226 while using only 49/1,024 units); (6) static-tag prioritised replay fails to beat uniform replay (p = 0.32); (7) extreme overlap (share ≥ 0.90) fails completely at ≥ 20% dropout; (8) expectation residuals do not transfer to real dialogue (0/12 configurations show a gain); (9) readout-level retrieval-induced suppression produces zero below-baseline forgetting (Δ = −0.007); and (10) storage-amplitude suppression cannot achieve selective forgetting without collateral collapse of practised winners.

---

## 6 Discussion, Limitations, and Reproducibility

### 6.1 Four mechanistic lessons

Placing positive and negative findings side by side yields four lessons that generalise beyond our specific implementation. First, **pattern separation relies on subtractive common-mode removal rather than expansion alone**. While dentate expansion is often treated as synonymous with separation [5] [7] [8], order-preserving sparsification merely shortens supports without decorrelating strong shared components; conversely, natural dialogue lacks a single dominant common-mode vector, making residual subtraction ineffective as a blanket default. Second, **storage encoding and retrieval readout are distinct axes, and iterative attractors require tasks where multi-step dynamics genuinely beat one-step matching**. Decoupling sparse writing from dense retrieval improves dropout resilience, yet multi-step Hopfield iteration neither outperforms single-step dense matching nor beats cheap BM25/kNN on single-item text lookup; establishing strict equal-byte complementarity between fast and slow stores [36] and identifying tasks where iterative dynamics strictly dominate remain central open problems. Third, **replay prioritisation depends on online value estimation rather than static tags**. As consolidation models advance from selective encoding [30] and uniform schedules [31] toward RL-based online metacontrol [32] [33] [34], our 20-seed result delineates the failure boundary of frozen write-time surprise scores, which cannot adapt as the slow store learns. Fourth, **instrument-first forensics and cheap-baseline discipline are non-negotiable**: four slot-misalignment artifacts, a low-β calibration trap, and an overly wide SDM radius would each have produced false scientific claims without systematic controls.

### 6.2 Limitations and honest scope

Six explicit boundaries govern the interpretation of this study: (1) **corpus scope**—real-text experiments cover only personal Chinese chat logs and English DailyDialog, omitting visual embeddings, long documents, and real multi-task continual streams, and neither residual separation, learned-encoder retrieval gains, nor homogeneous abstention transferred from synthetic benchmarks to dialogue; (2) **gain-calibration boundary**—our data establish low-β collapse under shared structure without supporting an exact universal log N law; (3) **no single-step retrieval advantage**—multi-step Hopfield iteration adds no reliable net gain and overall real-text accuracy merely matches character BM25 and kNN; (4) **architectural imbalance and unclosed equal-byte complementarity**—two operators are redundant, one is inert, working memory is hard-coded, the slow store is a two-layer low-rank net rather than a deep backbone, and strict equal-byte complementarity against the strongest single-buffer baselines plus branching-chain stress tests remain open; (5) **write complexity and scale**—default linear deduplication makes writes O(N²), the inverted-index fastpath remains opt-in, and tier L3 is a resource-accounting protocol rather than an executed run; and (6) **no independent third-party human reproduction**—all code, experiments, and verification guards were developed within an author-directed automated workflow and represent engineering QA rather than independent peer review.

### 6.3 Reproducibility and AI-assisted research disclosure

**Code and automated verification.** The complete reference implementation (`src/hcm/`, 12 modules), benchmark suite (`bench/`), raw JSON logs (`results/`), 448 offline-cached bibliography entries (`refs/`), and verification tools are publicly archived. Default L0 hyperparameters are ρ = 8, α ≈ 0.0195 (k = 20), β = 20 (raise to β ≥ 100 for N ≥ 4,000), L = 3, C = 4, η_w = 0.35, θ_same = 0.90, κ = 8.0, u_meta = 0.02, n_r = 32, epochs = 3, interleave = 0.5, θ_rec = 0.25, δ = 0.06, and ρ_rif = 0.15 (rationales in `docs/MODEL.md`). In an isolated Python 3.11+ environment (tested on 3.14.0) with `repro/requirements.txt`, `python bench/reproduce_all.py` executes the 24-step benchmark and document pipeline, and `python repro/run_guards.py` runs four offline verification guards (numeric traceability, six-channel cached citation audit, 57-entry bidirectional citation closure, and SHA-256 manifest verification). All 448 bibliography entries were retrieved programmatically via Crossref, PubMed, Europe PMC, OpenAlex, and arXiv APIs with zero manually typed DOIs.

**AI-assisted research disclosure.** Under the human author's continuous direction, LLM-based coding and research agents were used to implement reference code, execute benchmarks, and draft and revise the manuscript. The human author determined the research direction, scope, real-corpus anonymisation, and all final scientific boundary decisions, and takes full responsibility for all claims, code, and exposition. AI systems are not listed as authors.

---

## Appendix A: Biological Correspondences and Explicit Departures

| Model component | Biological counterpart | Alignment | Explicit departure |
|---|---|---|---|
| Expectation-bank residual | Sensory adaptation / habituation / feedforward inhibition | Subtractive decorrelation | Max 8 templates; no cortical hierarchy |
| Expansion + top-k sparsity | Dentate gyrus granule cells | ~2% sparsity (α = 0.02) | No granule-cell neurogenesis or maturation |
| Dual readout | Projection to CA3 and CA1 | Decoupled sparse write vs dense retrieval | No CA1 comparator microcircuit |
| Modern Hopfield iteration | CA3 recurrent collaterals | Attractor dynamics | Softmax update is a mathematical idealisation |
| Cascade-plasticity proxy | Synaptic cascade model | Per-coordinate plasticity protection | Scalar ω proxy rather than multi-state cascade |
| Interleaved replay | Hippocampal SWRs and cortical slow waves | Offline interleaved reactivation | Event-level random sampling, not millisecond spikes |
| Three-way retrieval control | Prefrontal–hippocampal control | Abstention as a first-class output | Single confidence scalar and static thresholds |
| Four forgetting operations | Active suppression and synaptic decay | Separates readout modulation from pruning | No molecular plasticity mechanism |

## Appendix B: Reproducibility Script and Result File Index

To keep the main text free of internal script identifiers, each empirical section maps to its benchmark scripts and `results/` JSON outputs below:

- **Sec. 5.1 (Separation and dual readout):** main table `bench/exp1_separation.py` (`exp1_separation.json`); 12-seed statistics `bench/exp10_stats.py` (`exp10_stats.json`); dual readout `bench/exp11_readout.py` (`exp11_readout.json`); narrow-band sensitivity `bench/exp12_generator_sensitivity.py` (`exp12_sensitivity.json`); 12-cell real-dialogue cross-check (`exp29_*.json`).
- **Sec. 5.2 (Gain calibration and scale tests):** capacity edge `bench/exp2c_capacity_edge.py` (`exp2c_capacity_edge.json`); 8-seed residual scale sweep `bench/exp14_resid_harmful.py` (`exp14_resid_harmful.json`); channel diagnosis and L0/L1 β re-audit (`exp19_denoising_diagnosis.json`, `exp20_resid_beta_l1.json`, `exp20b_resid_beta_l0.json`); synthetic staircase and dense sweep `bench/exp_g3_staircase.py` (`g3_staircase_cells.json`, `g3_analysis.json`), `bench/exp_g3br_prime.py` (`g3br_prime.json`); same-corpus cross-encoder transfer (`exp45_analyze.json`); L2 lockstep equivalence and 10⁶ single-operating-point run (`exp52_analyze.json`).
- **Sec. 5.3 (Continual learning, working memory, and forgetting trilemma):** 20-seed priority power `bench/exp15_priority_power.py` (`exp15_priority_power.json`); constrained replay buffers `bench/exp6b_replay_buffer.py` (`exp6b_buffer.json`); ample-capacity/orthogonal controls (`exp4c_capacity_pressure.json`, `exp5_paired.json`); working memory `bench/exp7_wm_capacity.py` (`exp7_wm.json`, `exp58_wm_capacity.json`); two-stage causal suppression audit (`exp34_rif_causal.json`, `exp34b_storage_rif.json`).
- **Sec. 5.4 (Temporal chains, context energy bias, and calibration):** temporal vacuum and replay links (`exp27_*.json`, `exp28_replay_chain.json`, `exp50_*.json`); event-identity decoupling (`exp30a_event_identity.json`); context energy-bias calibration (`exp36d_*.json`); synthetic abstention and signal decomposition (`exp8_meta.json`, `exp13_confidence.json`); real-corpus calibration and DailyDialog inversion (`exp35_calibration.json`, `exp35b_operating_points.json`, `exp51_*.json`).
- **Secs. 5.5–5.6 (Real text, external baselines, and ablations):** end-to-end retrieval and evaluation forensics (`exp22p_*.json`, `exp29_*.json`); external baselines and SDM radius fix (`exp38_baselines.json`, `exp47_fair_retrieval.json`, `exp47b_collapse_baselines_m2.json`); nine-operator ablation ledger (`g4_ledger.json`, `exp41_m7_gate.json`, `exp42_forget_benefit.json`).

## Appendix C: Citation Verification Report

All 448 bibliography records are verified offline from six-channel API caches (Crossref, PubMed E-utilities, Europe PMC, OpenAlex, arXiv API, and book/web cross-checks): 100% resolved, 0 retracted, 0 cited rejects, 0 untiered journals, and **79.5%** T1 + T2 share (T1 = 258, T2 = 98, T3 = 92; full log in `audit/citations-report.md`). Any metadata conflict, retraction, or unmapped citation fails the release gate with a non-zero exit code.

## Appendix D: Engineering Feasibility — Sparse Storage and Inverted Index

Retrieval cost is dominated by M_n^T v (d_h × N) and Hopfield updates M_n a. Because each column stores exactly k = 20 non-zeros, M_n admits a lossless sparse column-pair and CSR inverted-index representation. Equivalence testing over 3 seeds × N ∈ {2,000, 16,000} (300 queries; `results/exp17_sparse_index.json`) shows max absolute discrepancy ≤ 2.2×10⁻⁶ and 100% top-1 identity:

| N | matvec dense / sparse (µs) | Hopfield L = 3 dense / sparse (ms) | RAM dense / sparse (MB) | Compression |
|---|---|---|---|---|
| 2,000 | 137–211 / 162–322 | 31–57 / 27–65 | 8.2 / 0.8 | 10.1× |
| 16,000 | 1,672–1,961 / 3,247–3,984 | 272–315 / 225–391 | 65.5 / 6.4 | 10.2× |

Sparse storage preserves retrieval semantics exactly while compressing M by ~10× (~17× inverted-only), which is indispensable for L2/L3 memory budgets; at N = 16,000 on laptop CPU, dense BLAS streaming remains ~2× faster than random scatter until larger scales, candidate pruning, or GPU CSR kernels take over.

## Appendix E: Theory — Analytic False-Alarm Bound for k-Sparse Codes

Support overlap S_j = |supp(c_j) ∩ supp(h)| between an out-of-store query code h and a random stored code c_j follows S_j ~ Hypergeom(d_h, k, k) (mean k²/d_h), giving uniform-code score S_j/k and maximum false-alarm CDF F_S(x)^N over N independent stored items. Numerical verification (`results/exp18_false_alarm.json`):

| d_h | N | Single-pair KS | Max mean (emp / analytic median) | Max p99 (emp / analytic) |
|---|---|---|---|---|
| 1,024 | 2,000 | 0.0140 | 0.187 / 0.20 | 0.25 / 0.25 |
| 1,024 | 16,000 | 0.0072 | 0.222 / 0.20 | 0.30 / 0.30 |
| 1,024 | 200,000 | 0.0023 | 0.264 / 0.25 | 0.30 / 0.30 |
| 4,096 | 2,000 | 0.0030 | 0.112 / 0.10 | 0.15 / 0.15 |
| 4,096 | 16,000 | 0.0003 | 0.145 / 0.15 | 0.20 / 0.20 |
| 4,096 | 200,000 | 0.0003 | 0.170 / 0.15 | 0.20 / 0.20 |

On the actual orthogonal encoder path, max out-of-store score vs in-store self-match is 0.192 vs 0.998 (margin 0.81) at d_h = 1,024 and 0.120 vs 0.999 (margin 0.88) at d_h = 4,096. By union bound N·P(S ≥ s*) ≪ 1, random false alarms do not reach half self-match (S ≥ 10) until N* ≈ 1.3×10¹¹ (d_h = 1,024) and 3.2×10¹⁶ (d_h = 4,096). In the same extreme-value family, Ghaffari et al. derive an Ω(√(log N)) evidence-margin lower bound for softmax retrieval under accumulating distractors [17]; structured sparse corpora operate well below that worst-case bound (Appendix G).

## Appendix F: Model-Free External Replication of Shared-Structure Low-β Collapse

To rule out HCM-specific artifacts, we test a standalone vanilla soft retriever (a = softmax(β K q), r = unit(a^T K), predicting argmax(K r); `results/exp25_collapse_external.json`) across three key geometries and N ∈ {10³, 10⁴, 10⁵, 10⁶} (50 probes at 10⁶, 200 elsewhere):

| Key geometry | Optimal β*(N) across N | Top-1 accuracy at fixed β = 2 |
|---|---|---|
| iid Gaussian keys (unstructured) | 2, 2, 2, 2 (no collapse) | 98.5%, 100%, 100%, 100% |
| Binary k-sparse atomic codes | 2, 2, 2, 2 (near-immune) | 89.5%, 100%, 88%, 88% |
| 16-cluster shared-centroid keys | **2, 5, 5, 5** | **73.5%, 8.5%, 0%, 4%** |

Unstructured random keys remain immune to low β up to N = 10⁶, whereas shared cluster centroids cause β = 2 recall to collapse from 73.5% to 0%–4% with scale. Because clustered β* rises only from 2 to 5 across three orders of magnitude, the replication supports shared-structure gain sensitivity rather than a tight logarithmic fit.

## Appendix G: Why the Analytic Lower Bound Overshoots the Empirical Staircase and Dense-Sweep Audit

In the synthetic staircase (`results/g3_staircase_cells.json`), the pre-registered worst-case bound β ≥ ln N / gap (152 at N = 2×10³; 198.1 at N = 2×10⁴) prices the hardest probe to beat its nearest competitor at false-alarm rate ≤ 1/N. Empirical β* sits 2–7.6× below this bound across low- and mid-overlap cells (exceeding it only at o = 0.8, N = 2×10³; narrowing to 1.0–2.0× at high overlap and larger N). Three mechanisms explain **why the analytic lower bound overshoots**: (1) **typical vs worst-case competition**—the bound prices adversarial overlap while 40-probe runs are governed by typical star-shaped pools where most distractors lie far from the cue; (2) **dual readout shifts the saturation knee**—sharpening dense evidence reaches ceiling at a **saturation knee** once β exceeds readout noise, well below the full-load capacity bound; and (3) **coarse-grid floor masking**—away from the grid floor, growth tracks the expected direction (at o = 0, a 10× jump in N shifts β* from 20 to 50, **ratio 2.5 vs ln 10** ≈ 2.30; at o = 0.6, from 50 to 100, ratio 2.0), whereas at o = 0.2 (mean 40 → 50, ratio 1.25) and o = 0.4 (50 → 50) grid quantisation masks the shift.

**G-R3b-prime dense sweep (added in v1.4, `results/g3br_prime.json`).** Sweeping 12 β values in ×√2 steps (7.07 → 320) at o = 0.2, N = 2×10³ (3 seeds, 30% dropout, 40 probes) gives a clean negative verdict on the revised survival criterion: true knees sit at 20 / 28.3 / 28.3 (recall 0.0 across all seeds at β = 14.1, jumping to 1.00 / 0.975 / 0.975 at β = 20 and 1.00 across all seeds at β = 28.3, with score margin jumping from 0.386–0.388 to 0.788–0.811). With gap = 1/k = 0.05, **knee·gap = 1.0–1.41 < ln N = 7.60** (5.4–7.6× below the bound). The worst-case bound thus acts solely as an adversarial upper reference rather than predicting empirical knees on structured sparse corpora.

**Cross-check against a real agent memory (Stage 0, descriptive).** For scale context, a single-day snapshot audit of one deployed agent memory store (2026-11-20; `results/stage0_retrieval_crosscheck.json`) found a retrieval pool of 132 entries with a median age of 43 days (89% in the 31–60 day bucket, 0 in 8–30 days); 11,171 recorded retrieval hits covered 44 unique entries (33.3% pool coverage) with a median hit age of 48 days and oldest hit at 76 days (zero hits in 8–30 days), whereas both independently reconstructed underlying entity libraries had a median age of 25 days and oldest entry at 67 days. Concentration of retrieval pressure on older entries aligns directionally with the saturation dynamics above, though as a single-day descriptive snapshot it supports no longitudinal extrapolation.


---

## References

[1] McClelland et al. (1995). Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory. *Psychological Review*. doi:10.1037/0033-295x.102.3.419 PMID:7624455 〔T1〕

[2] Squire (1992). Memory and the hippocampus: A synthesis from findings with rats, monkeys, and humans. *Psychological Review*. doi:10.1037/0033-295x.99.2.195 PMID:1594723 〔T1〕

[3] Kumaran et al. (2016). What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated. *Trends in Cognitive Sciences*. doi:10.1016/j.tics.2016.05.004 PMID:27315762 〔T1〕

[4] Squire (1998). Episodic memory, semantic memory, and amnesia. *Hippocampus*. doi:10.1002/(sici)1098-1063(1998)8:3<205::aid-hipo3>3.0.co;2-i PMID:9662135 〔T2〕

[5] Leutgeb et al. (2007). Pattern Separation in the Dentate Gyrus and CA3 of the Hippocampus. *Science*. doi:10.1126/science.1135801 PMID:17303747 〔T1〕

[6] Neunuebel (2014). CA3 Retrieves Coherent Representations from Degraded Input: Direct Evidence for CA3 Pattern Completion and Dentate Gyrus Pattern Separation. *Neuron*. doi:10.1016/j.neuron.2013.11.017 PMID:24462102 〔T1〕

[7] Yassa (2011). Pattern separation in the hippocampus. *Trends in Neurosciences*. doi:10.1016/j.tins.2011.06.006 PMID:21788086 〔T1〕

[8] Rolls (2013). The mechanisms for pattern completion and pattern separation in the hippocampus. *Frontiers in Systems Neuroscience*. doi:10.3389/fnsys.2013.00074 PMID:24198767 〔T1〕

[9] Fusi et al. (2005). Cascade Models of Synaptically Stored Memories. *Neuron*. doi:10.1016/j.neuron.2005.02.001 PMID:15721245 〔T1〕

[10] Benna (2016). Computational principles of synaptic memory consolidation. *Nature Neuroscience*. doi:10.1038/nn.4401 PMID:27694992 〔T1〕

[11] Hopfield (1982). Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences*. doi:10.1073/pnas.79.8.2554 PMID:6953413 〔T1〕

[12] Pentti Kanerva (1988). Sparse Distributed Memory. *MIT Press*. 〔T3〕

[13] Demircigil (2017). On a Model of Associative Memory with Huge Storage Capacity. *Journal of Statistical Physics*. doi:10.1007/s10955-017-1806-y 〔T2〕

[14] Ramsauer et al. (2020). Hopfield Networks is All You Need. *arXiv preprint*. 〔T3〕

[15] Bricken (2021). Attention Approximates Sparse Distributed Memory. *Advances in Neural Information Processing Systems 34*. 〔T2〕

[16] Veličković et al. (2024). Softmax is not Enough (for Sharp Size Generalisation). *arXiv preprint*. 〔T3〕

[17] Ghaffari et al. (2026). Context Poisoning as Extreme-Value Attention Interference in Long-Context Language Models. *arXiv preprint*. 〔T3〕

[18] Wilson (1994). Reactivation of Hippocampal Ensemble Memories During Sleep. *Science*. doi:10.1126/science.8036517 PMID:8036517 〔T1〕

[19] Buzsáki (2015). Hippocampal sharp wave‐ripple: A cognitive biomarker for episodic memory and planning. *Hippocampus*. doi:10.1002/hipo.22488 PMID:26135716 〔T2〕

[20] Foster (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*. doi:10.1038/nature04587 PMID:16474382 〔T1〕

[21] Diba (2007). Forward and reverse hippocampal place-cell sequences during ripples. *Nature Neuroscience*. doi:10.1038/nn1961 PMID:17828259 〔T1〕

[22] Girardeau et al. (2009). Selective suppression of hippocampal ripples impairs spatial memory. *Nature Neuroscience*. doi:10.1038/nn.2384 PMID:19749750 〔T1〕

[23] Frankland (2005). The organization of recent and remote memories. *Nature Reviews Neuroscience*. doi:10.1038/nrn1607 PMID:15685217 〔T1〕

[24] Klinzing et al. (2019). Mechanisms of systems memory consolidation during sleep. *Nature Neuroscience*. doi:10.1038/s41593-019-0467-3 PMID:31451802 〔T1〕

[25] Winocur (2011). Memory Transformation and Systems Consolidation. *Journal of the International Neuropsychological Society*. doi:10.1017/s1355617711000683 PMID:21729403 〔T2〕

[26] Sekeres et al. (2018). The hippocampus and related neocortical structures in memory transformation. *Neuroscience Letters*. doi:10.1016/j.neulet.2018.05.006 PMID:29733974 〔T1〕

[27] French (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*. doi:10.1016/s1364-6613(99)01294-2 PMID:10322466 〔T1〕

[28] Kirkpatrick (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences*. doi:10.1073/pnas.1611835114 PMID:28292907 〔T1〕

[29] Saxena et al. (2022). Learning in deep neural networks and brains with similarity-weighted interleaved learning. *Proceedings of the National Academy of Sciences*. doi:10.1073/pnas.2115229119 PMID:35759669 〔T1〕

[30] Nagy et al. (2025). Adaptive compression as a unifying framework for episodic and semantic memory. *Nature Reviews Psychology*. doi:10.1038/s44159-025-00458-6 〔T1〕

[31] Sun et al. (2023). Organizing memories for generalization in complementary learning systems. *Nature Neuroscience*. doi:10.1038/s41593-023-01382-9 PMID:37474639 〔T1〕

[32] Spens et al. (2025). Modelling the control of offline processing with reinforcement learning. *Advances in Neural Information Processing Systems 38*. doi:10.52202/085713-4913 〔T2〕

[33] Fountas et al. (2026). Why the Brain Consolidates: Predictive Forgetting for Optimal Generalisation. *arXiv preprint*. 〔T3〕

[34] Schaul et al. (2016). Prioritized Experience Replay. *arXiv preprint*. 〔T3〕

[35] Lu et al. (2022). A neural network model of when to retrieve and encode episodic memories. *eLife*. doi:10.7554/eLife.74445 PMID:35142289 〔T2〕

[36] Spens (2024). A generative model of memory construction and consolidation. *Nature Human Behaviour*. doi:10.1038/s41562-023-01799-z PMID:38242925 〔T1〕

[37] Miller (1956). The magical number seven, plus or minus two: Some limits on our capacity for processing information. *Psychological Review*. doi:10.1037/h0043158 〔T1〕

[38] Cowan (2001). The magical number 4 in short-term memory: A reconsideration of mental storage capacity. *Behavioral and Brain Sciences*. doi:10.1017/s0140525x01003922 PMID:11515286 〔T1〕

[39] Lisman (1995). Storage of 7 ± 2 Short-Term Memories in Oscillatory Subcycles. *Science*. doi:10.1126/science.7878473 PMID:7878473 〔T1〕

[40] Shenhav et al. (2013). The Expected Value of Control: An Integrative Theory of Anterior Cingulate Cortex Function. *Neuron*. doi:10.1016/j.neuron.2013.07.007 PMID:23889930 〔T1〕

[41] Fleming (2012). The neural basis of metacognitive ability. *Philosophical Transactions of the Royal Society B: Biological Sciences*. doi:10.1098/rstb.2011.0417 PMID:22492751 〔T1〕

[42] Anderson et al. (1994). Remembering can cause forgetting: Retrieval dynamics in long-term memory. *Journal of Experimental Psychology: Learning, Memory, and Cognition*. doi:10.1037/0278-7393.20.5.1063 PMID:7931095 〔T2〕

[43] Anderson (2001). Suppressing unwanted memories by executive control. *Nature*. doi:10.1038/35066572 PMID:11268212 〔T1〕

[44] Medina (2018). Neural, Cellular and Molecular Mechanisms of Active Forgetting. *Frontiers in Systems Neuroscience*. doi:10.3389/fnsys.2018.00003 PMID:29467630 〔T1〕

[45] Turrigiano et al. (1998). Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature*. doi:10.1038/36103 PMID:9495341 〔T1〕

[46] Packer et al. (2023). MemGPT: Towards LLMs as Operating Systems. *arXiv preprint*. 〔T3〕

[47] Park et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *arXiv preprint*. 〔T3〕

[48] Chhikara et al. (2025). Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. *arXiv preprint*. 〔T3〕

[49] Rasmussen et al. (2025). Zep: A Temporal Knowledge Graph Architecture for Agent Memory. *arXiv preprint*. 〔T3〕

[50] Gutiérrez et al. (2024). HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models. *Advances in Neural Information Processing Systems*. 〔T2〕

[51] Gutiérrez et al. (2025). From RAG to Memory: Non-Parametric Continual Learning for Large Language Models. *arXiv preprint*. 〔T3〕

[52] Xu et al. (2025). A-MEM: Agentic Memory for LLM Agents. *arXiv preprint*. 〔T3〕

[53] Zhang et al. (2024). A Survey on the Memory Mechanism of Large Language Model based Agents. *arXiv preprint*. 〔T3〕

[54] O'Keefe (1971). The hippocampus as a spatial map. Preliminary evidence from unit activity in the freely-moving rat. *Brain Research*. doi:10.1016/0006-8993(71)90358-1 PMID:5124915 〔T2〕

[55] Hafting (2005). Microstructure of a spatial map in the entorhinal cortex. *Nature*. doi:10.1038/nature03721 PMID:15965463 〔T1〕

[56] McGaugh (2004). THE AMYGDALA MODULATES THE CONSOLIDATION OF MEMORIES OF EMOTIONALLY AROUSING EXPERIENCES. *Annual Review of Neuroscience*. doi:10.1146/annurev.neuro.27.070203.144157 PMID:15217324 〔T1〕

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
