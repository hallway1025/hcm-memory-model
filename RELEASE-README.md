# HCM v1.5.0 — Reference Implementation, Mechanism Ablations, and Failure Boundaries

**HCM (Hippocampal–Cortical Complementary Memory)** is a nine-operator computational memory model accompanied by a seed-reproducible, NumPy-only reference implementation (`src/hcm/`) and a systematic ablation benchmark suite (`exp1`–`exp59`).

## Key Changes in v1.5.0

- **Manuscript restructuring and streamlining**: Rewrote `paper/PAPER_EN.md` (and companion `paper/PAPER.md`) into concise journal prose—consolidating 22 chronological subsections into 6 thematic sections, trimming 8 bloated appendices (including the auto-generated uncited bibliography dump and internal tier tags) down to 3 focused technical appendices, removing internal draft history and engineering jargon, and framing retrieval inverse-temperature sensitivity strictly as a gain-calibration regime rather than a universal log-N law.
- **Baseline and figure updates**: Expanded §5.5 with modern lexical and nearest-neighbour baselines (character BM25, TF-IDF kNN, S256 kNN) alongside the Kanerva SDM activation-radius control (`r = 109` vs `r = 146`), clarified the single-operating-point scope of the `N = 10^6` test (§5.2), included event-identity decoupling (§5.4), and updated Figure 1 (ablation verdicts) and Figure 4 (20-seed mean ± SD).
- **Build and typography improvements**: Removed internal tier badges and auto-generated uncited appendix dumps from `tools/build_paper.py`, and upgraded HTML/DOCX/PDF export typography (booktabs tables, displayed equations, clean print margins).
- **Repository cleanup**: Removed 60 obsolete operational/scratch scripts and unused legacy figure files, replaced machine-specific paths with relative paths, completed repository-wide anonymisation checks, and refreshed `audit/SHA256SUMS.txt`.

## Verification Summary (`python repro/run_guards.py` — 4/4 PASS)

- **G1 Claims**: `449/449 PASS` (numeric traceability against `results/*.json`, 0 overclaiming terms)
- **G2 Citations**: `448` offline-verified references (`T1+T2 = 79.5%`, `0` retracted, `gate = PASS`)
- **G3 Closure**: `57/57` in-text references bidirectionally mapped (`unmatched = []`)
- **G4 Manifest**: all tracked deliverables verified against `audit/SHA256SUMS.txt`

## Release Asset

- `HCM_PAPER_EN.pdf` — English manuscript (streamlined journal edition; Chinese companion available in `paper/HCM_PAPER.pdf`)
