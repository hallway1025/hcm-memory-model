# HCM v1.5.0 — Reference Implementation, Mechanism Ablations, and Failure Boundaries

**HCM (Hippocampal–Cortical Complementary Memory)** is a nine-operator computational memory model with a seed-reproducible, NumPy-only reference implementation (`src/hcm/`) and a systematic ablation benchmark suite (`exp1`–`exp59`).

## Key Changes in v1.5.0

- **Manuscript restructuring and CN/EN alignment**: Rewrote and reorganised both `paper/PAPER_EN.md` and `paper/PAPER.md` into cohesive academic journal prose (consolidating 22 chronological subsections into 6 thematic sections, moving raw script identifiers into Appendix B, removing engineering jargon, and framing retrieval inverse-temperature sensitivity strictly as a gain-calibration regime rather than a universal log-N law). Rebuilt all rendered outputs (Markdown, DOCX, booktabs-styled HTML, and clean-footer PDFs).
- **Baseline and experimental reporting updates**: Aligned table and text entries across sections, expanded §5.5 with modern lexical/nearest-neighbour baselines (character BM25, TF-IDF kNN, S256 kNN) and the Kanerva SDM activation-radius correction (`r = 146 -> 109`), clarified the single-operating-point scope of the `N = 10^6` run (§5.2), and incorporated the event-identity decoupling check (§5.4).
- **Build toolchain improvements**: Fixed appendix auto-numbering in `tools/build_paper.py`, removed title truncation in the auto-generated module evidence appendix, filtered errata/unauthored entries from representative lists, and upgraded HTML/DOCX/PDF academic typography (booktabs tables, equation blocks, clean print margins).
- **Repository cleanup and reproducibility hygiene**: Removed 60 obsolete operational/scratch scripts, replaced machine-specific paths with relative path resolution, completed repository-wide anonymisation checks, and refreshed `audit/SHA256SUMS.txt`.

## Verification Summary (`python repro/run_guards.py` — 4/4 PASS)

- **G1 Claims**: `457/457 PASS` (three-way numeric traceability against `results/*.json`, 0 overclaiming terms)
- **G2 Citations**: `448` offline-verified references (`T1+T2 = 79.5%`, `0` retracted, `gate = PASS`)
- **G3 Closure**: `57/57` in-text references bidirectionally mapped (`unmatched = []`)
- **G4 Manifest**: `626/626` tracked deliverables verified against `audit/SHA256SUMS.txt`

## Quick Verification

```bash
python repro/run_guards.py
```

---

## 中文简要说明

v1.5.0 为维护与重构版本：将中英文主稿按学术论文结构全面重构（将原先 22 个零散小节整合为 6 个主题实证小节，将脚本编号统一收归附录 B，去除内部工程口癖，并按实测边界统一收窄了标题与核心口径），补齐了现代词法/向量基线对照（§5.5）、SDM 半径修正说明与百万规模单工作点界定（§5.2），升级了三线表与公式排版，清理了冗余运维脚本并完成全仓脱敏与四道自动守卫复核（G1–G4 全部通过）。完整说明与局限见 `README.md` 及正文 §6。
