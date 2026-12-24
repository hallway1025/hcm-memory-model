# HCM v1.5 — Release Notes（维护与精修版）

**HCM（Hippocampal–Cortical Complementary Memory）**：一个九算子的计算记忆模型，配固定种子、纯 NumPy 参考实现与系统化消融基准。

---

## v1.5 相对 v1.4 的核心维护与修复

1. **中英文主稿全面精修与同步（`paper/PAPER.md` / `paper/PAPER_EN.md` → `PAPER_final.md` / `PAPER_EN_final.md`）**：
   - 重新定位标题与核心口径：撤回撑不住的「log-N 坍缩律」普遍化表述与摘要中与正文不符的「唯有 HCM 维持 0.8–0.9」表述，按实测边界统一收窄为「可执行参考实现、机制消融与失效边界」。
   - 消除全部历史前后矛盾：修复 §4.2 表 2 与正文数字冲突、删除 §4.4 错位补丁框、更新 §4.7 第 8 条与 §6 第 1 条过时论述、补齐 §4.19 现代词法/向量基线（`exp47`/`exp47b`）与 SDM 半径实现修正说明、补齐 §7 的 `exp52` 百万条单工作点口径与 `exp30a` 事件层修复状态、修正附录 A 稀疏率（~2%）与 §8 模块清单、清除 §7 裸 `\n\n` 与内部工单代号。
   - 英文主稿 `paper/PAPER_EN.md` 已与中文版逐节对齐，同步重建全部 8 份交付产物（中英文 Markdown、DOCX、HTML、PDF）。
2. **构建与导出工具链修复**：
   - 修复 `tools/build_paper.py` 硬编码导致出现双「附录 D」的问题（改为自动顺延编号，现为附录 H），取消 110 字符标题硬截断，并在自动生成的代表性来源列表中过滤无署名勘误与补充材料条目。
   - 优化 `tools/export_html.py` 的引用块与行内代码渲染。
3. **仓库清理与隐私安全加固**：
   - 纳入并保留 v1.4 之后的 4 笔本地匿名化与勘误提交（`9f883b6`、`a8171d1`、`16d512e`、`d0fa731`）。
   - 清理仓库内 60 个一次性运维脚本、远程探针脚本、草稿补丁脚本与临时结果文件（含清除 `audit/_rev_part5.py` 中残留的内网地址）。
   - 将 `bench/b_common.py` 硬编码本机绝对路径改为相对路径自定位；脱敏 `tools/make_plos_manuscript.py` 与 `docs/BIORXIV-SUBMISSION-PACK.md` 中的旧学号邮箱。
4. **四道自动守卫全部刷新通过**：G1 数字溯源（457/457，0 禁用越界词）、G2 引文核验（448 条，T1+T2 = 79.5%）、G3 引用闭合（57/57）、G4 文件校验和（已由 `tools/make_manifest.py` 重建）。

---

## 快速验收命令

```powershell
python tools/build_paper.py
python repro/run_guards.py
```

完整边界说明见 `README.md` 与 `paper/PAPER_final.md` §6。
