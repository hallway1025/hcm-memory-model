# HCM — 海马—皮层互补记忆模型（v1.5 维护版 · 可复现参考实现）

一个九算子的计算记忆模型，配固定种子、纯 NumPy 参考实现（`src/hcm/`，12 个模块）与系统化消融基准套件（`exp1`–`exp59`）。本项目用于检验互补学习系统（CLS）的核心机制在**工程实现中究竟承重、冗余还是失效**——包括全部已确认的否定结果与廉价基线对照。

> **论文与补充材料**：当前中英文精修稿见 [`paper/PAPER_final.md`](paper/PAPER_final.md)（源码 [`paper/PAPER.md`](paper/PAPER.md)）与 [`paper/PAPER_EN_final.md`](paper/PAPER_EN_final.md)（源码 [`paper/PAPER_EN.md`](paper/PAPER_EN.md)），含同步重建的 DOCX / HTML / PDF 产物；历史发布版见 [Zenodo](https://doi.org/10.5281/zenodo.24359580)（概念 DOI）。

## 模型与核心实证边界

HCM 将记忆分解为九个算子：输入/情境空间、编码器、情节快存、语义慢存、工作记忆、系统巩固、检索控制、遗忘、神经调质门控。在五类可控合成生成器与两套真实对话语料（私有中文六会话 154,104 条 + 公开英文 DailyDialog 87,170 条）上的核心实测结论与边界如下：

1. **检索增益敏感性与仪器归因**：低逆温度（β = 20）在库规模扩大与候选共享结构下引发对比度坍缩；此前在 β = 20 下观察到的「残差随规模有害」与 L1 去噪失效均系单一 β 误设伪影，在 β = 100 下消失。同时，密扫显示实测拐点远低于最坏情形解析下界（`knee·gap = 1.0–1.41 < ln N = 7.60`），同语料跨编码器迁移（迁移比 0.9964）中固定高 β = 2500 亦可达到网格最优，且 N = 10⁶ 仅测固定 β = 100 单工作点（60/60，抽样写入审计）——因此限定为**增益标定边界**而非普遍对数律。
2. **单投影双读出与窄带模式分离**：高重叠合成窄带（share 0.85–0.92）上，期望库残差将码余弦从 0.872 降至 0.308（精确召回 1/30 → 25/30），但该增益不迁移到真实对话语料（12/12 格 off ≥ on）。稀疏码写入 + 稠密证据检索将可靠缺失上限从约 45% 推至 60%（50/50 vs 39/50）；现代 Hopfield 多步迭代（L = 3）在单步内容检索中无稳定正收益。
3. **巩固、时序链与遗忘三难**：共享坐标 + 容量压力下，均匀交错回放将旧任务从 0.00/24 恢复至 13.85/24，固定标签优先级回放（14.80/24）无显著优势（20 种子 p = 0.32）。纯内容匹配无可用前向时序联想（next@5 ≤ 1%），一次性回放链接 + 双读出在中文私聊与英文 DailyDialog 上分别将 next@5 提升至 200/200 与 141/200。读出层检索诱发抑制无 below-baseline 遗忘（Δ = −0.007），下沉至存储幅值则伴随练习赢家全局塌缩。
4. **外部基线与九子系统消融**：消融判定为 **6 LOAD-BEARING / 2 REDUNDANT（M3 显式情境偏置、M7 门控与去重冗余）/ 1 INERT（M8 遗忘与剪枝）**。在 9,033 条真实中文语料上，经典稠密 Hopfield（2/200）与 Kanerva SDM（0/200，含半径修正）塌缩，HCM（48/200）与廉价词法/向量基线（字符 BM25 50/200、TF-IDF kNN 49/200、S256 kNN 48/200）持平。

## 快速开始

**前置**：Python 3.11+（实测 3.14.0）。Windows 上若 `python` 指向应用商店占位符，请先安装官方 Python。

```bash
git clone https://github.com/hallway1025/hcm-memory-model
cd hcm-memory-model

# 1) 建隔离环境并安装锁定依赖
python -m venv .venv-repro
.venv-repro/Scripts/pip install -r repro/requirements.txt    # Windows
# source .venv-repro/bin/activate && pip install -r repro/requirements.txt  # Linux/macOS

# 2) 运行四道自动验收守卫（数秒内离线完成）
.venv-repro/Scripts/python repro/run_guards.py

# 3) 从零重跑全部核心实验、图表、论文编译与导出（约 30-40 分钟，纯 CPU）
.venv-repro/Scripts/python bench/reproduce_all.py
```

**只重新编译中英文论文与导出文档**：

```bash
python tools/build_paper.py
python tools/build_paper.py --src paper/PAPER_EN.md --out paper/PAPER_EN_final.md
python tools/check_claims.py
python tools/export_docx.py
python tools/export_docx.py paper/PAPER_EN_final.md paper/HCM_PAPER_EN.docx
python tools/export_html.py
python tools/export_html.py paper/PAPER_EN_final.md paper/HCM_PAPER_EN.html
```

> ⚠️ 单跑某个 `bench/exp*.py` 会覆写 `results/*.json` 导致后续哈希或断言失配；单跑后请重跑 `bench/reproduce_all.py` 或用 `git checkout -- results/` 恢复。

## 仓库结构

```text
src/hcm/     模型参考实现（12 个纯 NumPy 模块，无深度学习框架依赖）
bench/       实验脚本（exp1–exp59）与 reproduce_all.py 一键入口
results/     各实验 JSON 结果（含全部条件与随机种子，已匿名化）
repro/       一键复现环境（requirements.txt + run_guards.py 四道守卫）
refs/        448 条引文库与离线核验缓存
docs/        MODEL.md（规格）· SCALE-PROTOCOL.md（规模协议）· REVISIONS.md（修订台账）
audit/       主张状态账本（CLAIM-STATUS.md）、审计报告、引文报告与 SHA256 清单
paper/       论文源文件（PAPER.md / PAPER_EN.md）、图表与渲染产物
tests/       诊断脚本
tools/       论文编译、三向比对、引文机检、清单生成与导出工具
```

## 复现与验收守卫

四道守卫（`repro/run_guards.py`）全部通过才视为版本一致：

| 守卫 | 判据 |
|---|---|
| G1 数字溯源 | `tools/check_claims.py`：457/457 断言与结果文件逐项一致，0 禁用越界词 |
| G2 引文核验 | `tools/verify_citations.py verify`：448 条离线缓存机检通过（T1+T2 = 79.5%，0 撤稿） |
| G3 引文闭合 | `tools/update_cited_ids.py`：57 条正文引用与引文库双向闭合 |
| G4 校验和 | `audit/SHA256SUMS.txt`：全部跟踪交付文件 SHA-256 逐一匹配 |

## 重要边界

- **无单步检索精度优势**：在真实中文文本上，HCM（48/200）与字符 BM25（50/200）和 kNN（48–49/200）持平；核心价值在于可执行机制消融床而非替代词法/向量检索。
- **默认写入复杂度 O(N²)**（逐条去重扫描）；`fastpath.py` 倒排索引路径为 opt-in，未接入默认写入接口。
- **大规模边界**：N = 10⁶ 仅测单种子、固定 β = 100 单工作点与抽样写入审计；L3（N = 2×10⁷）仍为设计协议。
- **等字节 CLS 互补检验未闭合**：严格等字节总预算下双层巩固对比最强单缓冲基线的系统验证仍在后续研究范围内。
- **隐私边界**：真实微信语料（含个人对话）不随本仓库分发，仓库内结果文件与文档已完成匿名化脱敏。
- **无独立第三方复现**：内部对抗审查与守卫属于工程 QA，不替代独立同行评审。

## 许可与引用

代码许可见 `LICENSE`；论文与补充材料见 Zenodo 记录所附许可。引用历史归档版本请使用具体版本 DOI，指向最新版本可使用概念 DOI `10.5281/zenodo.24359580`。
