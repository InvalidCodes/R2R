# Synthetic GUI Trajectory 的可修错误与必须重采错误

## 0. 研究问题

越来越多 GUI / web / phone agent 用 synthetic trajectory 做训练数据：world model rollout、mock app rollout、自动探索轨迹、LLM 生成任务后的执行轨迹等。这些数据的主流用法是拿去 SFT。问题是，这些 trajectory 不是天然安全的训练数据。它们可能有用，也可能把 policy 训坏。

本文要研究的问题是：

> 当 synthetic GUI trajectory 被用于 policy SFT 时，哪些错误可以修正后继续用，哪些错误必须回真实环境采？这个判断能否同时提升 SFT 后的 offline 与 online 表现？

**范围声明：本文纯做 SFT，不做 RL。**synthetic trajectory 只作为 SFT 训练数据；RL training 与 RL-time buffer gating 都不在范围内，作为 future work 在 limitations 里明说（理由见 Step 6）。

这比 “MWM 里的 imagined trajectory SFT” 更大。MWM 只是一个特别清楚的失败案例：world-model imagined trajectory 做 SFT 后，AndroidControl offline 从 40.2 掉到 28.7，click accuracy 从 39.4 掉到 20.7，但 AndroidWorld online 从 40.1 升到 45.0。这个现象说明 synthetic trajectory 同时包含有用信号和有害标签。

## 1. 当前结论

**没有看到一篇论文完整做了这个问题，但每个组件都已经有人在做。**

最接近的工作已经证明了三个事实：

1. synthetic GUI trajectory 已经是实际训练范式，不是虚构问题；
2. synthetic trajectory 有噪声，需要 refinement、filtering、verification，并可能需要 RL-time gating；
3. GUI grounding / action label 有可修的几何偏差，也有更深的语义/状态错误。

但还没有看到工作系统回答：

> 对同一批 synthetic GUI trajectory，能否自动区分“可修后继续训练”的错误和“必须回真实环境采”的错误，并证明这种路由比 keep/drop、trajectory refinement、纯坐标纠偏、generic data valuation 更能提升 SFT 后的 policy（offline 与 online 两侧）？

所以空位是存在的，但边界很窄。不能写成“合成轨迹训练 agent”或“修正 GUI grounding bias”；这些都已经很拥挤。也不能只写“可恢复错误不要丢”，因为 2026 年已经有 agent trajectory work 开始显式使用 recoverability / relabeling / local repair。要写成：

> **budget-constrained repair-or-recollect routing for synthetic GUI trajectories**。

换句话说，重点要从 repair-vs-drop 再往 **什么时候必须花真实环境预算 recollect** 压。这个决策最能把本文和已有 data cleaning / relabeling / trajectory repair 区分开。

更强的 framing 是把它放到 model-based RL / Dyna 谱系里：经典 MBRL 面对坏 model rollout 通常是 keep、drop、truncate、uncertainty gate；但 GUI action label 是结构化的，很多错误不是 rollout 整体不可信，而是“状态还在、元素还在、动作标签偏了”。因此 GUI 场景多出第三种选择：**repair then keep**。本文的问题不是“要不要信 model rollout”，而是“这条 synthetic GUI transition 是能修，还是必须重采”。

## 2. 相关工作到底做到哪一步

### 2.1 已经证明 synthetic trajectory training 是真实场景

| 工作 | 做了什么 | 对本文的意义 |
|---|---|---|
| **MWM** (2605.10347) | 用 world-model imagined trajectories 做 WM-SFT，出现 offline 掉、online 升的矛盾结果 | 最直接的 motivating failure，必须测 |
| **MolmoWeb** (2604.08516) | 用 100K+ synthetic web task trajectories + 30K human demos 训练 visual web agent | 说明 synthetic trajectory SFT 已经是主流数据路线 |
| **UI-Genie** (2505.21496) | 生成 UI-Genie-Agent-16K synthetic trajectories，并用 reward model 做自改进 | 说明 mobile GUI synthetic trajectory 已经在被用来训练 agent |
| **PhoneBuddy** (2606.23049) | shared SFT 使用 real-app + mock-app trajectories，随后比较 real-app RL 和 real+mock RL | 说明 real 与 mock/synthetic 环境互补，不应只选一边 |
| **DynaWeb / WebWorld / Code2World / MobileDreamer / UI-Oceanus** | 训练或使用 world model / synthetic dynamics 支持 agent training 或 planning | 说明问题会继续扩大 |

结论：研究 synthetic GUI trajectory 的训练可靠性是合理的，不是 MWM 单点。

MWM 的可复现性比最初预期好：论文头部已经挂了 Project / Dataset / Model collection。HF 上可见 `Mobile-GUI-Worldmodel-SFT` 数据集，以及四个世界模型 checkpoint：`MobileWorld-html-8B`、`MobileWorld-TEXT-8B`、`MobileWorld-Delta-TEXT-8B`、`MobileWorld-Diffusion`。因此 MWM 侧不再需要自己训练世界模型；主要工程是搭 rollout harness、renderer、filter 和 policy update。

### 2.2 已经有人做 trajectory refinement / verification

| 工作 | 已有结论 | 没做的部分 |
|---|---|---|
| **SynthAgent** (2511.06101) | web synthetic supervision 需要 task refinement + trajectory refinement；会删除、重排、丢弃 noisy trajectory | 主要修 trajectory 与 task 的一致性，不判断 action label 是否可几何修复，也不做 real recollection routing |
| **HATS** (2603.12138, CVPR 2026) | 当前 GUI trajectory synthesis 忽略语义模糊动作；用 hardness-driven exploration 和 alignment-guided refinement 提高数据 | 关注“采到更难、更对齐的轨迹”，不是把已有错误分成可修/必须重采 |
| **RoTS / GUI-RobustEval** (2605.29447) | 构造 policy-induced error benchmark，并合成 recovery steps 训练 agent 从自己错误中恢复 | 处理执行时 policy 犯错后的 recovery，不处理 synthetic training label 的 repairability |
| **GUI-Genesis / OpenComputer / ISE** (2602.14093 / 2605.19769 / 2606.11520) | 用 verifiable synthetic environments 或真实执行 grounding 来提高训练信号可靠性 | 更偏“构造更可信环境/验证器”，不是在不完美 synthetic trajectory 上做 keep/repair/recollect |

这些工作非常接近，会是主要 reviewer comparison。本文必须承认它们已经在做 synthetic trajectory quality control。差异只能放在 **错误可修性** 和 **干预路由** 上。

### 2.3 已经有人研究 GUI bias / grounding 修正

| 工作 | 已有结论 | 没做的部分 |
|---|---|---|
| **BAMI** (CVPR 2026) | GUI grounding failure 可分为 knowledge deficiency 和 inductive bias；inductive bias 可通过 structured inference 缓解 | test-time grounding，不是 synthetic trajectory 训练数据；没有 real recollection |
| **VISTA** (2606.14579) | GUI coordinate 与截图几何强相关；target-preserving views + exact box remap 能稳定 grounding training | 支持“几何可修”的想法，但只在 grounding training 内，不处理 trajectory SFT |
| **GUI-Actor** (2506.03143) | coordinate generation 有空间语义弱、监督目标歧义、patch 粒度不匹配等问题；coordinate-free grounding 更稳 | 支持 element anchor 表示，但不是 synthetic trajectory repair |
| **Code2World / GEBench / MobileDreamer** | GUI world model / generated GUI 会有 localization、icon、text、layout 等失真 | 证明错误存在，但没有把错误接到 policy training harm 和 repair/recollect 决策 |

这组工作说明：可修的 GUI 几何偏差确实存在。但它们没有回答“这条 synthetic transition 是否还能作为 SFT 数据使用”。

### 2.4 已经有人做 policy-aware data selection

| 工作 | 已有结论 | 没做的部分 |
|---|---|---|
| **DataMIL** (2505.09603) | 用 datamodel 预测 demonstration 对 imitation learning 的影响 |
| **CUPID** (2506.19121) | 用 influence-like 信号为 robot imitation 选数据 |
| **Quality-over-Quantity** (2603.09056) | influence function 能做 demonstration curation |
| **DPG** (2604.08423) | synthetic data 可以朝 differentiable downstream target 优化 |

这些是最强抽象层撞车点。它们说明“按下游 policy outcome 选数据”不是新贡献。本文必须打赢它们的 GUI 版本：generic selector 只能 keep/drop；本文要证明 **可修错误应该 repair-then-keep，而不是 drop**。

### 2.5 新近邻：recoverability / local repair 已经不是空白

下面几篇必须在相关工作里正面处理。它们不完整覆盖本文，但会被 reviewer 用来压缩 novelty。

| 工作 | 已有结论 | 对本文的压力 | 本文必须怎么区分 |
|---|---|---|---|
| **VeriGraph** (2606.16603) | 在合成 SFT 轨迹过滤中定义 recoverable errors：局部中间错误、不破坏轨迹结构或最终答案、后续被修正或绕过；并保留一小部分这类轨迹训练模型学 self-correction | “可恢复错误可以保留”这个概念已经出现 | 它不是 GUI，不处理 action grounding，也没有 real recollection 决策。本文要证明 GUI action-label repair 与 real-budget recollect 的边界 |
| **OpenClawBench** (2605.29253) | 给真实 agent 执行轨迹标注 anomaly、severity、recoverability、earliest recoverable onset；结构性标注错误可 deterministic repair | recoverability taxonomy 和 onset localization 已经存在 | 它是过程异常 benchmark，不是 synthetic training-data admission。本文要把 recoverability 用于训练数据处理，并报告 policy training gain |
| **Doctor-RAG** (2604.00865) | 先诊断错误类型和最早失败点，再路由到不同 repair operator；还做 controlled re-routing 验证正确路由收益 | 实验逻辑和本文 3x3 表同构 | 它是 RAG 推理期 post-hoc repair，不是 GUI trajectory SFT；本文要把“正确路由收益”迁移到训练数据，并加入 recollect budget |
| **AgentHER / HSL** (2603.21357 等) | 用 hindsight relabeling 把失败 agent 轨迹改造成 SFT/DPO 数据，多裁判验证降低标签噪声 | “修 label 而不是丢弃失败轨迹”已经出现 | 它主要修 goal / prompt，不修 GUI action label；也不判断什么时候必须回真实环境采 |
| **UI-Voyager** (2603.24533) | 在 AndroidWorld 上用 fork point detection，把成功轨迹的正确 action 蒸馏进失败轨迹，构造 step-level corrective supervision | GUI failed trajectory repair 已经很近 | 它依赖 group rollouts 中成功/失败轨迹的同屏 fork point，不处理 synthetic/world-model label bias，也不做 keep/repair/recollect 三路预算决策 |

结论：本文不能再说“没人研究可恢复错误”。应该说：

> 现有工作要么做 recoverability annotation，要么做 local repair / relabeling，要么做 GUI failed-trajectory correction；但还没有把 synthetic GUI trajectory 的错误可修性接到 **真实环境预算约束下的 keep / repair / recollect 训练数据路由**。

### 2.6 RL / MBRL 近邻：坏 rollout 的处理方式通常没有 repair

即使纯做 SFT，本文也要和 Dyna / MBPO / DreamGym / UI-Simulator / PhoneBuddy 这条线划界——它们是“synthetic experience 进训练”的最近邻，reviewer 一定会拿来对。

| 工作线 | 已有做法 | 和本文的边界 |
|---|---|---|
| **Dyna / MBPO-style model rollout** | 用 model rollout 扩充 RL 训练，通常通过短 rollout、uncertainty gate、model ensemble 或 truncation 控制 model bias | 处理单位是 rollout 是否可信；没有把 GUI action label 拆成可修的 element-level supervision |
| **DreamGym / UI-Simulator / DynaWeb / WebWorld** | 用合成环境或 world model 生成经验训练 agent | 重点是合成经验如何产生和过滤，不是识别“可修 action label”与“必须真实重采”的边界 |
| **PhoneBuddy real+mock RL** | 比较 real-app 与 mock-app 轨迹/环境对 phone agent SFT+RL 的作用 | 证明 real/mock 互补；本文进一步问在有限 real budget 下，哪些 synthetic failures 最值得转成 real recollect |

因此定位必须写成：

> 本文只研究 SFT 阶段的训练数据准入：router 决定每条 synthetic GUI transition 直接用、修后用，还是消耗真实环境预算重采。RL-time 的 buffer gating 是同一决策的自然延伸，但明确不在本文范围内；本文不声称路由收益能在后续 RL 中保留，这一点写进 limitations，作为 future work。

## 3. 本文真正要证明什么

核心不是提出一个更复杂的 pipeline，而是证明一个训练数据规律：

> synthetic GUI trajectory 的错误存在可修性差异。可修错误应该修正后继续用，不可修错误应该回真实环境或高保真环境重采。按这个规则路由，比统一过滤、统一纠偏、统一重采更有效。

至少要证明三件事：

1. **可区分**：从 trajectory、screen、action、UI element、少量真实 probe 或 verifier 中，能稳定判断错误类型。
2. **处理方式不同**：可修错误上 debias/repair 最好；不可修错误上 recollect 最好；低风险数据 keep 最好。
3. **训练收益稳定**：这种路由在多个 synthetic trajectory 来源、多个 benchmark、多个 agent backbone 上同时提升 SFT 后的 offline 指标和 online 成功率，而不是只修 MWM 的一个坐标 artifact。

最强 claim 应该是第三类错误：**什么时候不该再修，而必须把真实环境 query 花在这里**。repair 相关工作已经很多；recollect 是把本文从 data cleaning 抬到 budget-constrained decision making 的关键。

## 4. 错误类型定义

### 4.1 可修错误：repair then keep

这类错误的特点是：当前状态和目标元素还在，action 的语义大体对，只是监督 label 的表达错了。

例子：

- click 坐标被 renderer 拉偏，但目标 button/input/icon 仍可定位；
- synthetic screenshot 轻微缩放、裁剪、坐标系不一致；
- action target 可通过 accessibility tree / OCR / element detector 找回；
- sequence 中有局部冗余 step，但核心任务路径仍一致。

处理方式：把 action 重写成 canonical element target 或修正后的坐标（锚定元素中心或 box 内采样点），改动最小化、全部落日志，并记录错误类型转移矩阵（见第 6 节），然后继续用于 SFT。

### 4.2 不可修错误：recollect

这类错误的特点是：训练样本缺了必要信息，或者 synthetic environment 的状态已经不可信。继续修 label 只是在错误状态上造标签。

例子：

- 目标元素根本没生成，或 app state 与真实 app 不一致；
- synthetic task 假设了不存在的账号状态、商品、设置项；
- transition 违反真实 app 逻辑；
- agent 走到 world model / mock app 支持集外；
- 页面动态内容、权限流、跨 app handoff 只能由真实环境暴露。

处理方式：不要把这条 transition 用于 SFT；把对应状态、任务或局部轨迹交给真实环境、高保真环境或程序 verifier 重采。human 只用于小规模审计，不进入主循环。

### 4.3 可直接保留：keep

这类数据没有明显 action-label 风险，且落在真实或 verifiable support 内。直接用于训练。

## 5. Pipeline

### Step 1：收集 synthetic trajectory

来源不限定 MWM：

- world-model imagined rollout：MWM / Code2World / MobileDreamer 风格；
- mock-app rollout：PhoneWorld / MobileGym / GUI-Genesis 风格；
- synthetic web trajectory：MolmoWeb / SynthAgent / OS-Genesis 风格；
- self-improvement trajectory：UI-Genie / HATS 风格。

AAAI 版实际采用两个来源：**MWM-html 闭环**（想象源）+ **OS-Genesis**（真实探索 + 合成标注源，arXiv 2412.19723）。错误谱互补：前者状态本身可疑、动作在想象分布上采；后者状态为真、指令与标签可疑。mock-app 与 self-improvement 源留扩展版（benchmark lineup 见第 7 节）。

每条 transition 统一成：

```text
task, screen_t, action_t, screen_{t+1}, source, verifier_info(optional)
```

这些数据的用途只有一个：SFT 训练数据。**本文不做 RL。**但纯 SFT 不等于纯离线——SFT 后必须做 online evaluation，用在线成功率验证数据准入决策是否真的改善交互，而不只是提高离线 action accuracy。

**闭环生成结构（world-model 源的结构性事实）**：world model 自己不产生轨迹。MWM 式 trajectory 来自双模型闭环——action model 在想象状态上采动作，world model 生成下一状态，交替 rollout 直到 action model 输出 terminate 或达步数上限。MWM 原文（Sec. 5 Settings，已对全文核验）：Code2Image 作 virtual environment，**action model 是 Qwen3-VL-8B，且被 SFT 更新的 policy 就是它自己**。本文要研究的 label 偏差正是闭环产物——动作是 policy 在想象分布上采的。因此每条 transition 除五元组外还应落盘：per-step policy logprob 与采样温度（论文未指明温度，harness 默认 0.7 并落盘）、生成状态源码（HTML 等）、来源模型版本与内容哈希。logprob 是 router 的免费特征，低置信动作预期与错误高度相关。

**公共 filter**：MWM 的 imagined trajectories 不是采完后直接 SFT，而是先经过原文的 GPT filter。因此本文主实验中，所有 arm 都先走同一个前置过滤：

```text
imagined trajectories -> MWM GPT filter -> arm-specific processing -> SFT
```

这里的 `raw arm` 指“经过 MWM 原始 GPT filter 后直接 SFT”的 baseline，而不是完全未过滤数据。router、repair、recollect 只能加在这个公共 filter 之后；这样 arm 之间的主要差异才是本文的数据准入策略，而不是 filter 差异。完全不经过 GPT filter 的数据只作为次要 ablation，用来单独估计 MWM 原始 filter 的贡献。

**judge 已定：GPT-5.4（2026-07-04）**——与 MWM 原文同款，复现保真度最高，且无同家族自偏问题；判官身份仍落盘（`filter.judge_id`），成本按 pilot 1–2 万 transition 先走小额。替换协议保留为预算/访问兜底：若需换 Qwen3.6 / Gemini-Flash 级模型，≥500 条共享样本双判官对判，报 Cohen's kappa 与通过率差（harness `r2r.judge` 已实现），且换判官后 filtered-raw arm 的 offline 掉点方向必须复核仍成立。判官一律走 API，不占训练/rollout 的卡。appendix-D prompt 正文第一天从论文附录抄进 `JUDGE_PROMPT`。

需要区分两种过滤：本文管的是 imagined trajectory 进入 SFT 之前的 GPT filter；MWM 训练 world model checkpoint 时已经做过的过滤（图级去重、噪声删除、Gemini-3-Flash action-logic 校验、DINOv2 渲染保真度阈值）已经固化在 released checkpoint 里，不属于本文管线。

### Step 2：对 action 做 element anchoring

把裸坐标或自然语言 action 映射到更稳定的表示：

```text
action = (action_type, element_id, element_box, intra_element_offset, text_arg)
```

这一步的输出不是最终答案，而是为后续判断“能不能修”提供结构。

在 MWM Code2Image / `MobileWorld-html-8B` 源上，这一步可以很具体：

```text
generated HTML
  -> headless browser render
  -> DOM + computed layout boxes
  -> map click(x, y) to element_id / bbox / offset
```

渲染是全管线最容易埋雷的一段（完整规格见 7.6），三个硬要求：**确定性**（固定 viewport/DPR 并对齐 AndroidControl 截图分辨率、打包字体、禁动画、固定等待策略；字体缺失会改变布局度量，element box 移位后，测到的“坐标偏移”就成了渲染器伪影而不是世界模型偏差，直接污染可修错误的定义。element boxes、HTML 源码、viewport 元数据在同一渲染会话内同步导出——一次渲染，全部落盘）；**坐标系**（CSS 像素 × DPR = 截图像素；click label、element box、repair 后坐标统一到截图像素系，换算收敛成单点函数并写测试，否则坐标 bug 会和研究对象混在一起，debug 时分不清）；**安全**（世界模型生成的 HTML 是不可信代码：渲染容器断网、剥离 script、无文件系统权限）。

HTML/DOM 是 anchoring interface 的一种实例，不应写成方法依赖。其他来源可替换为：

```text
accessibility tree
OCR + UI detector
vision-language grounding model
```

为了避免“只对 Code2Image 有效”的质疑，MWM 的 `MobileWorld-Diffusion` 可作为 hard-mode：同一论文、同类任务，但没有 DOM，必须走 OCR / detector / grounding model 做 anchoring。OCR（PaddleOCR 类）与 UI detector（OmniParser 类）从第一天起就在渲染截图上并行跑：一是给 diffusion source 预留接口，二是论文要证明 anchoring 不依赖 DOM，不要等 diffusion 实验才补。建议至少做一个小规模 diffusion-source audit，验证 router 不是 DOM-only trick。

注意：element anchoring 也可能“偷走”本文贡献。如果把 policy 的 action space 直接改成 GUI-Actor 风格 coordinate-free element action，raw synthetic data 就已经不受坐标偏差影响，那么 repair 分支会坍缩。因此 baseline 必须包括：

```text
coordinate-free action representation + raw synthetic SFT
```

它回答一个尖锐问题：本文到底需要 repair router，还是只需要换 action 表示？

### Step 3：估计错误类型

对每条 transition 提取特征：

- action 是否能 anchor 到可见元素；
- predicted element 与 instruction/task 是否语义一致；
- click 坐标到 element box 的 residual；
- action model 采样时的 per-step logprob / 熵（闭环源的免费特征，rollout 时已落盘）；
- screen_t / screen_{t+1} 是否符合 verifier 或真实 transition；
- state 是否落在真实/高保真环境 support 内；
- trajectory 局部是否有 no-op、loop、task drift。

训练一个小的 router：

```text
r_phi(transition) -> {keep, repair, recollect}
```

如果要保留 policy-aware 成分，可以同时预测：

```text
h_psi(transition) -> predicted policy harm
```

但 `h_psi` 不能是唯一贡献。真正贡献是 `repairability-aware routing`。

两个实现约束：

1. **DOM 特征只是“元素存在性”的上帝视角**：只能判元素在不在想象状态里，判不了想象状态本身对不对——后者（state mismatch，不可修类）需要真实池对照或 verifier 的支持性检查。router 特征不能退化成纯 DOM 检查，OCR/detector 特征（见 Step 2）与 DOM 特征同表落盘。
2. **router 本体保持小**：特征 + GBDT/逻辑回归，或一个小 VLM prompt；阈值在注入集上校准、在人工审计集上验证。论文的 claim 是“路由有价值”，不是“router 精巧”。

**实现决策协议（2026-07-04 定）**：分类器本体**不现在定**，等注入集就绪（≈7/17 前后）做一天 bake-off——LR（带概率校准，可解释报告用）vs XGBoost（表格特征上的预期赢家）vs 小 MLP（预期无增益，作 sanity）；选择标准是审计集上的 per-class recall（recollect 类 recall 权重最高——漏放不可修错误进训练集的代价最大）+ 校准误差；顺带比较单个三分类 vs 级联二分类（先“有没有错”、再“可修否”）。小 VLM prompt 不参与选型，作为 no-training baseline 进消融。transformer 分类器默认不做：表格特征上它不该赢，若赢了说明特征表撞墙，而且会把“router 精巧”变成审稿攻击面。

现在必须冻结的是**特征表 schema v0**——特征在 rollout / 渲染 / anchoring 发生的当下落盘，事后补是全量重跑：

```text
anchoring:   DOM 可锚定 / OCR 可锚定 / detector 可锚定（三列分开），
             锚定元素 type/box 大小，click->box residual（像素 + 归一化），点内/点外
语义:        element text/role 与 instruction 的匹配分（embedding 相似度即可），
             GPT-5.4 式 judge 的分数或 pass/fail（公共 filter 顺带产出）
闭环信号:    per-step logprob / 熵，采样温度，步序位置 t（累计漂移代理），是否临近 terminate
状态一致性:  s_t 与 s_{t+1} 的视觉相似度（DINOv2），action type 与观测变化的一致性
             （MWM action-logic 校验同款），OCR 文本 vs HTML 文本一致率（渲染保真代理）
轨迹局部:    no-op / loop 检测，task drift 分
真实支持性:  与真实池最近邻距离（embedding），app/任务类型是否在真实池覆盖内
```

schema 允许后续加列，不允许改语义；每列记录生成时的管线版本号。

### Step 3.5：错误类型 ground truth 协议

这里不能循环定义。“可修”不能等于“修了以后有效”，否则实验是自证。human annotation 不应该进入训练主循环，但需要作为论文里的小规模审计集。建议用三层标注协议：

1. **注入错误训练 / 校准 router**：在 mock 或 replay 环境中注入 coordinate warp、element omission、state mismatch、task hallucination，得到已知错误类型。
2. **自然错误人工验证**：从 MWM / synthetic GUI rollout 中抽几百条自然错误，双人或三人标注 `keep / repair / recollect`，报告 Cohen's kappa 或 Krippendorff's alpha。这个集合只用于评估 router，不用于训练 policy。
3. **外部 verifier 交叉检查**：用 accessibility tree、OCR、UI detector、真实环境 replay 或高保真 simulator 验证 action anchor、state validity 和 transition validity。

训练 router 可以主要靠注入错误；论文可信度来自自然错误上的外部验证。必须报告 router accuracy、per-class precision/recall、标注者一致性和 ambiguous case 比例。

部署或大规模实验时，主循环应尽量自动化：

```text
injected-error labels + verifier labels + execution outcome labels -> train router
human-labeled natural errors -> audit only
```

MWM-html 源让注入错误更容易程序化：

```text
coordinate warp: CSS transform / viewport scaling / click remap
element omission: delete or hide target DOM node
state mismatch: swap screen_{t+1} / HTML_{t+1} across incompatible transitions
task hallucination: replace instruction precondition while keeping screen fixed
```

这也让一部分 ground truth 从人工判断变成可验证事实：目标元素是否存在、bbox 是否被系统性移动、transition 是否被故意换错。

审计集需要预注册一个简单决策树，减少标注漂移：

```text
if target element exists
   and action intent matches task
   and transition/state is otherwise plausible
   and only coordinate/element reference is wrong:
       repair
elif target element missing
   or next state violates app logic
   or task precondition is hallucinated
   or state is outside real/mock support:
       recollect
elif action and transition are both plausible:
       keep
else:
       ambiguous -> recollect by default
```

`ambiguous -> recollect` 是保守策略：宁可多花真实环境预算，也不把不确定的坏标签放进训练。

### Step 4：按类型处理

| 路由 | 处理 |
|---|---|
| keep | 原样加入 SFT 训练集 |
| repair | 修正 action label 或局部 trajectory，再加入 SFT 训练集 |
| recollect | 不使用该 synthetic transition；用真实环境或高保真环境重采，替代样本加入 SFT 训练集 |

AAAI 版本里 `recollect` 不必真的在线操控真实手机。可以定义为从真实 transition pool 中按预算抽取替代样本：

```text
recollect budget = number of real transitions drawn from held-out real pool
real pool = GUI-Odyssey held-out OOD pool + unused AndroidControl/AITZ splits, after leakage checks
```

MWM Table 1 里 GUI-Odyssey 被 relabel 但排除出 training set、作为 OOD 使用；它很适合作为 real recollection pool。这样 iso-budget 曲线的 x 轴就是“额外真实 transition 数”，而不是模糊的人工/真实环境成本。

recollect 分支必须记录成本：

```text
real_query_count, verifier_call_count, wall_clock, total_sft_tokens
```

任何 recollect gain 都要在 matched budget 下比较，不能和不花真实数据的 baseline 直接单点对比。

抽取按任务类型匹配，匹配函数写死并随代码入库。**预算记账从第一天就做进管线**：`real_query_count` 在抽取发生处自增，事后补记账是最痛的返工。

### Step 5：SFT + offline / online evaluation（唯一训练阶段）

用处理后的数据 SFT policy，然后做 offline 与 online evaluation。这就是全部训练流程。归因也因此最干净：所有 arm 之间只有数据准入这一个变量。

```text
同样 synthetic data 下，正确 keep/repair/recollect 是否提高 offline action/click accuracy？
SFT 后的 policy 在线执行时，是否保住或扩大 online success gain？
```

这一层对应 MWM 的关键现象：imagination SFT 后 offline 掉、online 升。本文最强 headline 应该是：

```text
修回 offline click / action 掉点，同时保住或扩大 SFT 后 online gain
```

### Step 6：范围声明——为什么不做 RL

本文纯做 SFT，这是刻意决定，不是缺件：

1. **motivating 现象本身就是纯 SFT 的**：MWM 的 WM-SFT 就是拿想象轨迹 fine-tune，offline 掉 / online 升全部发生在没有 RL 的设定里。研究对象与训练设定天然对齐。
2. **归因最干净**：所有 arm 之间只差数据准入一个变量；RL 会把数据效应和优化/探索效应搅在一起，任何收益都说不清来源。
3. **工程风险**：RL 训练管线（reward 接线、环境内训练循环、训练期 snapshot 重置）是本时间线下最大的不确定项，砍掉后全部资源押在可控的 rollout + SFT + eval 上。

代价在 limitations 里明说：本文不声称路由收益在后续 RL 后仍保留；RL 期 synthetic buffer 的 router gating 是同一决策的自然延伸，留作 future work。若 reviewer 问“RL 会不会把收益洗掉”，回答是：这正是把 SFT 阶段单独做干净的理由——先证明数据准入本身有效，闭环训练下的持久性是下一篇的问题。

## 6. 最小实验：先证明对角线

不要一开始搭大 framework。先做一个 3x3 intervention table：

| 错误类型 | keep | repair | recollect |
|---|---:|---:|---:|
| 低风险 / 正常数据 | 应最好或接近最好 | 不应明显更好 | 浪费预算 |
| 可修 label / grounding 偏差 | 应变差 | **应最好** | 可好但成本高 |
| 不可修 state / element / task 错误 | 应变差 | 应无效或更差 | **应最好** |

如果这个表的对角线不成立，后续 full method 没必要做。

这张表是核心，不是附录。先把这个表做干净，否则后面的 online 结果无法归因。最小可接受版本包括：

1. 一个可控 mock/mobile benchmark 上的 injected-error 3x3；
2. MWM / AndroidControl 上的自然错误小规模验证；
3. SFT 后 offline click / action 指标；
4. SFT 后 online evaluation，确认不吃掉甚至扩大 online gain。

完整三类 benchmark 可以分阶段做，但稿件不能没有自然错误验证和 online evaluation。

受控实验里的 `recollect` 要写清楚：未注入错误的 clean simulator / clean transition 扮演 real environment。这个设定会天然偏向 recollect，因为 clean oracle 没有真实世界噪声；因此 3x3 表只能证明机制可分，不能单独证明真实环境成本收益。真实成本必须靠自然错误与 iso-budget 曲线补上。

repair 分支还要报错误类型转移矩阵。MWM 自己观察到修正 click 可能把错误从一种类型转移到另一种类型，因此不能只报最终 accuracy：

```text
before repair error type -> after repair error type
coordinate error -> correct / element error / transition error / semantic error
element missing -> correct / coordinate error / unchanged / worse
```

这张矩阵可以证明 repair 真在修目标错误，而不是把错误挪到别处。

## 7. Benchmark 设计

lineup 已收敛（2026-07-04 定）：**MWM-html 闭环 + AndroidControl offline + AndroidWorld online（主线）、OS-Genesis（第二来源）、MiniWoB++（可选受控域）、WebArena（扩展版承载，AAAI 至多附录预备）**。mock/simulator 框架（MobileGym / PhoneWorld / GUI-Genesis / OpenComputer / UI-Simulator 等）全部移出 AAAI 计划——不熟框架在 24 天窗口里是周级风险，availability check 留到扩展版再做。OSWorld（最重、desktop 离 mobile 最远）与 Mind2Web（与 WebArena 冗余）不进计划。“不只测 MWM”的证据由 OS-Genesis（换来源）和 MiniWoB++/WebArena（换域）承担。

### 7.1 主线（必做）：MWM-html 闭环 + AndroidControl offline + AndroidWorld online

最清楚的 motivating failure：

- AndroidControl offline 看 step / click accuracy（标准 test split）；
- AndroidWorld online 看真实任务成功率；
- 目标是修复 offline click 掉点，同时不吃掉 online gain。

主线内三条纪律：

1. **受控 3x3 不需要独立 simulator**：注入发生在 transition 级——MWM 渲染管线 fork（见 3.5 / 7.5 骨架）+ 真实 AndroidControl transition 的 replay 扰动；clean transition 池扮演“真实环境”（见第 6 节）。7/17 的 3x3 gate 因此零新增 infra。
2. **MWM-Diffusion hard-mode audit 保留**：同论文、不算独立来源，但它是挡“router 只是 DOM trick”的关键小实验（见 Step 2），成本低，不随 mock 框架一起砍。
3. **真实池分区纪律**：GUI-Odyssey 与未用的 AndroidControl/AITZ split 不能既当 recollect 池又当 eval 集——第一天就切分（recollect-half / eval-half），split 索引落盘，写进 leakage check。

### 7.2 第二来源（必做，轻量）：OS-Genesis

OS-Genesis（arXiv 2412.19723）：真实环境探索 + 反向任务合成（reverse task synthesis）的公开轨迹，mobile / web 两侧都有，数据直接下载，无环境要搭。（2026-07-04 已线上核验：HF `OS-Copilot/OS-Genesis-mobile-data` 在线，51,114 条，2.73 GB，**MIT license**，LLaVA 式对话 + 截图；任务多为 calendar/contacts/files/recipes/settings——与 AndroidWorld 开源应用重叠，佐证下面第 5 条核对项必须做。）

选它的理由是错误谱与 MWM 恰好互补：OS-Genesis 状态为真、指令与标签可疑；MWM 状态本身可疑、动作是 policy 在想象分布上采的。router 在两类错误谱上都成立，“不是 MWM artifact”的泛化 claim 才立得住。

- mobile 侧轨迹进**同一套** AndroidControl / AndroidWorld 评测，零新增评测 infra；
- anchoring 走 OCR / detector 路径（真实截图无 DOM），顺带为 diffusion audit 铺路；
- arm 集缩减：raw / full-routing / all-recollect × 3 seeds（online 预算见 7.4），offline 全 arm 照跑（便宜）；
- 下载后第一件事：核对与 AndroidControl test 的泄漏、其探索环境与 AndroidWorld 任务的重叠（按原论文设定说明）、license；
- web 侧轨迹跟 WebArena 走（7.3），AAAI 不承诺。

### 7.3 换域证据：MiniWoB++（可选）与 WebArena（扩展版）

**MiniWoB++（可选，3–5 天，CPU 可跑）**：确定性种子、DOM 全开放的交互式受控环境。独特价值有二：第二域的 injected-error 3x3；以及 recollect 可以**真在线执行**——iso-budget 的 x 轴由此获得第二种操作化（真实环境 query 而非池抽取），预算 claim 更硬。人力吃紧时第一个砍，不影响主线任何 claim。

**WebArena（扩展版主承载）**：OS-Genesis web 轨迹 + WebArena eval 是扩展版的 web 故事。docker 栈 1–2 天、站点 flaky、全量 arms×seeds 是周级工作——AAAI 窗口内除非有第二个全职投入，否则最多跑 2 arms × 1 seed × 任务子集作为附录预备证据，正文 claim 不押它。

### 7.4 AAAI-27 高效版本

如果目标是 2026 年 7 月 28 日 AAAI-27 全文截稿，纯 SFT 定位下的高效版本：

| 模块 | 必做 | 可推迟 |
|---|---|---|
| 注入 3x3 | MWM 渲染 fork + AndroidControl replay 注入，3 类错误 3x3 table | MiniWoB++ 第二域 3x3 |
| MWM | AndroidControl offline + click split；抽样自然错误标注 | 全量多 renderer |
| 第二来源 | OS-Genesis mobile 轨迹，raw / full / all-recollect 缩减臂 | OS-Genesis web + WebArena |
| online evaluation | SFT 后跑 AndroidWorld online eval，raw / pure repair / coordinate-free / full / all-recollect 5 个 arms，至少 3 seeds | 多 backbone |
| router | 注入错误训练 + 几百条自然错误验证 | 大模型 co-training harm head |
| recollect | iso-budget 曲线，至少 3 个 real-query budget 点，至少 3 seeds | 更多预算点；MiniWoB++ 真在线 recollect 版曲线 |

AAAI 版标题也应更窄：

> **Repair or Recollect? A Budgeted Study of Synthetic GUI Trajectory Errors**

不要承诺“framework for all synthetic GUI training”。主张收成：**错误可修性存在、可被检测、正确路由在等真实查询预算下同时改善 SFT 后的 offline 指标与 online 评测**。

run 数预算必须写进计划。最低：

```text
主线 online eval: 5 arms x 3 seeds = 15 eval runs
iso-budget: 4 arms x 3 budgets x 3 seeds = 36 eval runs
OS-Genesis online: 3 arms x 3 seeds = 9 eval runs（吃紧时压到 raw/full x 3 = 6）
合计 ~60 遍 AndroidWorld；8–16 模拟器并行下约 3–8 天集群时间
MiniWoB++ / WebArena 附录 slice 不占模拟器预算
```

如果 online eval pipeline 不现成，这个计划不适合 AAAI。

砍掉 RL 省下的 run 数与基建时间不换成新实验，优先级：online eval 管线加固（7/21 硬门槛）> diffusion-source audit > MiniWoB++ > 提前写作。若集群到位后仍有余量，主线 5 arms 的 seeds 3->5 是最划算的方差投资——效应量只有 3 个点，方差是第一威胁。

### 7.5 MWM 资源与风险预案

MWM 是最好的 motivating case，而且资源已经比预期完整。论文 HTML 头部有 Project / Dataset / Model collection 链接；HF 上可见：

- `xwk123/Mobile-GUI-Worldmodel-SFT`
- `xwk123/MobileWorld-html-8B`
- `xwk123/MobileWorld-TEXT-8B`
- `xwk123/MobileWorld-Delta-TEXT-8B`
- `xwk123/MobileWorld-Diffusion`

这把 MWM 复现从“训练世界模型”降级为“搭 harness”：

```text
AndroidControl train split 初始截图+指令（禁用 test split，防泄漏）
   │
   ▼
[闭环 rollout] action model = Qwen3-VL-8B（记录采样温度与 per-step logprob）
      ⇄ MobileWorld-html-8B 生成 HTML_{t+1}
      终止：action model 输出 terminate 或达步数上限（harness 默认 10–15 步）
   │
   ▼
[渲染] headless Chromium：HTML -> 截图
      同一会话同步导出：element boxes（getBoundingClientRect）、
      HTML 源码、viewport 元数据——一次渲染，全部落盘
   │
   ├──► [注入错误 fork] 同一渲染管线上做 coordinate warp / 删 DOM 节点 /
   │     换 HTML_{t+1} / 换指令 -> router 训练集 + 3x3 对照（见 3.5 节）
   ▼
[公共 filter] GPT-5.4 式 judge 过滤（appendix-D prompt；所有 arm 共享）
   │
   ▼
[anchoring] DOM 为主；OCR / detector 并行跑（diffusion source 与泛化性预留）
   │
   ▼
[arms fork] raw(=filter-only) / all-repair / coordinate-free /
            full-routing / all-recollect
            （recollect <- 真实池：GUI-Odyssey OOD + 未用 AndroidControl/AITZ split，记预算）
   │
   ▼
[SFT，固定 recipe × 3 seeds] -> AndroidControl offline eval（标准 test split）
                             -> AndroidWorld online eval
```

论文关键句已对全文核验（Sec. 5 Settings）：“We adopt Code2Image as the virtual environment and Qwen3-VL-8B as the action model. … The collected data are filtered by GPT-5.4 and then used to update the policy of the action model.” 即闭环双模型结构成立，action model 与被 SFT 的 policy 同为 Qwen3-VL-8B，filter 是 GPT-5.4。另两个对设计有直接影响的核验细节：

1. WM-SFT 后 click 坐标坍缩到 x≈499 附近——“可修几何偏差”的原型证据；
2. online SR 升到 45.0 后随训练延长回落到 41.6，论文归因于轨迹只由 base model 一次性采集、policy 过拟合其行为分布——所以 checkpoint 选择协议要预注册（见 7.6），且这条观察本身说明 iterative / fresh data collection 有独立价值，与本文 recollect 主张同向。

规模粗算：HTML 生成每步几 K token，5 万 transition ≈ 1–4 亿 token 过 8B 模型，vLLM 批量推理几个 GPU 天，不是瓶颈。

需要先核对数据集内容：HF 页面条目数可能有歧义，下载后确认是否对应 Table 1 的 80,221 filtered training steps，还是只含 eval/images/subset。注意 Table 1 的 80,221 是**世界模型训练数据**（AITW/AMEX/AITZ/AndroidControl 四源过滤后加和），不是 agent 的 WM-SFT 想象轨迹；想象轨迹大概率未随论文发布，必须由闭环 harness 重生成——这正是 Week 1 的主任务。这个检查是第一天任务。

2026-07-04 线上核验结果（页面级，未下载）：

- **模型 repo 在线**：`MobileWorld-html-8B` 实际参数量标注 9B（BF16 safetensors）。模型卡自带 system/user prompt 模板、**OpenAI-compatible API 调用示例**（vLLM 直接可服务）、**官方指定用 Playwright 渲染**输出的单文件 HTML（与 7.6 渲染容器方案一致）、输入含截图 + 动作描述 + **normalized coordinates**（坐标单点函数的第一个具体规格：归一化 ↔ CSS px ↔ 截图 px 三层换算）、渲染按 1:1 比例。
- **数据集 repo 在线**：viewer 显示 ~10.2K 行（LLaVA 格式），另有 aitw / amex / aitz / android_control / **gui-odyssey** 五个 tar 包（截图 + 同名 HTML/文本/结构化文本），共 **156 GB**——下载要排磁盘和带宽；80,221 对应关系仍需下载后清点。`GUI-agent-main/` 目录含官方标注脚本，**搭 harness 前先翻**，可能省掉部分自研。gui-odyssey 包在内，recollect 池的原料直接可得。
- **License 均为 "other"**：下载时读条款，确认研究用途允许（大概率没问题，但要落在纸面）。

剩余风险：

1. **没有官方 rollout / training scripts**：仍需自己写 rollout harness、HTML renderer、filter 和 SFT config。
2. **AndroidWorld eval pipeline 仍是硬门槛**：纯 SFT 定位下它是唯一的在线信号来源，在线评测 infra 没有就仍不适合 AAAI。
3. **Code2Image DOM 依赖风险**：必须把 DOM 作为 anchoring interface 的一个实例，并用 diffusion source 或 OCR/detector 小实验兜底。

预案：

1. **Plan A：直接使用 MWM HF models + dataset 搭 harness**，独立复现 offline 掉 / online 升现象。不要求数字精确复现 40.2->28.7 和 40.1->45.0，只要求现象方向成立。
2. **Plan B：若 HTML harness 卡住，用 `Mobile-GUI-Worldmodel-SFT` 的现有 transitions 做离线和注入实验，同时用 MobileWorld-Diffusion 做无 DOM hard-mode audit。**
3. **Plan C：若 AndroidWorld 集群不现成——mobile 在线评测没有等价后备。**降级路径是 AndroidControl offline + MiniWoB++ 在线机制验证，并接受 online claim 降级（或按 go/no-go 只注册 abstract）。这正是集群排工程优先级第一的原因。

Go/no-go：

```text
by 2026-07-10（三项验收，差一样即触发，资产原封不动转 ICLR）:
    1. closed-loop rollout (Qwen3-VL-8B x MobileWorld-html-8B) produces trajectories
    2. renderer determinism passes: same HTML, two machines, zero element-box drift
    3. filtered raw arm reproduces offline-hurts direction
    if any missing:
        shift to ICLR plan
by 2026-07-17:
    if injected-error 3x3 diagonal not established:
        shift to ICLR plan
by 2026-07-21:
    if no AndroidWorld online eval pipeline:
        register abstract only or skip
    else:
        submit narrow AAAI version
```

更新后的执行路径（日级版本见仓库根 `TIMELINE.md`，2026-07-04 定稿，含逐日任务、三道门与砍单顺序）：

```text
Week 1:
    download HF dataset/models
    verify dataset split / 80,221 training-step correspondence
    build closed-loop rollout harness (Qwen3-VL-8B x MobileWorld-html-8B) + renderer + DOM boxes
    pass renderer determinism test (same HTML, two machines, zero box drift)
    regenerate imagined trajectories (log temperature / per-step logprob)
    apply GPT-5.4-style filter, run filtered raw SFT arm
    check offline-hurts direction (expect click-collapse artifact, e.g. x~=499)
Week 1-2:
    inject coordinate warp / element omission / state mismatch
    run 3x3 diagonal table
    train/evaluate router
Week 2-3:
    run SFT arms
    run offline AndroidControl-style eval + online AndroidWorld/MobileGym eval
Week 3:
    run compressed iso-budget curve
Week 3-4:
    write paper while experiments finish
```

因此 AAAI 可行性从“不现实”上调到“有条件可冲”：条件是 AndroidWorld / MobileGym online eval 管线现成，且至少两个人全职推进 harness、SFT 和评测。世界模型侧不再是外部 blocker。

### 7.6 工程与基础设施

实验不要先追求大而全，先把几个最容易翻车的工程点钉死。核心目标只有一个：同一份数据、同一份 HTML、同一套模型参数，在不同机器上跑出来的结果要可重复。

**渲染器：必须放进容器。**

world model 会输出 HTML，我们要把 HTML 渲染成截图，再从截图和 DOM 里拿按钮、文字框等元素的位置。这个环节如果不固定，很容易把普通工程误差误认为模型错误。例如字体不同会让按钮宽度变，DPR 不同会让坐标缩放错，网页脚本和外链资源也会让同一个 HTML 在两台机器上长得不一样。

所以渲染器要做三件事：

1. **固定画面**：固定 viewport、DPR、字体、等待时间，禁动画。每次渲染同时保存截图、HTML、元素框和 viewport 元数据。验收标准是：同一个 HTML 在两台机器上渲染，元素框坐标完全一样。
2. **统一坐标**：所有坐标最后都落到截图像素系。模型输出的归一化坐标、浏览器里的 CSS 坐标、截图里的像素坐标，只允许通过 `coords.py` 里的函数互相转换。
3. **保证安全**：world model 生成的 HTML 不能信。渲染时断网、剥掉 `<script>`、不给文件系统权限。正常情况下布局应该靠 HTML/CSS 完成；如果后面发现某些页面必须靠脚本才能显示，再单独加白名单。

**AndroidWorld 评测：这是最大工程风险。**

offline eval 只是算已有数据上的指标，比较容易控。online eval 要真的跑 AndroidWorld / MobileGym，成本和不稳定性都高很多。AndroidWorld 有 116 个任务，单个模拟器跑一遍可能要几个小时；主实验加预算曲线和缩减实验大约要跑 60 遍，不并行会来不及。

实际需要的是 8–16 个 Android 模拟器并行跑。每个模拟器都要从固定 snapshot 启动，APK 版本要固定，任务重试规则要统一，日期敏感任务要特殊处理。模拟器最好放进容器；如果不容器化，也至少要有钉死的 AVD snapshot 和环境文档。机器需要 KVM，容器启动时要挂 `--device /dev/kvm`。

这部分如果不稳定，几个百分点的效果差异会被模拟器随机失败淹没。

**训练和推理：先跑 gate，再决定是否扩展。**

rollout 阶段用两个模型：

- action model：看截图和任务，决定下一步点哪里或输入什么。
- world model：看当前截图和动作，生成下一屏 HTML。

这两个模型都用 vLLM 起 OpenAI-compatible 服务。judge 不放在 A100 上跑，直接走 API。

SFT 有两种路线：

- **全参 SFT**：更接近 MWM 原实验，但显存和时间成本高。8B VLM 全参训练通常需要多张 80G 卡。
- **LoRA SFT**：成本低很多，一张 80G 卡通常能跑，适合后面大规模实验矩阵。

赶时间的策略是：

1. 先用小规模 pilot 跑 1–2 万条 transition。
2. 用这些数据做一次全参 SFT，确认能复现 MWM 的关键现象：synthetic trajectory 过滤后拿去训，offline 指标反而掉。
3. 同一批数据再跑一个 LoRA 对照。
4. 如果 LoRA 也能复现同样的掉点方向，后面的主实验统一用 LoRA，节省大量算力。

所有 arm 必须用同一套训练 recipe：同一超参、同一训练步数、同一 checkpoint 选择规则、3 个 seed。不能每个 arm 各自挑最好 checkpoint，否则很容易把选择偏差当成方法有效。

**当前资源：2×A100-80G。**

两张卡的用法是：

- rollout：一张卡跑 world model，一张卡跑 action model，按 episode 批量生成轨迹。
- gate：先跑 1–2 万条 transition，不一上来跑完整矩阵。
- SFT gate：两张卡尝试全参 SFT；同时用同一批数据跑一个 LoRA 对照。

两张 A100 足够冲 gate，但不够舒服地跑完整矩阵。完整矩阵大约是 60 个 SFT run 加 60 遍 online eval；就算统一用 LoRA，两张卡也会很紧，而且 online eval 时 policy serving 还会占一张卡。合理做法是：gate 通过后再租 4 张左右的卡，把 arm sweep 并行压缩到一周内。

**编排方式：不要上重型系统。**

这个规模不需要 Kubernetes / Airflow。用简单文件队列和 JSONL manifest 就够：

- 每条 transition 记录 episode、step、任务、动作、截图路径、HTML 路径；
- 记录 HTML hash、截图 hash、模型版本、采样温度、渲染器版本；
- 后续 filter、SFT、eval 都从 manifest 读。

这样简单、好 debug，也天然形成论文里的可复现性说明。

## 8. Baseline

必须包括强 baseline，否则 reviewer 会认为只是 data cleaning。

命名约定：GPT-5.4 式公共 filter 是所有主 arm 的前置，headline 对比全部在同一过滤后数据池上做；下表 1 的 raw 指 unfiltered，仅用于单独量化 filter 的贡献，主对照里的“raw”锚定在 2（过滤后、不路由）。

1. raw synthetic SFT + online eval
2. success-filtered synthetic SFT + online eval
3. trajectory refinement：SynthAgent / HATS 风格
4. pure grounding / coordinate debias：BAMI / VISTA / inverse-warp 风格
5. coordinate-free raw SFT + online eval：GUI-Actor 风格 element action space，不显式 repair
6. simplified failed-trajectory relabeling：UI-Voyager / AgentHER-HSL 风格；不承诺完整复现 UI-Voyager，因为它依赖成组 rollout 的同屏 fork point
7. generic data valuation：DataMIL / CUPID / influence keep-drop
8. all-repair：所有可疑数据都尝试修
9. all-recollect：所有可疑数据都重采
10. full：repairability-aware keep / repair / recollect + online eval

核心胜负：

- full 必须赢 pure debias，否则只是坐标修正；
- full 必须赢 coordinate-free raw SFT，否则只是 action 表示问题；
- full 必须赢 UI-Voyager / AgentHER 风格 relabeling，否则只是失败轨迹修标签；
- full 必须赢 trajectory refinement，否则只是清洗轨迹；
- full 必须赢 generic keep/drop，否则“可修后保留”没有价值；
- full 必须在 matched real-query budget 下赢 all-recollect，否则只是多用真实数据；
- full 必须在 SFT 后 online evaluation 上仍然赢，而不能只赢 offline click 指标。

recollect 相关结果不要只报一个点，至少画 iso-budget 曲线：

```text
x-axis: real environment queries
y-axis: SFT-after-online success / offline click accuracy
arms: random recollect, all-repair, all-recollect, router-guided recollect
```

这样可以直接回答“真实环境预算应该花在哪里”。

## 9. 证伪条件

以下任何一种结果都要降级或放弃：

1. 错误类型无法稳定标注或预测；
2. 3x3 intervention table 没有对角线优势；
3. repair 对不可修错误也同样有效，说明分类没有意义；
4. recollect 对可修错误总是更好且成本可接受，说明 repair 没必要；
5. generic data valuation 追平 full method，说明 GUI-specific routing 没贡献；
6. coordinate-free raw SFT 追平 full method，说明表示层已经解决主要问题；
7. router 只在注入错误上准、自然错误上不准，说明分类不可泛化；
8. MWM 上有效，但 web / mock / desktop benchmark 上无效，说明只是 Code2Image artifact；
9. offline 指标上升但 SFT 后 online task success 明显下降，说明修 label 牺牲了有用 diversity；
10. MWM-style 数据源无法获得且无法独立复现 offline-hurts/online-helps 现象，AAAI 版本应降级或转投。

## 10. 推荐标题和一句话

建议标题方向：

- **Repair or Recollect: Calibrating Synthetic GUI Trajectories for Policy Training**
- **When Should Synthetic GUI Trajectories Be Fixed Instead of Recollected?**
- **Repairability-Aware Data Admission for Synthetic GUI Agent Training**

一句话：

> Synthetic GUI trajectories should not be treated as simply good or bad. Some errors are local label errors that can be repaired and reused, while others destroy state or task information and require real-environment recollection.

## 11. 当前定位

这个 paper 的创新不是“新 framework”，而是一个具体研究对象：

> **synthetic GUI trajectory 的错误可修性，以及真实环境预算约束下的 repair-or-recollect 数据处理决策。**

MWM 是必测案例，但不是问题边界。真正边界是所有把 synthetic / mock / world-model GUI trajectory 当作监督数据的 agent training pipeline。

如果写成 framework，framework 也必须服务于这个研究问题，而不是反过来堆模块。更准确的定位是 **budgeted data-admission protocol**，不是新 agent architecture。

AAAI-27 的现实判断：官方日期是 abstract 2026-07-21、full paper 2026-07-28、supplement 2026-07-31，且 Phase 1 可直接拒稿。要赶 AAAI，只做一层：SFT + offline + online evaluation + iso-budget。RL（含持久性实验与 RL-time buffer gating）、三类 benchmark、多 backbone 全部留给扩展版。

## 12. 参考定位

### synthetic trajectory training

- MWM: How Mobile World Model Guides GUI Agents? arXiv:2605.10347
- MolmoWeb: Open Visual Web Agent and Open Data for the Open Web. arXiv:2604.08516
- UI-Genie: A Self-Improving Approach for Iteratively Boosting MLLM-based Mobile GUI Agents. arXiv:2505.21496
- PhoneBuddy: Training Open Models for Agentic Phone Use. arXiv:2606.23049
- DynaWeb: Model-Based Reinforcement Learning of Web Agents. arXiv:2601.22149
- UI-Oceanus: Scaling GUI Agents with Synthetic Environmental Dynamics. arXiv:2604.02345
- DreamGym. arXiv:2511.03773
- UI-Simulator / UI-Simulator-Grow. arXiv:2510.14969
- MBPO: Model-Based Policy Optimization. arXiv:1906.08253

### trajectory quality / refinement / recovery

- SynthAgent: Adapting Web Agents with Synthetic Supervision. arXiv:2511.06101
- HATS: Hardness-Aware Trajectory Synthesis for GUI Agents. arXiv:2603.12138
- RoTS / GUI-RobustEval: Recovering Policy-Induced Errors. arXiv:2605.29447
- VeriGraph: Towards Verifiable Data-Analytic Agents. arXiv:2606.16603
- OpenClawBench: Benchmarking Process-side Anomalies in Real-world Agent Execution Trajectories. arXiv:2605.29253
- Doctor-RAG: A Failure-Aware Repair Framework for Agentic Retrieval-Augmented Generation. arXiv:2604.00865
- AgentHER: Hindsight Experience Replay for LLM Agent Trajectory Relabeling. arXiv:2603.21357
- UI-Voyager: A Self-Evolving GUI Agent Learning via Failed Experience. arXiv:2603.24533
- GUI-Genesis: Automated Synthesis of Efficient Environments with Verifiable Rewards. arXiv:2602.14093
- OpenComputer: Verifiable Software Worlds for Computer-Use Agents. arXiv:2605.19769
- ISE: An Execution-Grounded Recipe for Multi-Turn OS-Agent Trajectories. arXiv:2606.11520

### GUI grounding / label bias

- BAMI: Training-Free Bias Mitigation in GUI Grounding. CVPR 2026 / arXiv:2605.06664
- VISTA: View-Consistent Self-Verified Training for GUI Grounding. arXiv:2606.14579
- GUI-Actor: Coordinate-Free Visual Grounding for GUI Agents. arXiv:2506.03143
- Code2World: A GUI World Model via Renderable Code Generation. arXiv:2602.09856
- GEBench: Benchmarking Generalizable GUI World Models. arXiv:2602.09007

### policy-aware data selection

- DataMIL: Selecting Data for Robot Imitation Learning with Datamodels. arXiv:2505.09603
- CUPID: Curating Data your Robot Loves with Influence Functions. arXiv:2506.19121
- Quality over Quantity: Demonstration Curation via Influence Functions. arXiv:2603.09056
- DPG: Synthetic Data for any Differentiable Target. arXiv:2604.08423
