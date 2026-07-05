# R2R 日级执行表(2026-07-04 版)

前提:2×A100-80G 自有,主线配置对齐 MWM(Qwen3-VL-8B action model + MobileWorld-html-8B world model + 原 prompt + GPT-5.4 filter/judge),大扫荡周租 4 张卡,两人全职(一人管模型和数据,一人管评测和基建)。AndroidWorld 评测线先在拯救者 Y9000P(Ubuntu 24.04,本机 KVM/SVM)跑通 smoke/full sanity,再把可复现 runner 交给有 KVM 集群的同学放量。三道门:7/10、7/17、7/21,任何一道没过,按 idea 文档 go/no-go 处理。

## 第一段:过第一道门(7/4 六 – 7/10 五)

- **7/4(六)** A100 机器 clone 仓库。先下 MWM 同配置的两个模型(Qwen3-VL-8B、MobileWorld-html-8B)和数据集里的 GUI-agent-main 脚本目录(约 40 GB),156 GB 完整数据包挂后台过夜,顺手读两个 "other" license。今天必须发出去的两件事:GPT-5.4 的 API 预算申请(先按 pilot 量)、同学 KVM 集群档期/接入方式确认——这两件有等待期,晚一天后面全卡它。拯救者本机只作为 AndroidWorld runner 开发和 sanity 机。
- **7/5(日)** 翻 GUI-agent-main 和论文附录 D,把 rollout 的两个 prompt 和 judge prompt 换成 MWM 原文;确认渲染几何是否真是 1:1。起两个 vLLM 服务(一卡一模型),跑通第一条真轨迹——不求质量,求链路通。在这台机器上跑渲染确定性测试,和 Mac 上的结果对上,gate 第二项(双机零漂移)即完成。
- **7/6(一)** 修 rollout 暴露的问题(动作解析、终止、渲染失败率),试采 500–1000 条看质量。数据集清点:transition 数对不对 80,221。AndroidControl / GUI-Odyssey / AITZ 今天切分区(recollect 半 / eval 半),split 文件提交进仓库。OS-Genesis 下载加三项核对(泄漏、重叠、license)。
- **7/7(二)** 放量采 pilot,目标 1–2 万 transition(两卡约一天)。同时写 AndroidControl offline eval 脚本,拿论文里 base model 的数字校准,确认 eval 没写错。
- **7/8(三)** GPT-5.4 过滤 pilot 数据(API,几小时)。过滤后数据当晚开两卡 FSDP 全参 SFT(filtered-raw arm)。
- **7/9(四)** 训完跑 offline eval,看两件事:step/click 是否比 base 掉、click 坐标有没有 x≈499 式坍缩。同一份数据加跑 LoRA 对照(为全线 LoRA 铺路)。今天是第一段唯一的缓冲日。
- **7/10(五)【gate 1】** 三项验收:闭环出数据、双机渲染零漂移、掉点方向复现。全过:定下 7/18 起租 4 张卡一周,继续;差一样:资产原封转 ICLR,停。

## 第二段:注入、router、3x3(7/11 六 – 7/17 五)

- **7/11(六)** 注入管线开跑:四类错误按比例注入 pilot 数据,产出 router 训练集和 3x3 的九组数据。特征表全列跑批,OCR/detector 从今天起常态化跑在所有渲染截图上。
- **7/12(日)** 3x3 的九个小规模 LoRA SFT 在自有两卡上滚动(一天多滚完)。自然错误标注启动:抽 300–500 条,两人按预注册决策树标 keep/repair/recollect,每天一两小时,标到 7/16。
- **7/13(一)** 评测线先在拯救者开工 AndroidWorld:确认 `/dev/kvm`、emulator、ADB/gRPC、AndroidWorld 5-task smoke,打通从 AndroidWorld state 到 A100 policy endpoint 再到 JSONAction 执行的闭环。模型线跑 3x3 的 offline eval。
- **7/14(二)** 3x3 出表看对角线。AndroidWorld runner 工程化:task list、seed、max_steps、retry、日志 jsonl、失败截图、README 和 config.yaml 固化,能让同学只改 policy URL/并行数就跑。论文骨架开写——方法和相关工作两节不依赖实验,先动笔。
- **7/15(三)** router bake-off:注入集训 LR / XGBoost / 小 MLP,审计集上比 per-class recall(recollect 类权重最高),当天定分类器和阈值。repair 错误类型转移矩阵出第一版。拯救者跑 20–30 task 子集稳定性测试,把 runner 包和最小结果样例发给同学预检集群环境。
- **7/16(四)** AndroidWorld 在拯救者跑单 emulator 116-task full sanity(可隔夜),测 flakiness、定统一重试策略;同学 KVM 集群同步做 2–4 emulator 小并行 smoke。router 在自然错误审计集上出 accuracy 和标注一致性数字。
- **7/17(五)【gate 2】** 3x3 对角线成立才继续,不成立转 ICLR。同时同学 KVM 集群要能跑 8–16 个模拟器并行压力测试;如果只有拯救者单机可用,AndroidWorld 主结果降级为小规模 sanity,完整 online 留 ICLR。

## 第三段:大扫荡(7/18 六 – 7/24 五)

- **7/18(六)** 租的 4 张卡到位。rollout 补量到约 5 万 transition,GPT-5.4 全量过滤(全额 API 预算今天前批下)。五个主线 arm 的数据各自生成,recollect 从真实池按预算抽、记账自动走。
- **7/19(日)** 主线 15 个 SFT(5 arms × 3 seeds,LoRA)在 6 张卡上滚动;OS-Genesis 的 9 个 SFT 排队跟上。
- **7/20(一)** offline eval 全线出数。AndroidWorld online eval 在同学 KVM 集群开始滚动——它是今后五天的瓶颈,自有一张 A100 固定做 policy serving,其余卡继续 SFT;拯救者只做失败复现和 runner 调试。
- **7/21(二)【abstract 截止 + gate 3】** AAAI 注册标题和摘要(无论实验跑到哪都注册)。online eval 管线此刻必须在正常出数,否则按 go/no-go 只留 abstract 或放弃。
- **7/22(三)** iso-budget 的 36 个 SFT(4 arms × 3 budgets × 3 seeds)排卡滚动。实验节开始填 offline 数字。
- **7/23(四)** 主线 online 结果陆续齐,做 headline 判断:offline 掉点修回多少、online gain 保住没有。
- **7/24(五)** iso-budget 的 online 点位跑完大头。MWM-Diffusion 无 DOM audit 插空跑;时间不够先砍 MiniWoB++,再砍 diffusion audit——主线 claim 不依赖这两个。

## 第四段:收尾与写作(7/25 六 – 7/31 五)

- **7/25(六)** 全部评测收口,flaky 任务补重试。iso-budget 曲线、3x3 表、转移矩阵、router 指标出终版图表。
- **7/26(日)** 全文成稿一版,对着第 9 节证伪条件逐条自查。
- **7/27(一)** 打磨与合规检查(匿名、页数、引用格式)。第二个缓冲日。
- **7/28(二)【全文截稿】** 提交。
- **7/29–7/31** 补充材料:代码、审计集、prompt 原文、split 文件、manifest 说明,7/31 交。

## 弹性规则

全程只有两个整缓冲日(7/9、7/27)。任何环节超一天,按这个顺序砍:MiniWoB++ → diffusion audit → OS-Genesis online 压到 raw/full × 3 → iso-budget 预算点 3 减 2。seeds 3 不能减。若只有一人全职,评测线(AndroidWorld 集群)必须外援,否则 7/21 过不了。
