# 论文2 AC-MPC 改进实践（DRL v2）：神经代价图 + 可微 MPC + PPO/MPVE

> 对应论文：A. Romero, E. Aljalbout, Y. Song, D. Scaramuzza, **"Actor–Critic Model Predictive Control: Differentiable Optimization Meets Reinforcement Learning for Agile Flight"**, *IEEE Transactions on Robotics* 42, 2026, pp. 673–, DOI [10.1109/TRO.2025.3644945](https://doi.org/10.1109/TRO.2025.3644945)；工作区 `论文2.pdf`。
> 对应代码：`pv/acmpc.py`、`scripts/train_acmpc.py`、`scripts/run_mission.py --controller acmpc`；模型 `models/acmpc_policy.pt`（部署，best_iter=10）、`models/acmpc_nominal.pt`（标称代价图消融）；训练日志/曲线 `results/acmpc_training/`；25轮结果 `trials_acmpc_01..25`、`results/trials_100_summary.json`、`docs/TRIALS_100.md`。
> 本文件说明：论文2要求 → 本仓库如何逐项实现 → 训练与消融 → 真实25轮结果/对照 → 与论文差异/局限。

## 1. 为什么做这次改进

上一版 DRL（`DRL-SAC`，见 `DRL_PRACTICE.md`）是纯 model-free actor：19维视觉几何+遥测→3层MLP→三维速度。真实25轮虽然25/25成功、最终落点中位6.26cm，但暴露两个问题：
1. 下降段跟踪明显弱于解析控制：下降 RMSE **0.383 m**（原方法0.135、MPCC0.272），接近<0.25m用时10.49s（仅19/25轮在下降段达到），策略保守/迟缓，靠共享终端粗-精+盲降兜底才把落点拉回厘米级；
2. 纯MLP策略没有显式动力学/约束结构，sim-to-real与可解释性弱。

论文2的核心思想正是解决这个问题：**把可微 MPC 作为 actor 的最后一层，用 RL 学习 MPC 的二次代价矩阵/线性项**，让策略同时拥有（i）MPC 的模型先验、在线预测与输入约束，（ii）RL 的任务级长时程优化/探索能力。我们据此实现 **AC-MPC（DRL v2）**，替换/升级上一版纯 MLP DRL，并在相同任务、相同感知/终端下做25轮真实闭环验证。

## 2. 论文2要求与本仓库实现逐项对照

| 论文2要求/组件 | 本仓库实现（`pv/acmpc.py`、`scripts/train_acmpc.py`） | 与论文的差异/说明 |
|---|---|---|
| 神经代价图：观测→每步对角 Q_k、线性 p_k，保证正定/有界 | `CostMap`：21维观测→192输出 = 每步 Q_k(6)+R_k(3)+p_k(6)+r_k(3)（N=10步）+终端 P(6)+p_N(6)；Q/R/P 用 **sigmoid** 映到 [0.05,20]/[0.05,20]/[0.1,60] 正下界；线性 p/r 用 **tanh** ∈[-1.5,1.5]/[-1,1] | 网络隐藏2×192（论文2×512）；论文线性项也用 sigmoid [0.1,1e5]；本任务状态物理量级/稳定性需要，线性项允许有符号并有界，二次权重范围适配。**对角参数化**（论文 V-B 消融证明对角最佳，Cholesky/Full 难学；本实现直接采用对角，未重复消融）。 |
| 神经网络输出 Q(s_k),p(s_k) 作为 MPC 代价参数 | `CostMap.forward` 输出 Q_k,R_k,P,p_k,r_k,p_N，送入 `DiffMPC` | 代价定义在误差坐标 z=x−x_ref、输入偏差 w=u−u_ref 上（数学上等价于绝对坐标二次+线性项，数值更稳定）。 |
| MPC 作为 actor 最后一层（可微 MPC，支持控制输入约束） | `DiffMPC`：状态 x=[e_n,e_e,h,v_n,v_e,v_d]；输入 u=[v_n,v_e,v_d] 速度命令；动力学为视觉伺服一阶速度环：`v_{k+1}=a v_k+(1−a)u_k`、`e_{k+1}=e_k+Δt(v_t−v_{k+1})`、`h_{k+1}=h_k−Δt v_{d,k+1}`；N=10、Δt=0.04、τ=0.16；输入约束 `|u_n|,|u_e|≤0.95`、`|u_d|≤0.45 m/s`；代价展开为30维box-QP，H/f由代价权重解析构造，**25步（训练）/40步（部署）展开FISTA投影梯度**求解，梯度经H/f/迭代反传到CostMap | 论文用 diffMPC[31]（Amos等）与四旋翼推力/角速度动力学；本任务控制接口是 PX4 Offboard 速度，故 MPC 模型用与训练环境一致的视觉伺服速度环模型；**仍是可微优化层+输入约束+学习代价矩阵**，不是把 MPC 当黑盒。未实现论文的 rotor-level thrust 约束（这里直接约束速度输入）。 |
| Actor-Critic：PPO-clip 策略梯度，Gaussian 探索 N(diffMPC,Σ)，部署用确定性 MPC 输出 | `ACMPCPolicy.forward`：`a_mean=clip(u0/[1,1,0.5],±1)`；训练 `a_raw~N(a_mean,σ²)`、`logp` 高斯；PPO clip=0.2、GAE(γ=.99,λ=.95)、4 epochs、minibatch256、lr_actor=3e-4、lr_critic=5e-4；部署 deterministic=True 直接输出 u0；含可学习 `log_std`（初值0.15） | 论文用 PPO [122] 与 Gaussian 探索；本实现从零编写 PPO 并让梯度穿过可微 MPC；动作输出经同一 `action_to_velocity` 契约。 |
| Critic 价值函数 | `ValueCritic`：10维物理状态 [e/3,h/4.5,v/1.5,v_t/1.2,h_des/4.5,desc] →256×2→1；从 actor 观测解析提取（与部署同源） | 论文 critic 用完整四旋翼状态/旋转矩阵；本任务 critic 用物理相对状态（视觉估计得到的 e/h/v 与视觉派生 vt_ref/h_des/phase），奖励只依赖这些物理量，满足 Markov 性且便于 MPVE 预测状态复用。 |
| **MPVE**：用 MPC 预测的 H 步状态/动作做价值扩展（Eq.8/9，TD-k trick） | `predicted_rewards`：把 MPC 预测 `x_pred[0..H]`、`U[0..H−1]` 转成与 env 同形式的稠密+终端奖励（H=4步，0.16 s；终端按 h_next≤2.06、误差分档；含训练用连续终端误差惩罚）；`critic_state_from_pred` 构造预测状态；TD-k 目标 `T[k]=r_k+γ(1−done_k)T[k+1]`，`T[H]=V(s_H)`；value loss = `MSE(V(s),ret_GAE) + 0.5·mean_{t=0..H−1}(V(ŝ_t)−T[t])²` | 论文 Eq.9 对所有 t=0..H−1 求均值，使用 TD k-trick；本实现完全同形式（H=4）；预测奖励不含视觉丢失项（模型无法预测丢帧）；MPVE 权重0.5。 |
| 探索噪声与策略方差 | 可学习 log_std 向量（3维），初值0.15归一化动作单位（≈0.15m/s水平、0.075m/s垂直）；训练后期约0.148；未随状态变化 | 论文 PPO 学习 Σ；本实现状态无关可学习方差，简化但有效；消融显示实验初期较大方差/noisy rollout 反而伤性能。 |
| 训练任务/奖励 | 训练仿真 `VisualDrlEnv`（一阶速度环、延迟、噪声、丢帧、世界系扰动、目标速度0.20–0.31、宽锁定分布）；环境原始奖励 + 训练用 `−60·final_err` 连续终端惩罚（原分级奖励<0.12m无梯度；仅训练用，评测仍用原始任务指标） | 论文奖励是 gate progress/collision/body-rate；本任务奖励是跟踪+高度+effort+动作增量+视觉丢失+终端误差；属于任务适配。 |
| 鲁棒性/域随机化/OOD | 训练随机化 τ0.13–0.28、执行延迟、图像噪声/丢帧、世界系扰动；真实 PX4 闭环验证模型失配（PX4实际速度响应比模型慢、东西向不对称） | 论文有 wind gust/动力学参数变化/OOD/BEM高保真评测；本工作未做系统风扰/参数扫描，**真实PX4 25轮作为 sim2real 检验**；列为局限。 |
| 可解释性/值函数-MPC代价关系/统计显著性 | 未做；采用对角参数化与标称代价初始化 | 列未来工作。 |

## 3. 模型、求解与训练细节

### 3.1 可微 MPC 构造
- 误差动力学（目标速度 `v_t` 取观测中视觉派生并滤波后的 `vt_n_est,vt_e_est`，高度参考 `h_des` 与下降标志 `desc`）：
  `v' = a v + (1−a)u`，`e' = e + Δt v_t − Δt v'`，`h' = h − Δt v_d'`；`a=e^{−Δt/τ}=e^{−0.25}=0.7788`。
- 参考 `x_ref,k=[0,0,h_des,k,v_tn,v_te,v_d,ref]`，`h_des,k=h_des−0.24·Δt·k·desc`，`v_d,ref=0.24·desc`；`u_ref=[v_tn,v_te,v_d,ref]`；误差状态 `z_k=x_k−x_ref,k`、输入偏差 `w_k=u_k−u_ref` 满足齐次线性动力学 `z_{k+1}=A z_k+B w_k`。
- 代价 `J=Σ_{k=0}^{N−1}[z_kᵀdiag(Q_k)z_k+p_kᵀz_k+w_kᵀdiag(R_k)w_k+r_kᵀw_k]+z_Nᵀdiag(P)z_N+p_Nᵀz_N`。
- 令 `U∈R^{30}` 为 N 步控制序列；`z_k=A^k z_0+S_k U`；展开得 `J=½UᵀHU+fᵀU+const`，H/f 由 Q/R/P/p/r 通过 einsum 可微构造；H 对称化+1e-5I；box 约束 `l≤U≤u`。
- 求解：FISTA 加速投影梯度（步长 `1/λ_max(H)` 取 detached；投影=clamp），`U←clip(Y−step·(HY+f),l,u)`；25/40次迭代；最终 `u0=U[:3]` 经 `action_to_velocity` 语义映射为归一化动作；梯度经 FISTA 迭代、`H/f`、`Q/R/P/p/r` 反传到代价图网络。FISTA 是展开式近似，不是论文 diffMPC 的隐式/定制求解器；优点是实现透明、可微、CPU快。

### 3.2 神经代价图与初始化
- 网络：obs21→192 ReLU→192 ReLU→192 输出；`Q/R/P` sigmoid、`p/r/p_N` tanh；`obs21 = obs19(DRL视觉特征) + [descending_flag, h_des/4.5]`；obs19 的 `vt_est` 与训练/部署均使用相同 0.8/0.2 EMA+限幅，`prev_cmd` 置0（AC-MPC 不依赖上一指令）。
- 标称初始化：最后一层 bias 设为标称 tracking-MPC 权重 Q=[2.5,2.5,1.2,.15,.15,.25]、R=[.8,.8,.8]、P=[12,12,6,.5,.5,.6]，p/r/p_N=0；最后一层权重 N(0,0.0005) 小随机→初始策略≈标称MPC（使 PPO 在强先验上学习，而非从随机代价挣扎）。
- 训练过程实际观察：PPO 从 iter1 的探索扰动（误差短暂 .065）逐步学习：iter3 .0584 → iter5 .0469 → iter6 .0409 → iter8 .0378 → iter9 .0358；**best iter10**（聚合 score=20·strict−60·err+0.1·return 最大）在40个留出种子：交接误差 **0.0659→0.0329 m（−50.1%）**、平均回报 **−6.97→−0.74**、成功/严格成功均100%；iter12 末端误差回升至 .0551（PPO 后期精度波动），故按验证集选 best iter10 而非最后一个。MPVE loss 2.40→约1.08–1.27、critic loss 22.1→约1.5–1.9，说明 critic 与 MPC 预测的 H 步价值一致性增强。

### 3.3 训练超参数（`models/acmpc_meta.json`）
- rollout_steps=2048，iterations=12（24 576 env steps），PPO epochs=4、minibatch=256；lr_actor=3e-4、lr_critic=5e-4；γ=0.99、λ=0.95、clip=0.2、ent_coef=0.001、vf_coef=0.5；MPVE coef=0.5、H=4；MPC iters=25（训练）/40（评估部署）；初始 std=0.15；训练奖励终端误差惩罚60；总耗时约 **613 s（10.2 min，CPU 4线程）**。
- 训练曲线：`results/acmpc_training/training_curves.png`；逐迭代日志 `results/acmpc_training/acmpc_log.csv`；每次迭代检查点 `results/acmpc_training/checkpoints/actor_iterNN.pt`。

## 4. 真实 PX4 SITL 25 轮结果（AC-MPC，DRL v2）

- 试飞记录：`acmpc_v1_test`（旧/小模型：成功，最终0.046 m，下降RMSE0.124 m，终端入口0.097 m）与 `acmpc_v2_test`（最终模型：成功，最终0.069 m，终端入口0.031 m）；pilot 不计入25轮。
- 正式25轮：`trials_acmpc_01..25`；预检异常/重试记录见 `results/acmpc_trial_notes.json` 与 `results/diagnostics/`：`trials_acmpc_02`、`trials_acmpc_08` 首跑预检姿态未稳定（yaw未落入带），脚本在解锁前识别并自动归档重试成功；`trials_acmpc_04` 首跑在 **search 阶段**（AC-MPC尚未接管）因约2.5s控制循环停顿导致PX4 Offboard超时、物理坠落（`failed_search`，Gazebo h=-0.29m而PX4遥测仍4.14m），首跑归档 `trials_acmpc_04_first_attempt_search_stall*`，主机空闲时重跑成功（0.1095m，计入25轮）；补跑首试还遇一次预检未稳定（`trials_acmpc_04_preflight_attempt_1827.log`）。
- 汇总（成功轮次；均值±标准差；中位/范围）：
  - 成功：**25/25（100.0%）**
  - 最终落点：**0.077 ± 0.051 m（中位 0.076；范围 0.018–0.234；P95 0.159）**
  - 下降段 RMSE（4.1→2.0 m）：**0.119 ± 0.023 m（中位 0.122；范围 0.080–0.169；P95 0.155）**
  - 终端段最大水平误差：**0.164 ± 0.053 m（中位 0.172；范围 0.055–0.267；P95 0.235）**
  - 接近至<0.25 m：**3.36 ± 0.09 s（中位 3.35，范围 3.16–3.60）**
  - 最大倾角：**8.24 ± 2.20°（中位 8.95，范围 0.98–9.20）**
  - 随车阶段最大水平偏差：**0.079 ± 0.051 m（中位 0.076；范围 0.022–0.234；P95 0.159）**
  - 指令抖动：**0.0651 ± 0.0058 m/s**
  - 单步求解：**6.44 ± 0.66 ms（中位 6.33，范围 5.20–8.07）**
- 与上一版 DRL-SAC、MPCC、原方法的完整四方法对照、逐轮表、误差预算、Pairwise统计见 [TRIALS_100.md](TRIALS_100.md)；图 `results/trials_100_comparison.png`、`results/analysis_100/`。

### 4.1 相对上一版 DRL-SAC 的改进（真实25轮）
- 最终落点：DRL-SAC 均值 8.16 cm/中位 6.26 cm → AC-MPC 均值 **7.71 cm/中位 7.56 cm**，P95 19.81→15.91 cm；MW p=0.8462，Cliff δ=+0.03。
- 下降段跟踪：RMSE 0.383 → **0.119 m**；MW p=<0.0001，Cliff δ=+1.00；接近至<0.25 m：10.49 → **3.36 s**（n=19→25）。
- 终端段最大水平误差：0.246 → **0.164 m**；终端入口误差（h≈2.06m）0.200 ± 0.116 m → 0.135 ± 0.059 m；盲降入口（h≈0.80m）0.022 ± 0.014 m → 0.024 ± 0.014 m。
- 控制/代价：最大倾角 7.32→8.24°；指令抖动 0.0765 ± 0.0116 m/s→0.0651 ± 0.0058 m/s；单步求解/推理 1.10→6.44 ms（AC-MPC 每步解25/40次FISTA box-QP，高于纯MLP推理，但仍远小于感知~100ms；实时性可接受）。

### 4.2 相对原方法/MPCC 的位置
- 最终落点：原方法 6.72 cm、MPCC 9.18 cm、AC-MPC **7.71 cm**；三者中位 6.20/6.24/7.56 cm。AC-MPC vs 原方法 MW p=0.6139（δ=-0.08）；vs MPCC p=0.9690（δ=-0.01）。
- 下降 RMSE：原方法 0.135 m、MPCC 0.272 m、AC-MPC 0.119 m；AC-MPC vs 原方法 p=0.1624、vs MPCC p=<0.0001。
- 终端最大水平误差：原 0.079、MPCC 0.286、AC-MPC 0.164 m；接近至<0.25m：原 6.28、MPCC 3.85、AC-MPC 3.36 s；倾角：原 9.95、MPCC 9.25、AC-MPC 8.24°；单步计算：MPCC 6.21、AC-MPC 6.44 ms。
- **结论**：① 相对上一版 DRL-SAC：AC-MPC 显著降低下降 RMSE（0.383→0.119 m, p<.0001）、终端最大误差（0.246→0.164 m, p=.0038）、接近时间（10.49→3.36 s, p<.0001，25/25轮）、高度 RMSE（0.147→0.053 m）、指令抖动（0.0765→0.0651 m/s）与实测加速度（0.830→0.391 m/s²）；DRL-SAC 倾角更低（7.32 vs 8.24°）。最终落点均值/P95 描述性改善（8.16→7.71 cm；P95 19.81→15.91 cm）但 MW p=.846 不显著、中位 6.26→7.56 cm 略高。② 相对原方法：AC-MPC 接近更快（3.36 vs 6.28 s）、高度/加速度/倾角更优；下降 RMSE 0.119 vs 0.135 m（p=.162，不显著但描述性更好）；原方法终端最大误差更小（0.079 vs 0.164 m, p<.0001）、抖动更低（0.0488 vs 0.0651 m/s）、最终落点均值/中位/P95 更小（最终 p=.614 不显著）。③ 相对 MPCC：AC-MPC 下降/终端/接近/高度/抖动/加速度/倾角均更优（p≤.03），最终落点均值/P95 更小但 p=.969 不显著，单步求解6.44 vs 6.21 ms相近。**没有单一方法全面最优；AC-MPC 的模型先验+学习代价机制是论文2核心，整机最终落点仍受共享终端、模型失配、PX4执行延迟与sim2real影响。**

## 5. 论文2要求完成度与诚实边界

**已完成的核心要求**：
1. 神经代价图（每步对角 Q_k,R_k,p_k,r_k + 终端 P,p_N，正定/有界、192维输出）✔
2. 可微 MPC 作为 actor 最后一层（线性动力学、N=10、box 输入约束、展开可微求解、梯度反传到代价图）✔
3. Actor-Critic PPO（Gaussian 探索、clip、GAE、critic、确定性部署）✔
4. **MPVE**（H=4 步 MPC 预测状态/动作奖励、TD-k 目标、value loss 加入 MPVE）✔
5. 对角二次参数化、标称代价初始化、MPC 输入约束 ✔
6. 真实 PX4 SITL 25 轮闭环验证与四方法同任务对照 ✔
7. 开源代码、权重、训练/评估日志、图表、答辩文档 ✔

**与论文2的差异/未完成项（答辩必须主动说明）**：
- **MPC 模型不是完整四旋翼推力/角速度动力学**：本任务控制接口是 PX4 Offboard 速度，故用一阶速度环+相对运动模型；论文是 rotor-level thrust/body-rate 模型与 Agile Flight 竞速任务。差距：未体现姿态动力学/推力约束；但保留了“可微优化层+学习二次代价+输入约束”的核心机制。
- **非末层 diffMPC[31] 定制求解器**：本实现用展开 FISTA box-QP；梯度为展开近似，训练中观察到一定方差（iter12误差回升），用验证集选best_iter10缓解；未来可换隐式微分/精确QP层。
- **观测是特征级**（视觉几何+遥测），非原始图像端到端；与上一版DRL相同边界。
- **未做论文的完整消融/鲁棒性实验**：未做 Cholesky/Full 矩阵消融（直接采用论文对角结论）、未做 wind gust/动力学参数扫描/BEM高保真评测、未做值函数-MPC代价关系与可解释性分析；真实PX4部署是 sim2real 验证，但工况仍仅直道0.25 m/s、无风扰/变速/转弯。
- **奖励适配**：训练奖励额外加−60·final_err（仅训练）解决<0.12m分级奖励无梯度；评测/成功判据不变；论文奖励为竞速奖励，不可直接比较。
- **真实25轮结果**：以 `TRIALS_100.md` 实测为准；AC-MPC 并非在所有指标都优于原方法/MPCC，按结果诚实分析（见第4节/报告）。

## 6. 复现命令

```bash
cd ~/px4_vehicle_mission
# 训练 AC-MPC（约10分钟/CPU 4线程；输出 models/acmpc_*.pt, results/acmpc_training/*）
python3 scripts/train_acmpc.py --rollout-steps 2048 --iterations 12 --epochs 4 --minibatch 256 \
  --lr-actor 3e-4 --lr-critic 5e-4 --std-init 0.15 --eval-episodes 30 --mpc-iters 25 \
  --terminal-err-penalty 60 --eval-every 1
# 单轮 AC-MPC
bash scripts/run_single_trial.sh acmpc demo_acmpc 1
# 25轮
bash scripts/run_batch_trials.sh acmpc 25 trials_acmpc 1
# 四方法汇总/分析/图/报告
python3 scripts/analyze_trials.py          # 已含 trials_acmpc_ 前缀
python3 scripts/aggregate_100_trials.py
python3 scripts/analyze_100_deep.py
python3 scripts/make_trials_100_figure.py
python3 scripts/make_100_report.py
```
