# RTX 2070 上的 packed PPO：硬件瓶颈诊断

**结论：先优化 Optimize 的提交路径和中间张量流量，不要先提高峰值算力或加大训练 batch。** 在本机，Optimize 占迭代时间 70.5%。相同前反向改用静态 CUDA Graph，短历史批次省 42%，中、长批次只省 8%、6%。长批次已经主要在等 GPU，但 GPU 内部并非一种瓶颈：逐点运算与复制接近带宽上限，gather 难以隐藏读依赖，部分归约根本铺不满 SM，注意力反向又是另一种情况。没有证据表明整轮训练受单一算力或显存带宽上限支配。

本报告只诊断 Windows 上的 **packed eager Optimize + CUDA Graph rollout**。不把 [T4/L4 上已有的 Inductor 收益](transformer-performance.md) 当作本机结果。未改训练、优化器、KL、采样、检查或发布逻辑。

## 1. 真实训练：时间花在哪里

`a9fdd13e578f138b57b0ca711c6500c6619aa20c`，Windows 10 19045 WDDM，Ryzen 7 3700X，RTX 2070（TU106，36 SM，8 GiB，115 W），驱动 621.47，Python 3.12.10，PyTorch 2.14.1+cu132，NumPy 2.5.4。报告生成时 Git 显示 dirty，训练代码无差异。使用 [Tier 3 PPO](transformer-performance.md#reproducible-benchmark-commands) 的蒸馏 Small 权重（SHA-256 `0ca583579e0169197ddda2e6749811bb1a7a5cf23001b7817311406442084d01`）。

固定 seed 7、OMP/MKL 各 1 线程、128 局/并发/rollout batch、模式 50/25/25、8 快照每轮发布、完整历史、AMP、长度分桶、B=256、2 epochs、fused AdamW、KL=0.02。1 次 Critic warmup 后 12 次 PPO，只取满池的 PPO 8–12，不把 profiler 时间混入。每轮为一个观测，非独立训练重复。

| PPO | 有效行 | Rollout s | Optimize s | 含提交总计 s |
|---|---:|---:|---:|---:|
| 8 | 4398 | 1.051 | 2.974 | 4.217 |
| 9 | 4398 | 0.916 | 3.022 | 4.134 |
| 10 | 4538 | 1.225 | 3.117 | 4.536 |
| 11 | 4375 | 0.894 | 2.581 | 3.743 |
| 12 | 4483 | 0.875 | 2.628 | 3.691 |
| 均值 | 4438 | 0.992 | 2.864 | 4.064 |

逐轮吞吐均值 31.68 局/s；均时比文档 cu132 的 3.996 s 高 1.7%，小于本次轮间波动。Rollout 占 24.4%，其余 5.1% 包括写盘和发布。峰值 allocated 1101 MiB，reserved 2806 MiB，分别约为物理显存的 13%、34%，不含其他进程和驱动；不是容量告急的迹象。`verify-history` 通过全部 13 次提交。

**另跑同配置，只在末轮开阶段计时**：4.152 s，4504 行，Actor/Critic 各 36 次更新。Optimize 2.933 s，其中两路 update 合计 2.413 s，reference 0.134 s、evaluate 0.299 s、collate 0.064 s。有效/实际处理历史事件均为 390652、候选均为 68686，符合 packed 路径。两路 `check` 共 0.320 s，包含等待先前异步工作；[update](../rl/mahjong_rl/training.py) 必须在 backward 前验证有限性，**不能把这段时间全算成可消除的 CPU 开销**。

该轮 Rollout 1.027 s。环境 step 0.043 s，learner pad/transfer 0.037/0.011 s；即便完全消除这三项，按串行相加也仅约 2.2% 的迭代时间。历史对手 8 个，374 批仅 768 行（2.05 行/批），选择时间累计 0.714 s。[历史策略](../rl/mahjong_rl/_rollout_runtime.py) 已走共享图模板和流水提交；[统计](../rl/mahjong_rl/profiling.py) 是各策略计时求和，可能含等待和重叠，并非 0.714 s 独占 GPU 时间。尚未单独量出权重切换、图执行、采样、读回各自的临界路径贡献。

## 2. 受控实验：只改变提交方式，能省多少

用上述未剖析末态（`rl_last.pt` SHA-256 `1cb3576afdd11e7c96fea9e172e582a8ed7465cb58b0b0e476af2f672a6ed2ef`），照 [check_ppo_amp.py](../scripts/check_ppo_amp.py) 新采 32 局 4N，1510 个有效决策。该脚本恢复权重、优化器、scaler，交错比较完整 Optimize：packed 0.886/0.892/0.893 s，padded 1.176/1.181/1.186 s，两路均无跳步。**下文不再拿 padded 当基线**。4N 用于固定输入，不能替代满池 E2E。

[诊断脚本](../scripts/diagnose_ppo.py) 调用生产 `OptimizeBatches`、reference 预计算和 [Actor/Critic 损失](../rl/mahjong_rl/_optimize_runtime.py)。首 epoch 的完整 minibatch 按真实历史事件数排序为 1419、1469、12764、12790、24297，取最短、中位、最长。固定输入、权重和 loss scale，对比 eager 与分别捕获 forward、backward 的图；两边都在中间同步验证有限性。只反传不更新，不含 collation、clip、step、reference、评估、捕获及换形成本。回放 loss 通过 `assert_close`，六组梯度余弦均 >0.99999。静态输入实验不是可直接开启的训练选项。

预热后每对交替顺序，各连续执行 6 次、组前后同步，7 对取中位数。表为每次 ms，合计为两路中位数之和。两个独立进程重做，主表用最后一次。以配对方向一致、超过 10% 作为优先投入该批型的实用门槛，不作显著性检验。

| 历史事件（平均 H） | Actor eager → 图 | Critic eager → 图 | 合计 eager → 图 | 时间减少 | 前一次合计减少 |
|---|---:|---:|---:|---:|---:|
| 1419（5.5） | 22.33 → 12.77 | 18.03 → 10.47 | 40.36 → 23.24 | 42.4% | 43.0% |
| 12764（49.9） | 27.87 → 25.54 | 23.08 → 21.26 | 50.96 → 46.80 | 8.2% | 9.1% |
| 24297（94.9） | 43.26 → 40.68 | 36.49 → 34.43 | 79.74 → 75.11 | 5.8% | 5.1% |

42 个配对差值均为正。短批 Actor 每次省 9.34–10.31 ms，Critic 省 7.27–8.30 ms；长批分别仅 2.16–4.10、1.61–2.77 ms。图同时改变 Python/autograd 调度、分配、驱动提交和设备启动间隙，不能进一步拆成纯 Python 或纯 WDDM 成本。中长批下降很少，反驳了“只要 CPU 发得够快就能解决全程瓶颈”。未测 CPU 全核饱和度，也没有理由把更多 CPU 核直接等同于更快的串行提交。

## 3. 设备上限与硬件证据

同机同进程以 CUDA events 测 FP16 4096² 非原位 copy（读写共 64 MiB，L2 4 MiB）和 4096³ `mm(out=...)`，每组 40 次，丢前 2 组后取 7 组中位：**313.25 GB/s、26.54 TFLOP/s**；另一次 312.95、26.62。是可达到的参照，非理论峰值，也非小矩阵必能达到的上限。

Nsight Compute 2026.4.1，`--graph-profiling graph`，每个批次采 Actor/Critic 各自前、反向共 4 张图。一次只取 DRAM 字节和时间（1 pass），一次同时取多组计数器（7 passes）。

| 批次 | 单遍 / 多遍 DRAM GB | 字节 ÷ 未剖析图时间 GB/s | 相对 copy | 按当前流量以 copy 速率搬完所需时间 |
|---|---:|---:|---:|---:|
| 短 | 3.44 / 3.54 | 148–152 | 47–49% | 11.0–11.3 ms |
| 中 | 8.39 / 8.24 | 176–179 | 56–57% | 26.3–26.8 ms |
| 长 | 13.72 / 13.59 | 181–183 | 58% | 43.4–43.8 ms |

跨测量折算，分母含检查和图间空隙；不是硬件直接报告的全迭代平均带宽。两次流量相差不到 3%。**剩余 42–53% 不是可回收的加速比**：流量不均、计算和访问可重叠，且混合访存不等价于 copy。整图 profiler 时长严重扰动，例如长 Actor backward 单遍 162 ms，超过未剖析整个前反向 41 ms；弃用整图 profiler 时长和以它为分母的整体利用率。保留流量量级，用单 kernel 计数器区分原因。

### 同一长批次内有不同的限制

Kineto 单独记录 eager Actor/Critic，共 838/637 个 kernel，时长和 38.60/34.99 ms。按名称互斥归类：逐点 23.9%、Cat 8.7%、GEMM 21.4%、注意力前/反向 5.6%/19.0%、Norm 输入/前向 9.9%、Norm 参数归约 4.6%、gather 3.0%，其余约 4%。这些只是长批次设备时间的权重，非满池占比。下表是另跑 NCU 的**代表实例**，不是按 kernel 次数平均；同 launch 配置的 cross/self attention 和大小不同的归约再按出现顺序分开采。

| 实例（grid 或特征） | DRAM % | SM % | Tensor % | 活跃占用 % | 就绪 warp/调度器 | 长记分牌 % | L2 命中 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 残差 add，3046 blocks | 81.8 | 18.0 | 0.1 | 92.6 | 0.20 | 88.4 | 33.6 |
| SwiGLU SiLU / 乘，16245 blocks | 63.5 / 76.9 | 37.5 / 21.9 | ≈0 | 94.4 / 94.6 | 0.59 / 0.36 | 68.7 / 81.8 | 49.8 / 30.7 |
| SiLU backward，同上 | 79.2 | 35.2 | ≈0 | 94.5 | 0.58 | 72.2 | 33.0 |
| Cat 向量复制，1152×2 | 73.1 | 3.3 | 0 | 93.6 | 0.04 | 85.4 | 50.0 |
| `vectorized_gather`，485940 blocks | 20.6 | 15.5 | 0 | 34.4 | 0.18 | 68.2 | 96.5 |
| Turing FP16 GEMM `tn`，4×254 | 63.6 | 34.3 | 34.3 | 24.4 | 0.20 | 5.7 | 95.9 |
| Turing FP16 GEMM `nn`，1×254 | 68.5 | 37.4 | 37.4 | 23.7 | 0.13 | 9.9 | 47.4 |
| self-attention backward，3×4×256 | 37.5 | 24.4 | 17.0 | 24.8 | 0.29 | 18.2 | 86.7 |
| RMSNorm 输入梯度，32489 blocks | 40.4 | 42.1 | ≈0 | 83.2 | 0.65 | 11.5 | 38.1 |

DRAM、SM、Tensor 为各自 sustained peak 的 elapsed 百分比，SM throughput 是管线指标，不是 SM 开工比例；活跃占用分母是 active cycles。长记分牌是 active warp 等 L1TEX 路径数据依赖的比例，**不是** DRAM 延迟占墙钟时间的比例。多遍 replay、桌面负载、缓存初态与动态频率造成误差，小 kernel 甚至出现 >100% 的比率，不对这类值作精确解释。

- **带宽**：add、乘、SiLU 反向和复制在高占用下达到 73–82% 峰值，参照本卡约 352 GB/s 理论带宽即约 257–289 GB/s，已达实测 copy 的约 82–92%。这里主要机会是少写、少读，不是再塞更多 warp。仅看记分牌会误判成纯延迟。
- **依赖与延迟隐藏**：大 gather 有 844 waves，L2 高命中、DRAM 仅 21%、issue active 16%、每调度器仅 0.18 个就绪 warp，更符合读依赖/访存并行度不足，而非 grid 太小或 DRAM 跑满。未分离地址计算、L1/L2 服务和实际访问延迟，不能断言是显存芯片延迟。
- **并行度**：`GammaBetaBackwardCUDAKernelTemplate` 对宽 96 的 RMSNorm 权重归约仅 **3 blocks，0.08 wave**，最多用 3/36 个 SM；长序列实例 `sm__cycles_active` 8.2–8.3%、SM throughput 约 6.6%，Kineto 单次约 132 µs。此处即使活跃 SM 内 occupancy 接近满，也无法填满全卡。整个长批这类 kernel 只占 4.6%，不是第一优先级。
- **算力与调度**：两个常见 GEMM 的 Tensor 活跃仅约 34–37%，DRAM 却达 64–69%；不能据此把 Tensor 余量换算为吞吐收益。self-attention 反向有 42.7 waves、SM active 98.6%，不是 grid 不足；但 occupancy 25%、issue active 24.8%，barrier 13.7%、math pipe throttle 12.3%、wait 18.8%，多种等待并存。没有证据支持“纯算力饱和”或“纯 DRAM 饱和”，也未证明具体是寄存器还是共享内存压低驻留。未得到可靠的全轮实际执行 TFLOP/s。

## 4. 下一步与收益预算（推断，未实现）

1. **首先做保持动态 packed 形状的 Optimize 融合试验**。先覆盖 [SwiGLU](../python/mahjong_bc/transformer.py) 的 SiLU、乘和反向中间量，再看残差/Norm、梯度拼接。让同一改动同时减少短批提交和长批读写。优先在支持 Triton 的目标机用已有 `torch_compile` 开关做对照；本机未实测 Inductor，不能照搬 Linux 结果。以 4.064 s 为分母，若动态实现收回静态提交差额的一半（下述约 0.15 s），并在**剩余**约 1.5 s 的中长批图执行中，让约 1/4 的逐点/拷贝时间缩短 20–40%（再省 0.075–0.15 s），则约 **0.23–0.30 s/轮，吞吐 +6–8%**。这是试验预算，非置信区间；融合范围不足、重编译或数值约束都可能使收益归零。
2. **提交优化的独立参照**：按 36 对更新、三桶各 12 对，`12 × (17.12 + 4.16 + 4.64) ≈ 311 ms`，若全收回则 4.064 → 3.753 s，吞吐约 +8.3%；只覆盖短桶约 +5.3%。忽略尾批、动态 token 数、捕获和缓存，且同步微测与真实跨阶段重叠不同，非严格上界。不要与第 1 项相加。优先验证动态图复用率和额外 padding，不为捕获改变 minibatch 顺序、更新次数或有限性检查。
3. **独立检查历史策略碎批**：在固定快照和请求序列下，分开计量模板换权重、图 launch 和流水等待；先尝试减少重复搬运，不合并不同策略的权重或改变 RNG 消费顺序。若真实 rollout 缩短 10–20%，E2E 吞吐约 +2.5–5.1%。投入前需证明临界路径，不以选择时间和代替。
4. **第二梯队**：按长批次设备权重估算，归约加速 2 倍只省该批约 2.3%；注意力反向加速 25% 约省该批 3.8%。先试同语义分层归约或 SM75 attention 调度，再决定是否值得维护专用 kernel。单独加速模拟器、扩大显存、换更高峰值 Tensor 算力均缺乏优先证据。

验收建议：相同 checkpoint/seed 和满池配置，交替多次进程级 A/B，分开报告编译冷启动与稳定期、有效行/事件、显存峰值、重编译、实际提交数和 DRAM bytes；预设稳定期 E2E 吞吐至少 +5% 且超过配对噪声。固定 rollout 复核所选 log-prob、value、梯度、更新差异、overflow、恢复及训练前检查；本轮不验证收敛，不改变训练语义。

## 5. 复现与证据范围

从仓库根用项目虚拟环境，`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。按上文 Tier 3 命令设置 `--ppo-iters 12 --with-profile`，去掉 `--trace`，全局加 `--out runs/hwdiag2/base.json`，工作目录 `runs/hwdiag2/train`（每次换新目录）。第一次切换驱动权限期间的 CUDA 999 中断轮未用；另一次末轮 profiler 与校准有重叠，两者均舍弃。阶段表用单独的 `run.train(..., profiling=ProfileOptions(..., skip=12, iterations=1, trace=False))`，即 benchmark 的第二段；计时、Kineto、NCU 分进程串行执行。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=runs/hwdiag2/train/ppo-unprofiled
python -m mahjong_rl verify-history --run-dir "$run"
python scripts/check_ppo_amp.py "$run" --games 32 --repeats 3
python scripts/diagnose_ppo.py "$run" time 0 2 -1
# In an empty directory, with absolute script/run paths for actor.json and critic.json:
# python /path/to/scripts/diagnose_ppo.py /path/to/ppo-unprofiled trace -1
```

下列为 NCU CLI 参数，需能访问硬件计数器（本机普通进程报 `ERR_NVGPUCTRPERM`，经授权仅采样提权）。`ncu`、`python` 换成实际可执行文件；Git Bash 用数组避免正则被 shell 再解释。目标是同一批次的首个 launch 配置样本，不是所有调用。关注 grid、类型和顺序，不依赖跨版本不稳定的 kernel ID。

```sh
common=(--profile-from-start off --clock-control none --cache-control none --page raw --csv --print-units base)
m=gpu__time_duration.sum,dram__bytes.sum
ncu "${common[@]}" --metrics "$m" --graph-profiling graph python scripts/diagnose_ppo.py "$run" ncu 0 2 -1
m+=,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed
m+=,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active
m+=,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_not_selected_per_warp_active.pct
m+=,lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__cycles_elapsed.avg.per_second
ncu "${common[@]}" --metrics "$m" --graph-profiling graph python scripts/diagnose_ppo.py "$run" ncu 0 2 -1
m+=,launch__waves_per_multiprocessor
ncu "${common[@]}" --metrics "$m" --kernel-name-base mangled --filter-mode per-launch-config -c 1 \
  -k 'regex:fmha_cutlass|layer_norm_kernel|GammaBetaBackward|s1688gemm|elementwise_kernel|CatArrayBatchedCopy|vectorized_gather' \
  python scripts/diagnose_ppo.py "$run" nodes -1
m+=,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct
ncu "${common[@]}" --metrics "$m" --kernel-name-base mangled -k 'regex:fmha_cutlassB|GammaBetaBackward' -c 10 python scripts/diagnose_ppo.py "$run" nodes -1
```

本地原始证据保留在 Git 忽略的 `runs/hwdiag2/`：`base.json`、`profile/iteration-000013.json`、`amp.json`、`clean`/`repeat`、`actor.json`/`critic.json`、`bytes.csv`/`graphs.csv`、`nodes.csv`（262 个实例，表中依次用 ID 80、83/84、184、167、58、82、185、另见 focus、171）、`focus.csv`（self backward ID 7，长归约 3/5/6/8/9）。原始 CSV 含进程日志，从 `"ID"` 表头开始解析。未锁频，WDDM 显示和其他桌面进程仍在运行；计数器只覆盖所选训练批次，未测所有 rollout、eval 和 optimizer kernel，也未通过独立变频分离带宽与核心频率弹性。
