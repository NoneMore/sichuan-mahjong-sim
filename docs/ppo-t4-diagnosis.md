# Colab T4 上的 packed PPO：Inductor 之后还在等什么？

**长训练先用现有 Inductor；编译后优先查注意力反向及其相邻的缓冲区操作，不建议首先给整个 Optimize 套 CUDA Graph。** 同一台 T4 上，满池稳态从 4.719 降到 3.471 s/轮；固定真实数据的完整 Optimize 从 1.012 降到 0.654 s。编译后，长批次再做静态图回放只省 1.9%。但短任务有相反的选择：这次从空缓存启动，约需 **225 轮**才抵消额外启动时间。

最有区分力的实验是用 Nsight Compute（NCU）把 GPU 核心由约 1.56 GHz 降到 585 MHz，同时确认显存仍在约 5 GHz。相同长批次中，self-attention 反向慢 **2.45 倍**，融合后的 SwiGLU 前向只慢 **2%**，大张量填充几乎不变。前者对核心域敏感，后两者主要受数据移动约束；整轮既非单纯缺算力，也非所有 kernel 都跑满带宽。

## 1. 真实训练与启动代价

同一 Colab VM，Tesla T4（TU104，SM 7.5，40 SM，4 MiB L2，14912 MiB 可见显存，ECC 开启，70 W），2 vCPU，Linux 6.6.159+，驱动 580.82.07，Python 3.13.18，PyTorch 2.14.1+cu130，Triton 3.8.0，NumPy 2.4.6，NCU 2025.3.1。原生包来自 `prebuilt-6e5dce544934`，bootstrap 校验完整提交 `6e5dce5449348fdc724d1b72d1c0c3d90db68e22`；benchmark 从该提交导出，VM 无 Git checkout，JSON 的 `git_rev` 因此为 `unknown`。

沿用 [RTX 2070 诊断](ppo-hardware-diagnosis.md) 的蒸馏 Small 权重（SHA-256 `0ca583579e0169197ddda2e6749811bb1a7a5cf23001b7817311406442084d01`）、seed 7、完整历史、128 局/并发/rollout batch、模式 50/25/25、8 快照每轮发布、B=256、2 epochs、KL=0.02、FP16 AMP、长度分桶、packed、fused AdamW、rollout CUDA Graph。OMP/MKL 各 1 线程。**只切换 Optimize 的 `torch_compile`**。各 1 次 Critic warmup + 12 次 PPO，主比较不挂 profiler，取满池 PPO 8–12，统计单位为迭代。

| 配置 | PPO 8–12 秒 | 均值 / 中位 s | Rollout / Optimize 均值 s | 逐轮平均局/s | 峰值 allocated / reserved MiB |
|---|---|---:|---:|---:|---:|
| Eager | 4.944, 4.410, 4.345, 5.557, 4.340 | 4.719 / 4.410 | 0.920 / 3.506 | 27.38 | 1100 / 2784 |
| Inductor | 3.346, 3.326, 4.005, 3.323, 3.357 | 3.471 / 3.346 | 1.041 / 2.181 | 37.07 | 1021 / 2566 |

- 均时之比 **1.36× E2E、1.61× Optimize**。编译后 Optimize 占 62.8%，Rollout 30.0%，其余 7.2%。显存分配峰值仅占可见容量约 6.8%，reserved 约 17.2%；不是容量瓶颈。
- 主实验先 eager 后编译，平均有效行 4516 / 4470，轨迹不完全相同；两者 `verify-history` 均通过 13 次提交。另按相反顺序各重跑一次，只剖析末轮。取该次未剖析的满池 PPO 8–11，eager / 编译为 4.941 / 3.517 s，Optimize 3.654 / 2.243 s，Rollout 1.019 / 1.013 s。没有证据把主实验 0.121 s 的 Rollout 差额归因于编译。两次同 VM，非独立硬件样本。
- 主实验完整调用 62.776 / 327.044 s；编译组前两轮 132.798 / 150.476 s。按 `额外启动 = (327.044 − 13×3.471) − (62.776 − 13×4.719)` 得 **280.5 s**，含首次捕获、编译和启动噪声，不是编译器内部计时。除以 1.248 s/轮约 225 轮，改用稳态中位差约 264 轮。沿用同一缓存、另启进程重跑时前两轮仍为 61.54 / 73.37 s，不要假设持久化缓存能消除启动成本。
- 以本轮均速线性估算，128 轮 eager / 编译约 10.1 / 12.1 分钟，322 轮 25.3 / 23.3 分钟，770 轮 60.6 / 49.2 分钟。短调试优先 eager，长任务尽量让一个进程持续训练。非长期实测，未计 Arena 和断线。

## 2. 区分 CPU 提交与设备执行

从主实验 eager 的末态（`rl_last.pt` SHA-256 `dacd5b40e0d870beaa3d6e7d3e6969c66b438e45ab401ebd2f66705ff3c03f46`）按 [check_ppo_amp.py](../scripts/check_ppo_amp.py) 固定 32 局 4N，得到 1496 行。与满池不同，此处用同一份 rollout 交错计时，恢复模型、优化器、scaler，固定 shuffle，排除首次编译。

| 完整 Optimize，含 reference、更新和评估 | 同序五对观测 s | 中位 s |
|---|---|---:|
| Eager | 0.993, 1.163, 1.224, 0.989, 1.012 | 1.012 |
| Inductor | 0.655, 0.775, 0.641, 0.644, 0.654 | 0.654 |

五对均更快，中位之比 **1.55×**。验证轮 Actor/Critic 各 12 次尝试，两个模式均无跳步；首 minibatch 梯度余弦约 0.999990 / 0.9999996，两 epoch 参数增量余弦约 0.999990 / 0.9999985。预更新 ratio 0.9841–1.0092。不是逐位相同，也不验证长期收敛。

再用 [diagnose_ppo.py](../scripts/diagnose_ppo.py) 在两个后端分别比较直接执行与静态图。取首 epoch 完整 minibatch 按历史事件数排序后的第 0、2、末批（全序列 1391、1483、10575、10586、21578）。前向、反向分图，中间仍在主机验证有限性。固定权重与输入，不做参数更新；不含捕获、换形、clip、step、评估及 reference 预计算。每个后端 7 对交替顺序，每组 6 次并前后同步。下表为 Actor 和 Critic 各自中位数之和，单位 ms。

| 历史事件 / 平均 H | Eager 直接 → 图 | 省时 | Inductor 直接 → 图 | 省时 | 两边均回放时编译省时 |
|---|---:|---:|---:|---:|---:|
| 1391 / 5.4 | 51.67 → 27.87 | 46.1% | 21.93 → 18.24 | 16.8% | 34.5% |
| 10575 / 41.3 | 58.54 → 55.00 | 6.0% | 39.90 → 38.02 | 4.7% | 30.9% |
| 21578 / 84.3 | 95.14 → 91.72 | 3.6% | 67.18 → 65.91 | 1.9% | 28.1% |

两种后端各 42 对差值方向一致，各自图回放梯度余弦 >0.99999，loss 通过 `assert_close`。图减少 Python/autograd、分配、驱动提交和设备启动间隙，并不单独测量 CPU 使用率。**短批 eager 明显受主机提交限制；编译后，中长批的主要限制已在 GPU。** 按 36 对更新、三桶各 12 对，静态回放差额约 `12×(3.69+1.88+1.27) = 82 ms`，只对应约 **+2.4%** E2E 吞吐，且还没有扣除动态 token 数、尾批、padding 和图缓存成本。不是严格上界。

## 3. 硬件上限与实际流量

同卡 CUDA events 测 4096² FP16 copy 和 4096³ `mm(out=...)`，每组 40 次，9 组去前 2 组取中位。两次进程的 copy 均约 **240 GB/s**（有效读写字节），连续 GEMM 为 **19.39 / 17.24 TFLOP/s**。另在 NCU 中采短图作为硬件参照：24 个 4096² FP16 add 达 DRAM sustained peak 84.4%，3 个 4096³ GEMM 达 Tensor 82.8%。短图和持续负载的频率、计量窗口不同；不以瞬时峰值反推整轮 MFU。

### 相同输入：编译后少搬了多少数据？

NCU `--graph-profiling graph`，每批合计 Actor/Critic 各自前反向四张图，7 passes，不清缓存。GB 为十进制。最后一列用计数器字节除以**未剖析**的图时间，是量级估计，非生产全轮带宽。

| 批型 | Eager → Inductor DRAM GB | 流量减少 | Eager → Inductor 折算 GB/s |
|---|---:|---:|---:|
| 短 | 4.095 → 2.818 | 31.2% | 147 → 154 |
| 中 | 8.889 → 6.124 | 31.1% | 162 → 161 |
| 长 | 15.191 → 10.899 | 28.3% | 166 → 165 |

长批流量减少 28.3%，回放耗时减少 28.1%，折算吞吐几乎不变。Kineto 独立记录长批直接执行，kernel 数从 Actor/Critic 838/637 降到 456/391，合计 **−42.6%**。kernel 时长和 80.73 → 53.48 ms，其中 GEMM 17.47 → 17.51 ms、attention 前反向 17.87 → 16.91 ms、独立 Cat 7.17 → 0.006 ms（部分工作并入 Triton）。这些结果支持**融合既少发射又少搬运**，不支持将全部收益解释成 CPU 开销。时长和不是墙钟，不能据此归因某个融合贡献了全部差额。

注意有效 copy 字节和 NCU 物理流量口径不同：控制图 add 逻辑读写 2.416 GB，NCU 计 2.682 GB。不要把 165/240 直接当作硬件带宽占用。默认频率下，长批 Inductor 四图 DRAM、Tensor、SM throughput 按 NCU 时长加权约为峰值的 64%、15%、18%；Eager 约 63%、10%、17%。这只是所选图的近似，其中个别多遍样本甚至报告 1857 MHz（高于本卡 1590 MHz），不把异常频率或 profiler 时长用于生产吞吐计算。

### 控制实验：固定显存频率，压低核心频率

在同一固定长批上分别执行 `--clock-control none` 与 `base`，NCU 自动管理采样时钟。两次按正则筛选的前 50 次 launch 名称和 grid 逐项相同。下表按默认时钟列实际计数器，最后两列为两个设置的同一实例。所选 kernel 显存实测约 4.87–5.08 GHz，核心约 1.55–1.62 GHz → 0.58–0.59 GHz；频率读数有多遍误差。先测两个参照：**add 图 9.80 → 9.82 ms，GEMM 图 9.08 → 19.78 ms**。后者核心实际约 1.34 → 0.59 GHz，符合计算密集型对照的预期。

| 长批 Actor 实例（NCU ID） | DRAM % | Tensor % | 活跃占用 % | 就绪 warp/调度器 | 长记分牌 % | 默认 → 低频 µs | 慢几倍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| self-attention F（2） | 37.2 | 21.5 | 36.6 | 0.64 | 15.7 | 301 → 764 | 2.54× |
| self-attention B（40） | 52.8 | 18.0 | 24.9 | 0.31 | 21.8 | 928 → 2276 | 2.45× |
| SwiGLU 融合前向（3） | 86.6 | ≈0 | 91.5 | 0.30 | 86.7 | 178 → 182 | 1.02× |
| SwiGLU 融合反向（35） | 86.0 | 0.1 | 89.8 | 0.85 | 73.1 | 302 → 403 | 1.33× |
| 128×256 GEMM，grid 1×117（36） | 80.9 | 30.3 | 24.6 | 0.11 | 33.1 | 197 → 266 | 1.35× |
| 融合 RMSNorm 梯度（37） | 87.2 | ≈0 | 91.1 | 0.23 | 80.2 | 91 → 113 | 1.24× |
| RMSNorm 分块归约（38） | 80.7 | ≈0 | 85.9 | 0.24 | 79.2 | 60 → 83 | 1.40× |
| 大块 uint8 fill（39） | 80.5 | ≈0 | 76.0 | 0.05 | 0.0 | 225 → 227 | 1.01× |
| squeeze/stack（41） | 82.6 | ≈0 | 94.2 | 0.10 | 95.7 | 142 → 139 | 0.98× |

- **带宽**：SwiGLU 前向、fill、stack 的 DRAM 达到同卡流式 add 的水平，核心降频约 63% 几乎不影响时间。更值得减少字节，而不是提高算术峰值。融合反向、归约和该 GEMM 对核心频率仍有反应，存在混合限制。没有独立调低显存频率，不能声称测得带宽弹性。
- **延迟与并行度**：长记分牌是活跃 warp 等待 L1TEX 读依赖的比例，不是墙钟停顿。stack 的 95.7% 伴随高带宽，不是“纯随机访存延迟”的证据。未单独测出 L1/L2/DRAM 各级延迟。编译后 RMSNorm 归约示例为 450 blocks、1.41 waves，不能照搬 [2070 eager 的 3-block 结论](ppo-hardware-diagnosis.md)。该 GEMM 仅 2.92 waves，但同机大 GEMM 也只有约 25% occupancy，后者 Tensor 却达 83%；occupancy 本身不是目标。
- **注意力**：反向有 38.4 waves，SM active 98.8%，并非 grid 太小；但 issue active 26.3%，barrier 15.0%、wait 19.9%，仅 0.31 个就绪 warp/调度器。降频响应接近核心频率比，说明依赖核心域的指令、同步和调度值得优先研究，**不代表 Tensor Core 饱和**。尚未分离寄存器、共享内存、指令序列、变长 tile 空转的贡献。
- **整图交叉检查**：长批四图 NCU 时长和 51.83 → 87.95 ms，流量 10.90 → 11.35 GB；剔除异常频率的 Critic 前向后，其余三张分别慢 1.65–1.79×。处于 add 与 GEMM 对照之间，不能将 2.45× 的局部响应推广到整个 Optimize。
- **功耗与温度**：主实验近似取最后活跃样本前约五轮，eager / 编译核心频率中位数约 1553 / 1290 MHz、温度 64 / 80°C；采样不与阶段对齐。反序重跑约 249 s 中，449 个 `nvidia-smi` 样本有 173 个显示 SW Power Cap Active，但累计计数仅增 58792 µs，两者口径不一致；软件/硬件 thermal slowdown 累计增量均为零。能确认频率变化、出现过功耗限制，不能量出由功耗造成的损失，更不能认定热降频主导。

## 4. 优先级和可验证的收益预算

反序重跑末轮开启现有阶段计时。编译组 4507 行、各 36 次更新，历史事件和候选均无 padding；3.657 s 中 Optimize 2.284 s（两路 update 1.827 s，reference + evaluate 0.319 s，collate 0.091 s），Rollout 1.002 s，commit 0.303 s，发布 0.066 s。两路 check 共 0.216 s、clip + step 0.503 s，均可能含之前 GPU 工作的等待，不能当作可直接删除的 CPU 时间。必须保留 backward 前有限性检查和独立 scaler。

1. **先按任务长度选择现有后端**。约 225 轮以上优先测试 Inductor；短任务先解决冷启动和重启代价。对 322 轮任务，若额外启动减半，即可再省约 140 s，超过静态训练图理想外推的 26 s。实际启动成本依赖 VM、缓存和版本。
2. **编译后优先做 self-attention 反向与相邻 fill/stack 的归因实验**。长批设备时间中，全部 attention 反向占 23.4%，uint8 fill 4.9%，stack 3.4%。[当前实现](../python/mahjong_bc/transformer.py) 调用 ATen varlen efficient attention；相邻发射不证明缓冲区所有权，也不证明可省略初始化。先用独立 attention 回放和分配追踪确认来源，检查 head_dim=24、变长分块、梯度布局。若反向耗时降低 20%，且相邻两类搬运能省一半，则长批设备时间约降 8.8%。以三桶各 12 对估算，若只覆盖长桶至覆盖全部桶且比例相同，约省 **0.07–0.14 s/轮，E2E 吞吐 +2–4%**。这是情景估算，不是已实现的收益。
3. **独立测历史对手碎批与提交 I/O**。编译组 388 批历史请求仅 787 行，选择计时累计 0.627 s（可重叠），环境 step 0.061 s。若保持请求和 RNG 顺序、让真实 Rollout 少 10–15%，约 **+3–5%** E2E。先分离模板换权、图回放、读回等待，再决定是否值得做。commit 同样要先拆分序列化、写盘和同步；不能通过减少提交或降低恢复保证换吞吐。
4. **不优先全量训练图、加宽 batch 或换更高峰值硬件**。2070 的 eager 短批图回放省 42.4%，本机 T4 eager 省 46.1%，但 T4 编译后仅 16.8%，且中长批不足 5%。跨机输入、软件、频率不同，不能把这些比例解释成 GPU 型号的净效应。

上述机会不可直接相加。下一轮以多次独立进程、交替顺序、固定权重和 workload 的稳态 E2E 吞吐提升 ≥5% 且超过配对噪声为投入门槛；同时复核梯度/更新、跳步、检查及恢复，分别报告冷启动和按任务长度摊销的时间。

## 5. 复现与证据

按 [Colab 部署](../colab/README.md) 固定上述 prebuilt，上传蒸馏权重和三个脚本。使用 [Tier 3 命令](transformer-performance.md#reproducible-benchmark-commands)，`--ppo-iters 12`，不带 `--with-profile --trace`，分别将 `torch_compile` 设为 `false` 和 `true`，各用独立工作目录和 `--out`。指定新的 `TORCHINDUCTOR_CACHE_DIR` 并在同一 VM 复用。反序阶段检查直接调用相同 `run.train`，`ProfileOptions(skip=12, iterations=1, trace=False)`，路径独立。

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/content/cache
run=/content/false/ppo-unprofiled
python scripts/check_ppo_amp.py "$run" --games 32 --repeats 5 --torch-compile --packed-only
for mode in --no-inductor --inductor; do
  python scripts/diagnose_ppo.py "$run" time 0 2 -1 "$mode"
  # Run trace -1 in a separate empty directory per mode using absolute paths.
done
```

NCU 复用 [2070 报告的 `common` 和 `m`](ppo-hardware-diagnosis.md#5-复现与证据范围)，去掉 `common` 中的 `--clock-control none`，取包含 `sm__cycles_elapsed.avg.per_second` 的整图指标，再追加下列计数器。两种后端均测 `none`，编译另测 `base`；只测已预热的 `cudaProfilerStart/Stop` 区间。kernel 正则依赖本轮生成代码，复测先按 Kineto 的名称、grid、顺序核对，特别是区分 ID 32 的 cross-attention 与 ID 40 的 self-attention。

```sh
m+=,dram__cycles_elapsed.avg.per_second,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct
k='fmha_cutlassB|fmha_cutlassF|triton_poi_fused_cat_mul_silu_silu_backward_split|triton_poi_fused_mul_silu_split|triton_per_fused__fused_rms_norm__fused_rms_norm_backward__to_copy_add|triton_red_fused__fused_rms_norm__fused_rms_norm_backward_31|s1688gemm_fp16_128x256_ldg8_f2f_stages_32x1_nn|triton_poi_fused_squeeze_stack|FillFunctor'
for rate in none base; do
  ncu "${common[@]}" --clock-control "$rate" --metrics "$m" --graph-profiling graph \
    python scripts/diagnose_ppo.py "$run" ncu 0 2 -1 --inductor
  ncu "${common[@]}" --clock-control "$rate" --metrics "$m,launch__waves_per_multiprocessor" \
    --kernel-name-base demangled -k "regex:$k" -c 50 python scripts/diagnose_ppo.py "$run" nodes -1 --inductor
done
```

原始证据已下载至本地 Git 忽略目录 `runs/t4diag/results.tgz`，SHA-256 `caced0d290ccb8e0241f7b622425ffb16739f3564bd4dd05ac7545fe101b78be`。包含 benchmark、两个末轮阶段报告、固定对照、Kineto、NCU CSV、时钟记录和实际运行脚本，不含训练权重。`data/inductor.time` 中旧标签 `eager` 表示该后端的直接执行，文件头 `compiled True`；仓库脚本已改为 `inductor`。样本只覆盖一台 VM 和所选批次，不是全轮硬件计数或跨 T4 的置信区间。
