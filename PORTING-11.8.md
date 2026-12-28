# 11.8（x99-d3）移植说明 — `nemochonk-v100x2` 分支

## 来源与许可

- 引擎：[rayced84/ninfer-mistral-2xv100](https://github.com/rayced84/ninfer-mistral-2xv100) @ `b4b2b44b1`
  （基线 iamwavecut/ninfer-all `0c54e9c`，2026-12-22；改动集中在 `src/` 20 个文件，
  见其 `MODIFICATIONS.md`：45 → 74 → 105 → 126 → 140 tok/s 的逐项增益）。
- 许可：引擎 Apache-2.0；模型权重受 Mistral 5 Ecosystem Open-Weight License 约束（商用前阅读）。
- 本分支相对 rayced84 原版的改动仅限：`v100/serve.sh` 旋钮可环境覆盖 + numactl 可选、
  新增 `v100/serve-x99d3.sh`、本文档。**未动任何引擎源码**，保证与上游 140 tok/s 配置可逐位对照。

## 与原机器的硬件差异（决定预期折扣）

| 项 | rayced84 机器 | 11.8（x99-d3） | 影响 |
|---|---|---|---|
| 卡间互联 | 2× V100 SXM2 16G **NVLink** | 2× V100 SXM2 16G **PCIe Gen3 x16 P2P，无 NVLink** | `NINFER_EXCHANGE_DIRECT=1`（74→91 那档）在 P2P 上未验证：可能可用但更慢，也可能不稳。对照跑 0（host RAM 路由，对应原机 81.5 tok/s 档） |
| CPU | 2× E5-2697A v4，32 物理核 AVX2 | 1× E5-2698B v3，16C/32T AVX2 | CPU 专家计算路径核数减半 |
| 内存 | 62G DDR4（运行时占用 ~55G） | 128G DDR3-1866（4 通道） | 容量充足；带宽约为对方 1/3，是 CPU 专家路径的主要折扣来源 |
| 驱动 | 550.163.01 | 580.178.04 | 无碍（ninfer-all 官方 V100 报告即 580.178.04 + CUDA 12.9） |
| CUDA | 12.8 | 待核实（Strata 构建树用 12.6） | `v100/build.sh` 强制校验 `release 12.(8|9)`，不满足需装 CUDA 12.8/12.9 toolkit（CUDA 13 不能编 V100） |

预期：140 tok/s 是 NVLink + 双路 DDR4 的数字；11.8 上大概率明显缩水。参照系是现有
Strata IQ3_S 基线 decode ~106–110 tok/s（专家命中 97%，GPU0 SM 88–93%）。A/B 用同机同问对照。

## 构建（11.8 上操作，按工作流约定用完清理）

源码不长期留在服务器：从 GitHub 拉本分支到临时目录（如 `~/ninfer-nemochonk-src/`），
构建产物留下用于部署测试；实验结束后服务器侧清理，补丁/结论拉回 Mac
`~/Documents/GitHub-Projects/Strata-experiments/<日期>-<主题>/` 记录。

```bash
# 0) 工具链核实
nvcc --version        # 需要 release 12.8 或 12.9；不满足则安装对应 toolkit
ninja --version && cmake --version
nvidia-smi topo -m    # 记录 P2P 拓扑；P2P 可用性以运行时 cudaDeviceCanAccessPeer 为准

# 1) 取源码（浅克隆本分支即可）
git clone --depth 1 -b nemochonk-v100x2 git@github.com:chuanzai/ninfer-V100xN.git ~/ninfer-nemochonk-src

# 2) 媒体静态源（FFmpeg/dav1d/MbedTLS，一次性）
cd ~/ninfer-nemochonk-src && scripts/fetch-media-sources.sh

# 3) 构建（sm_70；机器空闲时 JOBS 可调大）
v100/build.sh         # 产物：build-v100/apps/ninfer-serve
```

## 模型下载

官方 v4 产物（WaveCut，53.8 GiB，rayced84 实测所用同一文件）：

```bash
hf download WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --local-dir /Models/nemochonk
# 磁盘预留：模型 53.8 GiB + 构建目录；11.8 根分区已用 50%，注意余量
```

## 运行与 A/B

```bash
# 先停 Strata（两者争抢双卡与内存，不可同跑）：
sudo systemctl stop strata-nemochonk-nano-95b-iq3s

v100/serve-x99d3.sh /Models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
# OpenAI 兼容 API：http://127.0.0.1:8000/v1
```

对照旋钮（每轮只动一个）：

| 旋钮 | 默认 | 对照值 | 目的 |
|---|---|---|---|
| `NINFER_EXCHANGE_DIRECT` | 1（P2P 直连试跑） | 0 | P2P vs host RAM 路由，验证无 NVLink 时的交换路径 |
| `NINFER_TP_CPU_THREADS` | 16 | 32 | 物理核 vs SMT |
| `NINFER_LENT_TIER` | 1 | 0 | 并发稳定性模式（见下） |

测完恢复 Strata：`sudo systemctl start strata-nemochonk-nano-95b-iq3s`。

## 已知限制（上游原样）

- **单并发**。`--max-concurrency 2` 总量 ~148 tok/s，但两个 ~80K token 长读并发会
  `cudaErrorIllegalAddress` 崩溃，原因未找到，头号嫌疑 `NINFER_LENT_TIER`。
  需要并发时用 `NINFER_LENT_TIER=0`（代价约 1.2 tok/s，未在上游验证，11.8 上需实测）。
- 调优参数针对原机器；11.8 上 tensor-split 4,5、`--max-context 131072` 等可再调
  （128G 内存下上下文可尝试放大）。
- 只测过 Mistral 5 Nano；上游 NInfer-all 自动化测试在 rayced84 修改后未重跑。

## 验证清单（模型下载好后执行）

1. 工具链：nvcc 12.8/12.9 就绪？P2P 拓扑记录（`nvidia-smi topo -m`）。
2. `v100/build.sh` 通过（sm_70，Ninja）。
3. 单流 greedy：decode / prefill tok/s，与 rayced（140 / 924）及 Strata（106–110）对照。
4. `NINFER_EXCHANGE_DIRECT` 1 vs 0；`NINFER_TP_CPU_THREADS` 16 vs 32。
5. 质量抽查：T=0 greedy 与非投机输出一致；自建 60 题（或复用 Strata 侧题集）对拍。
6. 稳定性：单并发长跑 + `NINFER_LENT_TIER=0` 并发 2 长读是否仍崩。
7. 结论写入 `Strata-experiments/<日期>-nemochonk-ninfer-v100x2/README.md`，服务器临时树清理。
