#!/bin/bash
# 192.168.11.8 (x99-d3) profile — NemoChonk-Nano-95B-A7B on 2× Tesla V100-SXM2 16GB.
#
# 与 rayced84 原机器的差异（详见 PORTING-11.8.md）：
#   - 互联：PCIe Gen3 x16 P2P，无 NVLink（原机器 NVLink 直连交换占 74→91 tok/s 那一档增益）
#   - CPU：单路 E5-2698B v3 16C/32T AVX2（原机器双路 32 物理核）+ 128G DDR3-1866
#   - 驱动 580.178.04；需要 CUDA 12.8/12.9 工具链（build.sh 强制校验）
#
# 默认值保持 rayced84 原调优配置；以下旋钮可用环境变量覆盖：
#   NINFER_EXCHANGE_DIRECT  卡间交换：1=直连（先按 P2P 试），不稳或更慢则 0=host RAM 路由
#   NINFER_TP_CPU_THREADS   CPU 专家线程：默认 16（物理核数），第二轮可试 32（SMT）
#   NINFER_LENT_TIER        并发 2 长读崩溃（cudaErrorIllegalAddress，嫌疑此开关）→ 置 0 换稳定，代价约 1.2 tok/s
#   CPUS                    taskset 核范围，默认 0-31
set -e
export CPUS=${CPUS:-0-31}
export NINFER_EXCHANGE_DIRECT=${NINFER_EXCHANGE_DIRECT:-1}
export NINFER_TP_CPU_THREADS=${NINFER_TP_CPU_THREADS:-16}
export NINFER_LENT_TIER=${NINFER_LENT_TIER:-1}
exec "$(dirname "$0")/serve.sh" "$@"
