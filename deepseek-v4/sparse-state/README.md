# DeepSeek V4 压缩器 State 按需分配

[下载一键脚本](https://raw.githubusercontent.com/YuanHua010808/codex-flow-notes/main/deepseek-v4/sparse-state/apply.sh) · [查看脚本和内嵌补丁](./apply.sh) · [CPU 验证程序](./verify.py) · [原始七种缓存流程图](../kv-cache/)

**实验性补丁，默认关闭。** 目标是缓解长预填充时 State 临时占用大量块 ID 导致的抢占。只修改 vLLM-Ascend 的 Python 代码，沿用 A3 压缩算子的并行计算方式。尚未在 NPU 上验证生成一致性、吞吐或抢占次数，也未连接真实 Mooncake 服务。

## 一键应用

需要 Linux、Bash、Git、GNU realpath，以及使用下列源码的运行环境。

| 组件 | 目标版本 |
| --- | --- |
| vLLM | [v0.25.1](https://github.com/vllm-project/vllm/tree/752a3a504485790a2e8491cacbb35c137339ad34) |
| vLLM-Ascend | [v0.25.1rc1](https://github.com/vllm-project/vllm-ascend/tree/9bf964cb4b87c8cd0d6852c41a55b3c29711fa95) |
| 配置 | Ascend A3、DeepSeek V4、全局 block size 为 32，开启混合 KV 管理。示例按 Flash W8A8、BF16、KV auto 计算 |

在 vLLM-Ascend 的 Git 仓库根目录执行。脚本内含全部补丁和单元测试，下载后可以离线使用。

```bash
curl -fL https://raw.githubusercontent.com/YuanHua010808/codex-flow-notes/main/deepseek-v4/sparse-state/apply.sh -o /tmp/dsv4-state.sh
bash /tmp/dsv4-state.sh --check .
bash /tmp/dsv4-state.sh .
export VLLM_ASCEND_SPARSE_COMPRESSOR_STATE=1
```

在同一个终端用原命令重启服务。多机部署需要每个节点使用相同补丁和环境变量。也可以合并应用、开启开关和启动三个动作，将最后的命令替换成你已有的启动脚本。

```bash
bash /tmp/dsv4-state.sh /path/to/vllm-ascend -- bash /path/to/start-vllm.sh
```

脚本只更新指定的源码目录，不安装依赖、不修改 Git 暂存区、不重启已有进程。启动命令的工作目录保持不变。若使用预装 wheel，请先确认服务加载的文件指向已打补丁的源码或由它构建的安装包。可以在服务环境、实际启动目录中检查加载路径。

```bash
python -c 'import vllm, vllm_ascend; print(vllm.__version__, vllm_ascend.__file__)'
```

启用时搜索日志 `DeepSeek V4 sparse compressor state enabled (experimental)`。若出现 `using dense allocation`，表示当前配置回退到了原分配方式。脚本检查 Ascend 的 HEAD 和所有目标文件的内容，vLLM 版本在运行时由插件判断。可重复应用。遇到版本不符、目标文件有其他改动或只应用了一部分时会停止，其他文件的本地修改会保留。

## 4K 实际分配对照

以下是 CPU 源码测试中，单个新请求、无前缀命中、一次调度 4096 个 token 时，同一 vLLM 块池的空闲块数变化。七种缓存共享六组块 ID。

| 块组 | 原始分配 | 开启补丁 |
| --- | ---: | ---: |
| 两组原始 SWA | 256 | 256 |
| C4 压缩 KV 与 Indexer K | 32 | 32 |
| C128 压缩 KV | 1 | 1 |
| C4 主压缩器与 Indexer 的 State | 2048 | 4 |
| C128 主压缩器的 State | 512 | 16 |
| **合计** | **2849** | **309** |

每次这样的预填充少占用 **2540 个物理块 ID**。块表的逻辑长度、预分配的 HBM 池大小、模型权重和压缩结果布局均保持原样。块 ID 的下降比例不能直接换算成整卡显存下降比例或性能提升。多个请求共享 4096 的调度预算时，每条请求都要保留自己的尾部。

## 哪些 State 需要真实块

每条请求独立计算。设本轮结束时的累计 token 数为 E，State 每块容纳 B 个原始 token，窗口宽度为 W。C4 用 B=2、W=8，C128 用 B=8、W=128。沿用滑窗管理器的 W−1 个历史 token 上界，并向外取整到整页。

```text
对于本轮跨过的每个 4096 对齐点和本轮终点 T
    起始页 = floor(max(0, T - W + 1) / B)
    结束页 = ceil(T / B)                   # 不包含结束页
所需新页 = 所有区间的并集 ∩ [旧块表长度, ceil(E / B))
```

- **不足 4K**。首次计算 3001 个 token，C4 取 4 页，C128 取 17 页。随后再算 5 个 token，C4 新取 2 页，C128 复用未填满的最后一页。
- **跨过对齐点**。从 3000 算到 5000，保留 4096 和 5000 两处尾部，C4 新取 8 页，C128 新取 32 页。即便关闭本地前缀缓存也保守保留这些对齐点。
- **异步调度**。缩减新申请的页，旧尾部按已完成的 token 数回收。复用插件已有的 [在途 token 计数](https://github.com/vllm-project/vllm-ascend/blob/9bf964cb4b87c8cd0d6852c41a55b3c29711fa95/vllm_ascend/patch/platform/patch_swa_inflight_free.py)。每个请求单独记录真实页的位置，回收时可以跨过空洞。整条请求的准入预估保守计入已完成尾部、两轮在途计算和可能跨过的检查点。每步实际取块和该步预估共用同一个区间算法。
- **算子读写**。中间空洞使用块池保留的 0 号页。A3 的 [WriteToCacheState](https://github.com/vllm-project/vllm-ascend/blob/9bf964cb4b87c8cd0d6852c41a55b3c29711fa95/csrc/attention/compressor/op_kernel/arch32/compressor_block_vec_perf.h#L831-L859) 跳过 0 号页写入，而 [ReadState](https://github.com/vllm-project/vllm-ascend/blob/9bf964cb4b87c8cd0d6852c41a55b3c29711fa95/csrc/attention/compressor/op_kernel/arch32/compressor_block_vec_perf.h#L903-L950) 依赖实际历史数据。尾部必须有真实页。当前轮仍然并行计算全部投影和压缩结果，没有按 4 或 128 个 token 串行拆分。

## Mooncake 与限制

无外部连接器时可启用。使用外部存储时，仅允许 `AscendStoreConnector` 或 `MooncakeConnectorStoreV1`，后端为 `mooncake`，`use_layerwise=false`、`discard_partial_chunks=true`、`kv_load_failure_policy=fail`。保留原有存取掩码，保存时跳过此前命中的历史空洞，加载时若选中空页则报错。若识别到稀疏 State 组但传输对齐粒度并非 4096，初始化会中止。

MTP 或其他投机解码、PP 大于 1、DCP、PCP、DSA CP、A2/A5、其他全局块大小、关闭混合 KV 管理、其他连接器和远端加载失败后重算都会回退到原分配。不能直接将此方案用于 PD 分离的 MooncakeHybridConnector。切换版本或自行修改算子后，应重新核查 0 号页读写和历史窗口。

## 验证与回退

在已应用补丁的可信源码上执行。CPU 验证程序会提取并执行两个仓库中的 Python 定义，建议使用 Python 3.12。

```bash
python3 verify.py /path/to/vllm /path/to/vllm-ascend
```

10 项 CPU 测试覆盖真实块池和六组分配的对照、窗口边界、交错请求、在途回收、前缀复用、外部命中、存储掩码和配置回退。验证程序用占位类型代替设备 dtype，使用模拟的调度事件，不加载完整推理引擎。安装完整依赖后，可在 vLLM-Ascend 根目录运行补丁内的 8 项单元测试。

```bash
python -m pytest -q tests/ut/core/test_sparse_compressor_state.py
```

上机先用相同模型、固定输入 token ID 和贪心解码，对比开关前后的输出 token ID。覆盖 3001、4095、4096、4097、8193 长度，多请求交错、长前缀重复命中和取消后重新提交。启用 Mooncake 时使用独立测试缓存，确认清空本地缓存后远端回读仍能得到相同结果。随后固定并发量与输入分布，对比抢占次数、首 token 延迟、每秒 token 数和块池使用率。若输出有差异，先关闭开关并重启。

```bash
export VLLM_ASCEND_SPARSE_COMPRESSOR_STATE=0
# 如需撤销源码补丁，在停止使用该源码的服务后执行
bash /tmp/dsv4-state.sh --revert /path/to/vllm-ascend
```

## 许可

脚本外壳、验证程序和说明沿用仓库的 [MIT 许可证](../../LICENSE)。脚本内针对 vLLM-Ascend 的代码变更和单元测试采用 [Apache-2.0](./LICENSE-APACHE-2.0)，原项目版权归原作者所有。
