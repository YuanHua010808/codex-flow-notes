# DeepSeek V4 Flash 的七种 KV 缓存与块分配

[在线操作流程图](https://yuanhua010808.github.io/codex-flow-notes/deepseek-v4/kv-cache/deepseek-v4-kv-flow.html) · [查看高清长图](./deepseek-v4-kv-flow.png) · [阅读两页 PDF](./deepseek-v4-kv-flow.pdf) · [查看 HTML 源文件](./deepseek-v4-kv-flow.html)

在 GitHub 打开 HTML 文件后，点击 **Download raw file**，再用浏览器打开下载的文件。输入 1 到 4096 之间的 token 数，可以查看各路张量形状和块数。点击带编号的缓存框，可在计算图和分配图之间跳转。

调度器先从预分配的块池取出块 ID，随后 NPU 按块表写入缓存。第一张图展示原始 KV、压缩 KV、索引键和三种压缩中间状态的生成过程。第二张图展示七种缓存如何分成六组块 ID。

## 示例配置

示例采用 Ascend A3、W8A8、BF16 运行类型、`kv_cache_dtype=auto` 和 `block_size=32`。只计算单个请求首次预填充，假设无前缀命中、MTP、上下文并行或流水线并行。

当首次输入为 4096 个 token 时，按源码推算共需 **2849 个块 ID**。其中两组滑动窗口占 256 个，压缩结果占 33 个，压缩中间状态占 2560 个。实际异步调度的占用还取决于在途批次和历史块回收情况。

![DeepSeek V4 Flash 从输入 token 到七种缓存，再到六组块 ID 的计算与分配流程](./deepseek-v4-kv-flow.png)

## 参考实现

- DeepSeek V4 Flash 的[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)和[压缩器、索引器及注意力计算](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py#L278)
- vLLM-Ascend v0.25.1rc1 的[缓存形状](https://github.com/vllm-project/vllm-ascend/blob/v0.25.1rc1/vllm_ascend/models/deepseek_v4.py#L646)、[块大小](https://github.com/vllm-project/vllm-ascend/blob/v0.25.1rc1/vllm_ascend/models/layer/attention/layer.py#L32)和[分组逻辑](https://github.com/vllm-project/vllm-ascend/blob/v0.25.1rc1/vllm_ascend/patch/platform/patch_kv_cache_utils.py#L59)
- vLLM v0.25.1 的[块回收与分配顺序](https://github.com/vllm-project/vllm/blob/v0.25.1/vllm/v1/core/kv_cache_manager.py#L398)
