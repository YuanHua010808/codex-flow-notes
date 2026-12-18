# Codex Flow Notes

用交互式流程图跟踪数据从输入到输出的变化，结合源码解释每一步的计算和资源分配。每篇笔记列出版本、硬件和运行假设，方便对照自己的部署。

## 大模型推理

### [DeepSeek V4 Flash 的七种 KV 缓存与块分配](./deepseek-v4/kv-cache/)

一次预填充 4096 个 token，为什么会用到 2849 个块 ID？沿着 SWA、C4 主压缩器、Indexer 和 C128 四条路径，查看中间张量的维度、精度和分页方式。交互图可以改变输入长度，观察跨过压缩和分页边界时的变化。

[打开交互图](https://yuanhua010808.github.io/codex-flow-notes/deepseek-v4/kv-cache/deepseek-v4-kv-flow.html) · [查看高清长图](./deepseek-v4/kv-cache/deepseek-v4-kv-flow.png) · [阅读 PDF](./deepseek-v4/kv-cache/deepseek-v4-kv-flow.pdf)

适用示例为 Ascend A3、vLLM v0.25.1、vLLM-Ascend v0.25.1rc1，采用 W8A8 和 32 的全局块大小。

### [DeepSeek V4 压缩器 State 按需分配补丁](./deepseek-v4/sparse-state/)

沿用上面的 4K 示例，CPU 块池测试中单请求首次预填充从 2849 个物理块 ID 降至 309 个。提供一键应用、回滚和验证脚本，说明非对齐分块、异步回收与 Mooncake 的适用条件。补丁默认关闭，尚待 A3 真机验证。

## 许可

仓库原创内容采用 [MIT 许可证](./LICENSE)。引用的第三方项目及资料遵循各自的许可证。
