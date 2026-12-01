## Why

MarkdownIt 已提供块边界和标题级别。分块器只用标题来划分章节，对列表、表格、引用和代码采用相同的正文处理逻辑。精简解析器可以去掉逐类翻译 token 的映射，同时保留检索引用所需的完整章节路径。

## What Changes

- **BREAKING**：直接调用 `parse_markdown` 时，顶层标题的 `kind` 为 `HEADING`，其余收录块统一为 `PARAGRAPH`。此前按 `LIST`、`TABLE`、`QUOTE` 或 `CODE` 筛选结果的调用方需要调整。
- 删除 Markdown token 到细分类别的映射表，沿用库识别的顶层块边界。每个块独立保留原文和顺序，嵌套内容只收录一次。
- 保留各级标题、片段的章节路径及文档统计，使分块后的引用仍能区分不同章节下的同名小节。

## Capabilities

### New Capabilities

### Modified Capabilities

- `document-ingestion` 增加 Markdown 片段仅输出标题和正文两种类别的约定，明确类别合并后的边界和来源信息。

## Impact

改动集中在 Markdown 解析器和直接断言片段类型的测试。沿用现有 MarkdownIt 配置、共享文档模型及分块入口。历史入库数据无需迁移。
