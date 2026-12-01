## 1. 精简 Markdown 解析

- [x] 1.1 更新 `tests/test_markdown_parser.py` 中依赖旧类别的断言，核对每个片段的类别、原文、顺序与路径，覆盖含嵌套内容的列表或引用、管道表格、代码围栏，以及水平分隔线、HTML 和链接定义。先运行 `uv run pytest tests/test_markdown_parser.py`，确认旧实现的类别与新期望不同。
- [x] 1.2 在 `parse_markdown` 中移除 `_BLOCK_KINDS`，按库提供的顶层块与源行范围提取原文，仅对标题更新级别和章节路径。运行同一组解析测试，确认两种输出类别、原文边界、文档统计及空文档行为通过。

## 2. 验证分块与来源引用

- [x] 2.1 将分别含有“安装指南 > 配置”和“部署指南 > 配置”的正文送入现有分块流程，核对两处正文在父子块中的路径及引用的文件名。复用现有覆盖，缺失的同名小节场景补入回归用例。运行 `uv run pytest tests/test_chunker.py tests/test_ingestion.py tests/test_parser_dispatch.py` 并确认通过。
