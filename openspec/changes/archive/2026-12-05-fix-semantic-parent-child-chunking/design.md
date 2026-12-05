## Context

问题动机见 [proposal.md](./proposal.md)，行为契约见 [specs/document-ingestion/spec.md](./specs/document-ingestion/spec.md)。

当前项目约束：
- Markdown 解析器（`src/rag_demo/parsers/markdown.py`）按现有主规范仅输出 `SegmentKind.HEADING` 和 `SegmentKind.PARAGRAPH` 两种片段，围栏代码和管道表格以完整块原文保留在 `PARAGRAPH` 片段中。
- PDF 解析器（`src/rag_demo/parsers/pdf.py`）不提取标题（`heading_path=()`），遇到超过 400 字符的句末即切段，并为每段保留所在页码 `page`。
- `ChunkingSettings`（`src/rag_demo/config.py`）已声明 `parent_target_chars=1200`、`parent_max_chars=2000`、`child_target_chars=320`、`child_overlap_chars=60`、`semantic_enabled=True`、`semantic_break_percentile=88`、`semantic_window_chars=180`。
- `Embedder`（`src/rag_demo/embedding/provider.py`）已支持批量请求、退避重试和基于内容哈希的本地向量缓存。

## Goals / Non-Goals

**Goals:**
- 将“无标题 PDF / 长章节多段聚合”和“单段超长正文拆分”统一到章节组生成父块（`_split_group_to_parents`）同一条语义分块管线。
- 真正启用 `semantic_window_chars`，用一次批量向量计算加最大距离递归切分产出话题内聚且严格满足 `parent_max_chars` 的父块，并保护围栏代码与管道表格。
- 消除中文拼接多余空格、中文硬截断、短块合并越界、PDF 跨页页码丢失和纯标题孤立块问题。
- 将父块切子块改为句子边界优先与句级重叠，同时保持对无标点文本的平滑回退。

**Non-Goals:**
- 不修改 Markdown/PDF 解析器输出契约，不新增配置字段或第三方依赖。
- 不修改 Milvus/MySQL 存储 schema、入库流程（`ingestion.py`）及检索/重排模块（`retrieval/`），例如召回侧注入 `breadcrumb` 或改造 `_apply_budget` 均不在本次范围内。

## Decisions

### 1. 语义分块触发点上移到“章节组 -> 父块”层级
- **决策**：在 `_split_group_to_parents(group)` 中先计算整组非空正文（含段间空行）的总长度。
  - 若总长度 `<= parent_max_chars`：直接合并为一个父块，完全不调用 `embedder`。
  - 若总长度 `> parent_max_chars`：在 `semantic_enabled=True` 且 `embedder is not None` 时，统一进入组级语义切分；若关闭语义切分、无 `embedder` 或 `embed_texts` 抛出异常，则回退到结构切分（按段/按句打包）。
- **原因**：既满足“结构边界优先、短章节零向量开销”的约束，又让无标题 PDF 和长章节多段正文真正进入语义切分，彻底消除原先 `_split_oversized` 被句切分短路的死代码问题。
- **备选方案**：保留仅在单段 `> parent_max_chars` 时调语义切分并移除句切分前置短路。该方案无法解决 PDF（400 字符一段、无标题）机械凑父块的问题，因此放弃。

### 2. 纯标题孤立组过滤
- **决策**：在 `_group_segments`（或 `_split_group_to_parents` 入口）中，如果某个分组全部由 `SegmentKind.HEADING` 组成且不含任何正文片段（例如 `# 一级标题` 紧跟 `## 二级标题`），不为其生成独立父块和子块。其层级信息已由解析器保存在后续正文片段的 `heading_path` 中。
- **原因**：纯标题块不包含实质证据，单独入库会浪费向量/BM25 召回名额；若整篇文档确实只有标题没有任何正文，则保持文档内至少可处理或交由既有空结果流程处理（实际仅当组后紧跟更深/同级标题时过滤纯标题组，避免把全文档唯一短标题误清空，或统一要求父块包含正文内容——按 spec 场景“外层标题紧跟子标题及正文”过滤无正文的外层纯标题组）。

### 3. 语义比较单元（`semantic_window_chars`）与结构块保护
- **决策**：为超限分组构造有序的语义单元列表 `list[_Unit]`，每个单元记录 `text`、`page`、`protected`（是否受保护结构块）以及与前驱单元的自然连接符（段间 `"\n\n"` 或段内按语言拼接）。
  - **结构块识别（不改解析器契约）**：在分块器内部通过轻量文本特征识别围栏代码块（首尾为 ` ``` ` 或 `~~~` 围栏）和管道表格（多行包含 `|` 且第二行为表头分隔线如 `| --- |`），标记为 `protected=True`，整块保留不走语义分句。
  - **普通正文分句与聚窗**：更新分句正则以兼容中英文常见句末标点（包括句点后接空白加大小写英文或汉字，同时避免拆断 `3.14` 这类小数）；将同段内的短句按 `semantic_window_chars` 合并为窗口单元，避免单句过短导致向量噪声和冗余 API 调用。
  - **超长受保护块**：若单个代码/表格块本身超过 `parent_max_chars`，按换行符 `\n` 拆分为符合上限的子单元，不按句号切分。
- **备选方案**：修改 `markdown.py` 重新引入 `CODE`/`TABLE` 枚举值。这与主规范 `Markdown 片段的输出类别`（仅 `heading` 和 `paragraph`）冲突，因此选择在分块器侧轻量识别。

### 4. 单次批量向量化 + 最大距离递归切分 + 精确长度合并
- **决策**：
  1. 对分组内所有单元一次性调用 `embedder.embed_texts([u.text for u in units])`，计算相邻余弦距离 `distances[i] = 1.0 - cosine(v[i], v[i+1])`（复用 `Embedder` 的内容哈希缓存）。
  2. **话题初切**：计算 `threshold = _percentile(distances, semantic_break_percentile)`。仅当 `max(distances) > min(distances)` 时，在 `distance >= threshold` 且 `distance > 0` 的位置形成初步话题切点；若所有距离相等则跳过百分位初切，避免逐句切碎。
  3. **超限递归切分（零额外向量调用）**：对任一超过 `parent_max_chars` 的单元区间 `[start, end)`，直接复用已算好的 `distances`，在该区间内选取余弦距离最大的内部边界进行二分（同分时优先靠近区间中点），递归直到每个区间长度均 `<= parent_max_chars`。若单个原子单元仍超上限，回退到按句/按行/按空白切分。
  4. **短块双向合并（修复越界）**：`_merge_short` 合并前用实际拼接函数计算合并后的真实长度（含分隔符），严格验证 `len(joined) <= parent_max_chars`；除向前合并偏短前块外，末尾若残留低于阈值的极短碎片也尝试并入前一块。
  5. **中英文自适应拼接**：相邻片段若连接边界为汉字或中文标点则直接拼接，仅在 ASCII 词边界之间补空格，段落间保留 `"\n\n"`。

### 5. 父块与子块的精确页码追踪
- **决策**：
  - 构造父块时，记录组成该父块的所有单元及其在父块正文中的字符区间 `(start, end, page)`。
  - 父块 `page_start` 取该父块内第一个非零 `page`（无则取 0），彻底摆脱原先整组共用第 1 页的错误。
  - 切分子块时，根据每个子块在父块正文中的起始字符偏移，在区间映射表中查出对应页码赋给 `Child.page`（回退为父块 `page_start`）。

### 6. 父块切子块改用句子边界与句级重叠
- **决策**：`_split_parent_to_children` 先将父块按段落和句子拆分为有序原子句（保留字符偏移以支持页码映射）。
  - 按 `child_target_chars` 依次装入完整句子生成子块；若单句本身超过 `child_target_chars`（如无标点长串或长代码行），则对该单句使用现有边界查找 + 长度切分作为回退。
  - 相邻子块重叠时，从前一个子块末尾按完整句子向前累计，直到加入下一句会超过 `child_overlap_chars`（且确保下一子块起始句下标严格大于当前起始句，避免死循环）。若单句回退分支无法按句重叠，则按词/字符重叠回退。

## Risks / Trade-offs

- **[长无标题 PDF 首次入库耗时与向量调用量增加]** → 通过 `semantic_window_chars=180` 将句级向量数压缩至窗口级，并复用现有 `Embedder` 的本地内容哈希缓存；短章节（`<= parent_max_chars`）完全不调用向量服务。
- **[正则识别表格/代码块的边缘格式误差]** → 仅识别标准围栏（` ``` ` / `~~~`）与带分隔行的管道表格，覆盖 CommonMark/GFM 主流写法；即便某非标准块未命中保护规则，也只会按普通正文语义切分，不会丢失正文。
- **[无标点或极长单句输入触发回退]** → 递归切分与子块切分均保留按行/按空白/按长度兜底，保证不违背 `parent_max_chars` 与 `child_target_chars + child_overlap_chars` 约束，且与既有边界测试兼容。
- **[存量已入库 PDF 仍保留旧分块和旧页码]** → 不做自动后台重索引；用户在需要更新时重新上传同名文档即可自动覆盖替换。
