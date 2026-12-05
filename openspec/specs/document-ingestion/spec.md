# document-ingestion

## Purpose

Defines how source documents are accepted, parsed, split into retrievable units, vectorized, and persisted, so that uploaded knowledge becomes searchable as a coherent and atomic unit.

## Requirements

### Requirement: Supported document types

The system SHALL accept PDF and Markdown documents for ingestion and MUST reject any other file type with an explicit, user-visible error naming the unsupported type.

#### Scenario: Accepted types are ingested
- **WHEN** a user uploads a file whose extension is `.pdf`, `.md`, or `.markdown` (case-insensitive)
- **THEN** the system accepts the file and starts the ingestion pipeline

#### Scenario: Unsupported type is rejected
- **WHEN** a user uploads a file with any other extension
- **THEN** the system rejects it before parsing and returns an error identifying the rejected type and listing the supported types

### Requirement: Scanned PDF detection

The system SHALL detect PDFs that yield little or no extractable text and MUST refuse to ingest them, reporting that the document appears to be image-based, rather than ingesting empty or meaningless content.

#### Scenario: Image-only PDF is refused
- **WHEN** a PDF's extractable text density falls below the configured minimum threshold
- **THEN** the system aborts ingestion for that document and reports that it appears to be a scanned or image-based PDF requiring OCR

#### Scenario: Text PDF proceeds normally
- **WHEN** a PDF's extractable text density is at or above the configured threshold
- **THEN** the system proceeds with normal parsing

### Requirement: Structural metadata preservation

For every accepted document, the system SHALL preserve provenance metadata sufficient to cite the source, including the document name, and — where available — section headings and page numbers.

#### Scenario: Metadata survives to retrieval
- **WHEN** a passage from an ingested document is returned to a user
- **THEN** the citation includes the source document name and, when available, the page number and section heading path for that passage

### Requirement: Two-level parent-child chunking

The system SHALL split documents into larger parent units and smaller child units, where every child unit belongs to exactly one parent unit, and SHALL retain the parent text so it can be expanded at retrieval time. Consecutive headings without body content MUST NOT produce standalone heading-only parent or child units, while still propagating their heading hierarchy to subsequent body units. Each parent unit and child unit SHALL record the page number corresponding to its own content rather than reusing the first page of an entire headingless document or section group. When a parent unit is split into overlapping child units, the system SHALL prefer complete sentence or paragraph boundaries for both child end boundaries and overlap start boundaries whenever natural boundaries are available.

#### Scenario: Every child has a resolvable parent
- **WHEN** a document finishes chunking
- **THEN** every child unit references a parent unit that exists and whose text is stored

#### Scenario: Parent units respect a size ceiling
- **WHEN** a candidate parent unit would exceed the configured maximum size
- **THEN** the system splits it at the next available boundary so that no parent unit exceeds the configured maximum

#### Scenario: Consecutive headings do not create heading-only units
- **WHEN** a document contains an outer heading immediately followed by a nested subheading and body text
- **THEN** no parent or child unit is emitted containing only the outer heading, and the body unit carries the full nested heading path

#### Scenario: Multi-page documents preserve accurate per-parent and per-child pages
- **WHEN** a multi-page PDF without headings is split into multiple parent and child units across pages
- **THEN** each parent unit records the starting page of the content it actually contains, and each child unit records the page corresponding to its own text rather than repeating page 1

#### Scenario: Child overlap aligns to sentence boundaries
- **WHEN** a parent unit containing multiple sentences exceeds the child target length and is split with non-zero overlap
- **THEN** adjacent child units share overlapping text starting on a complete sentence boundary rather than mid-sentence or mid-word

### Requirement: Semantic boundary preference

The system SHALL prefer section-level structural boundaries (headings) first, and SHALL skip semantic boundary detection for any section group whose total content fits within the configured parent size ceiling. When a section group exceeds the configured parent size ceiling—whether due to multiple paragraphs in a headingless document or long section, or a single oversized plain-text segment—and semantic splitting is enabled with an available embedder, the system SHALL aggregate plain text into semantic windows up to the configured window size (`semantic_window_chars`), compute adjacent embedding distances, and recursively split at the highest-distance topic boundaries so that every resulting parent unit stays within the configured maximum size and short fragments are merged without exceeding that ceiling. Fenced code blocks and Markdown pipe tables MUST be protected from semantic sentence splitting. When semantic splitting is disabled, no embedder is available, or embedding fails, the system SHALL fall back to structural boundary splitting without failing ingestion.

#### Scenario: Structurally bounded documents skip semantic splitting
- **WHEN** every heading-grouped section of a document fits within the configured parent maximum size
- **THEN** no semantic boundary detection embedding calls are performed for that document

#### Scenario: Oversized segments fall back to semantic detection
- **WHEN** a single plain-text segment exceeds the configured parent maximum size and semantic splitting is enabled
- **THEN** semantic boundary detection is actually invoked on semantic windows to choose split points rather than bypassed by greedy character-count sentence packing

#### Scenario: Oversized multi-paragraph or headingless groups split at semantic boundaries
- **WHEN** a headingless multi-paragraph document or a single heading section exceeds the configured parent maximum size and spans distinct topics with semantic splitting enabled
- **THEN** the system invokes embedding on semantic windows, splits parent units at topic transition boundaries, and ensures every resulting parent unit respects the configured maximum size

#### Scenario: Fenced code blocks and pipe tables stay intact during semantic splitting
- **WHEN** an oversized section group contains fenced code blocks or Markdown pipe tables alongside prose
- **THEN** those code blocks and tables are kept as protected structural units rather than split mid-syntax by sentence punctuation

#### Scenario: Embedding failure falls back to structural splitting
- **WHEN** semantic boundary detection encounters an embedding service error
- **THEN** chunking falls back cleanly to structural splitting, completes without raising an unhandled error, and keeps every parent unit within the configured maximum size

### Requirement: Embedding calls are resilient

The system SHALL batch embedding requests within a configurable batch size and MUST retry transient failures with backoff rather than failing the entire ingestion on the first error.

#### Scenario: Transient failure is retried
- **WHEN** an embedding request fails with a retryable error
- **THEN** the system retries with increasing delay up to a configured attempt limit before reporting failure

#### Scenario: Non-retryable failure surfaces clearly
- **WHEN** an embedding request fails with a non-retryable error such as invalid credentials or an unknown model
- **THEN** the system stops retrying and reports the underlying cause in terms of configuration rather than an opaque transport error

### Requirement: Embedding reuse by content hash

The system SHALL cache embeddings keyed by a hash of the embedded content and embedding model, so that re-ingesting unchanged text does not re-invoke the embedding service.

#### Scenario: Unchanged text is not re-embedded
- **WHEN** text whose content hash and model match a cached entry is submitted for embedding
- **THEN** the cached vector is reused and no embedding request is issued for that text

#### Scenario: Changed text is re-embedded
- **WHEN** text content or the configured embedding model differs from any cached entry
- **THEN** a fresh embedding request is issued and the result is cached

### Requirement: Atomic ingestion

Ingestion of a document SHALL be atomic: content written during a failed or interrupted ingestion MUST NOT become retrievable, and partially ingested documents MUST NOT be visible to retrieval.

#### Scenario: Failed ingestion leaves nothing retrievable
- **WHEN** ingestion fails or is interrupted before completion
- **THEN** none of that document's units are returned by any subsequent retrieval

#### Scenario: Successful ingestion becomes retrievable immediately
- **WHEN** ingestion completes successfully
- **THEN** the document is immediately retrievable, without requiring a restart or a manual visibility step

### Requirement: Document lifecycle management

The system SHALL maintain a registry of ingested documents with their state and unit counts, and SHALL support listing available documents and removing a document along with all of its retrievable content.

#### Scenario: Listing documents
- **WHEN** a user requests the document list
- **THEN** the system returns each ingested document with its name, state, and unit counts

#### Scenario: Removing a document
- **WHEN** a user removes an ingested document
- **THEN** all of its parent and child units cease to be retrievable and it no longer appears in the document list

#### Scenario: Re-uploading the same document
- **WHEN** a document with the same name is ingested again
- **THEN** the system does not leave duplicate retrievable copies of its units

### Requirement: Ingestion progress reporting

The system SHALL expose ingestion progress through distinct stages so that a user can distinguish active processing from a stalled or failed operation.

#### Scenario: Stage transitions are observable
- **WHEN** a document is being ingested
- **THEN** the user can observe progression through parsing, chunking, embedding, and persistence stages

#### Scenario: Failure is reported at its stage
- **WHEN** ingestion fails
- **THEN** the report identifies the stage at which it failed together with an actionable message

### Requirement: Markdown 片段的输出类别

Markdown 解析结果 MUST 仅使用 `heading` 和 `paragraph` 两种类别。顶层标题产生标题片段，其余收录的顶层块各产生一个正文片段。片段 SHALL 按源文件顺序保留统一换行后的块原文、标题级别和当前完整章节路径。

#### Scenario: 不同语法块统一输出为正文

- **WHEN** 一个标题下依次出现独立的列表、管道表格、引用和围栏代码，引用内含嵌套列表，代码中有一行形似标题的文字
- **THEN** 输出一个标题片段和四个正文片段，四段依次保留整份列表、整张表、完整引用和完整围栏的原文，全部继承同一章节路径，嵌套列表只出现一次

#### Scenario: 章节切换后仍可区分同名小节

- **WHEN** 文件先后包含“安装指南”和“部署指南”两个一级标题，各自含有一个名为“配置”的二级标题及一段不同的正文
- **THEN** 两段正文的标题级别均为零，引用的章节路径分别是“安装指南 > 配置”和“部署指南 > 配置”，对应标题片段的级别分别与源标题一致

#### Scenario: 分隔线与可检索的独立块

- **WHEN** 文件包含独立成块的水平分隔线、块级 HTML 和链接定义，各块之间以空行隔开
- **THEN** 解析结果依次包含 HTML 和链接定义两个正文片段，保留标签和链接目标原文，字符数等于这两个片段的文本长度之和
