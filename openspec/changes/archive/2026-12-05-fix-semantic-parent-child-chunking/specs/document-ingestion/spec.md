## MODIFIED Requirements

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
