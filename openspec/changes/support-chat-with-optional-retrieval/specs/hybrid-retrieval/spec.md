## MODIFIED Requirements

### Requirement: Dual recall

For document-dependent questions against a populated index the system SHALL perform lexical and semantic recall. General conversation MUST bypass retrieval-oriented rewriting, index inspection, recall and reranking. A lexical execution failure during document retrieval SHALL end the question with a retrieval error.

#### Scenario: Both channels contribute
- **WHEN** a question is submitted for document retrieval against a populated index
- **THEN** the system produces a lexical candidate set and a semantic candidate set before fusion.

#### Scenario: One channel returns nothing
- **WHEN** either channel completes successfully with no candidates
- **THEN** the system continues with the other channel's results.

#### Scenario: Lexical engine raises during search
- **WHEN** lexical search raises an execution error, including when semantic candidates are available
- **THEN** the question stream reports a retrieval error and ends before answer generation.

#### Scenario: General request with unavailable retrieval providers
- **WHEN** the running service receives an ordinary chat request while the retriever is unavailable
- **THEN** the request proceeds without consulting the retriever, the document registry or any retrieval provider.

### Requirement: Empty knowledge base

For questions that need documents the system SHALL distinguish successfully established absence of content from retrieval failure.

#### Scenario: Question with no ingested documents
- **WHEN** a document-dependent question targets a confirmed empty knowledge base
- **THEN** retrieval supplies no passages and the caller can report that no document is available.

#### Scenario: Index cannot be inspected
- **WHEN** a document request fails while checking whether the index contains content
- **THEN** the system reports a retrieval failure without claiming that the knowledge base is empty.
