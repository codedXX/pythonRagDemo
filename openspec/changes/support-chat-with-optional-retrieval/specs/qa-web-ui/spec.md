## MODIFIED Requirements

### Requirement: Question answering interface

The page SHALL support streaming general chat and document questions in one conversation. It SHALL display retrieval progress, diagnostics and document citations only for turns that use retrieval.

#### Scenario: Answer appears incrementally
- **WHEN** either kind of answer is being generated
- **THEN** text appears progressively in the conversation.

#### Scenario: Sources are shown per answer
- **WHEN** document passages were supplied for an answer
- **THEN** their source documents and available location metadata accompany that answer.

#### Scenario: Follow-up question
- **WHEN** the user follows up on a general or document answer
- **THEN** earlier exchanges remain visible and the new turn can refer to them.

#### Scenario: Empty knowledge base is explained
- **WHEN** the user asks about a particular document with no documents ingested
- **THEN** the page shows the missing-document explanation with no source cards.

#### Scenario: Greeting in an empty knowledge base
- **WHEN** the user submits “你好” before uploading anything
- **THEN** the page shows the streamed greeting without requesting an upload or displaying retrieval progress, diagnostics or a missing-source warning.
