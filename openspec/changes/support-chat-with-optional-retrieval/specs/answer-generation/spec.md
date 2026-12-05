## ADDED Requirements

### Requirement: General conversation without document retrieval

The system SHALL use the current request and bounded conversation history to determine whether the user needs information from their documents. For ordinary conversation it SHALL stream a model answer in the user's language using the retained history, independently of the document inventory and retrieval services.

#### Scenario: New user greets the model
- **WHEN** a user with no uploaded documents sends “你好”
- **THEN** the system streams a model reply in Chinese with no document citations.

#### Scenario: General follow-up uses history
- **WHEN** the user says “再短一点” after a general explanation
- **THEN** the model receives the earlier exchange and can shorten the explanation without document retrieval.

#### Scenario: Change of subject after document discussion
- **WHEN** the user asks an unrelated general question after discussing an uploaded document
- **THEN** the system answers the new question as general conversation even if retrieval services are unavailable.

#### Scenario: Follow-up depends on the same document
- **WHEN** the user asks “第二条的期限是什么？” after a document-based answer about contract clauses
- **THEN** the system treats it as a document question and seeks evidence for the referenced clause.

## MODIFIED Requirements

### Requirement: Grounded answer generation

For questions about the user's documents the system SHALL base claims about document contents only on the retrieved passages for that question.

#### Scenario: Answer is supported by supplied context
- **WHEN** supplied contexts contain the information needed to answer
- **THEN** the answer is consistent with those contexts and cites the supporting passages.

#### Scenario: Contexts do not contain the answer
- **WHEN** supplied passages do not establish the requested document fact
- **THEN** the answer explains the gap without substituting general knowledge or an earlier assistant claim.

### Requirement: No ungrounded answer for empty knowledge base

For document-dependent questions with no retrievable evidence the system MUST explain the missing evidence in the user's language and MUST NOT generate a purported document answer.

#### Scenario: Empty knowledge base
- **WHEN** a user requests a summary of an uploaded document and the knowledge base is confirmed empty
- **THEN** the system asks the user to supply the document and returns no citations.

#### Scenario: No matching evidence
- **WHEN** documents exist but retrieval completes without matching passages
- **THEN** the system reports missing evidence for that question without claiming that the knowledge base is empty.
