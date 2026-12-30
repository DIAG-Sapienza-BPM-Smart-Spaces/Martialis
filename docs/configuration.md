# Configuration

A project is a folder with a `martialis.yaml` file. `martialis init FOLDER` creates one with every
option and its default value:

```yaml
# MARTIALIS configuration. Relative paths start from the folder of this file.
# Only the first two sections need attention. The others show the default values.

domain:
  description: general knowledge          # for example: Italian contract law
  language: the language of the request   # for example: Italian
  instructions: ""                        # extra rules for the model in this domain

paths:
  documents: documents
  ontology: ontology     # file or folder with .ttl, .owl, .rdf, .jsonld; needed to generate text
  state: .martialis      # passages, Knowledge Graph and cache

llm:
  provider: openai       # openai | openai_compatible (Ollama, vLLM, ...) | demo
  model: gpt-6-luna
  base_url: null         # for example http://localhost:11434/v1 with openai_compatible
  api_key_env: OPENAI_API_KEY
  temperature: null      # null leaves the default of the model
  reasoning_effort: low  # ignored by the models that do not have it

embedding:
  provider: openai       # openai | openai_compatible | hashing (offline, lexical only)
  model: text-embedding-3-small
  base_url: null
  api_key_env: OPENAI_API_KEY

extraction:
  chunk_size: 800              # tokens, approximately
  chunk_overlap: 80
  distill: true                # rewrite each passage as plain statements first
  guide_with_ontology: true    # suggest the classes of the ontology to the extractor
  match_threshold: 0.9         # similarity above which two names are the same entity
  # Classes whose entities are never merged by similarity and select the documents to search.
  # The main classes of the ontology are always included.
  identity_labels: [Person, Organization, Company]
  workers: 4

retrieval:
  top_k: 5
  max_facts: 80
  hops: 2
  cypher_attempts: 3
  max_iterations: 3            # drafts of an answer before giving up on unsupported claims

validation:
  min_score: 0.7               # below this ontology score the text is revised
  max_revisions: 2
  scope: ontology              # ontology (Equation 1 of the paper) | task (only what is needed)
  max_passages: 12
```

A misspelt option is reported as an error. The settings page of the interface writes the same file,
without keeping its comments.

## Keys

API keys are never written in `martialis.yaml`. They are read from the environment or from a `.env`
file in the folder of the project:

```bash
OPENAI_API_KEY=...
```

`llm.api_key_env` and `embedding.api_key_env` change the name of the variable, for example to use
two providers. Do not commit the `.env` file.

## Models

| Provider | Options |
|---|---|
| OpenAI | `provider: openai` and the name of the model |
| Ollama | `provider: openai_compatible`, `base_url: http://localhost:11434/v1` |
| vLLM | `provider: openai_compatible`, `base_url: http://localhost:8000/v1` |
| LM Studio | `provider: openai_compatible`, `base_url: http://localhost:1234/v1` |
| Demo | `provider: demo`, with `embedding.provider: hashing`. Fixed rules, no language model |

Structured outputs are used when the server has them. Options that a model does not accept, such as
`temperature` or `reasoning_effort`, are dropped automatically. `martialis check` tests the
connection.

Ollama may limit the context to a few thousand tokens, depending on the computer. Raise it
(`OLLAMA_CONTEXT_LENGTH`) or
lower `retrieval.top_k` and `retrieval.max_facts`, otherwise part of the evidence is cut.

## When to process the documents again

| Change | What to do |
|---|---|
| Documents | nothing, they are updated at the next request |
| Embeddings, size of the passages | `martialis build --rebuild` is required |
| Model, ontology, domain, extraction | `martialis build --rebuild` to update the graph |
| Retrieval, validation | nothing |
