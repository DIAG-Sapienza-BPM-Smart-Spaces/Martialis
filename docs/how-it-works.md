# How it works

## Preliminary step

Before each request MARTIALIS compares the documents folder with what it already knows. New and
changed documents are processed, deleted ones are forgotten. Each document goes through these steps:

1. the text is read and split into passages at paragraph and sentence boundaries;
2. the passages are embedded and indexed;
3. the Knowledge Graph of the document is extracted and integrated.

Everything is stored in one SQLite file, `.martialis/martialis.db`. A document is written in a
single transaction, so an interrupted build resumes from the last complete document. The graph is
stored separately for each document: removing a document gives exactly the graph that would exist
without it.

The replies of the model during the extraction are cached. Processing everything again only pays
for the passages, the model or the prompts that changed.

## KG-Extractor

The stages are those of [iText2KG](https://arxiv.org/abs/2409.03284) (Lairgi et al., 2024), with
prompts written for MARTIALIS:

1. **Distillation.** Each passage becomes a list of self-contained statements. The beginning of the
   document is always shown, so that "the supplier" on page 7 can be resolved.
2. **Entities.** Extracted one passage after the other, knowing those already found.
3. **Relations.** Only between the extracted entities.
4. **Integration.** The entities are matched with those of the other documents.

If there is an ontology, its classes and properties are suggested to the model
(`extraction.guide_with_ontology`).

The integration decides what is the same thing in two documents. A wrong merge attributes to one
subject the facts of another, so the rules are cautious:

| Entity | Example | Merged across documents |
|---|---|---|
| Identity label: people, organisations and the main classes of the ontology | a contract, a person | only if the name is the same |
| Specific to a document: it has attributes or starts relations | a penalty with its amount | never |
| Shared concept | a governing law | if the name is the same, or similar above `match_threshold` |

Names with different numbers are never merged by similarity.

## Router

One request to the model classifies the task. It is skipped when the task is chosen in the
interface or with `--task`.

## Advanced RAG

1. **Entities.** The names of the graph that appear in the question are recognised. If one is an
   identity entity, only its documents are searched, so the evidence does not mix two subjects.
2. **Passages.** Hybrid search: vector similarity and BM25, combined by reciprocal rank fusion.
3. **Graph.** The model writes a Cypher query from the schema of the graph and the descriptions of
   the ontology. If the query fails or returns nothing, the reason is sent back to the model. The
   facts around the recognised entities are added in any case.
4. **Draft.** The answer is written with a chain of thought over this evidence.
5. **Verification.** The draft is split into statements, each checked against the evidence. If some
   are not supported, the draft is corrected, up to `retrieval.max_iterations` times. What remains
   unsupported is declared.

Generated queries run on [Ladybug](https://pypi.org/project/ladybug/), an embedded graph database.
They work on a copy in memory, and only read queries are accepted.

## Ontology-Based Validator

1. The classes and properties that the request needs are selected.
2. The text is written from the evidence.
3. The text is converted into a graph by the KG-Extractor and scored with Equation 1. If the
   ontology has SHACL shapes, the graph is also validated with them.
4. If the score is below `validation.min_score` or a shape is violated, the missing elements are
   sent back, with the instruction to add only what the sources report. A revision that does not
   improve the result is discarded.

A class counts as present when one of its subclasses is. With `validation.scope: task` the score is
computed only on the elements selected in step 1.

## What differs from the paper

- **Libraries.** The paper used LlamaIndex and LangChain. This version uses the OpenAI client,
  SQLite and Ladybug directly. It starts faster and has fewer dependencies.
- **Model.** The paper used GPT-4o, which OpenAI
  [removes from its API on 14 January 2027](https://developers.openai.com/api/docs/deprecations).
  The default is `gpt-6-luna`, the replacement that OpenAI indicates.
- **Vector search** became a hybrid search.
- **Neo4j** is not needed. The graph can be exported to it: `martialis export graph.cypher --format cypher`.
- **Details that the paper leaves open** were decided here: the rules of the integration, the
  thresholds, when a revision is accepted, and SHACL violations as a reason to revise.

## Replacing a module

Each module is a small class. Pass an object with the same methods:

```python
from martialis import LLM, Martialis, Settings


class MyModel(LLM):
    name = "my-model"

    def complete(self, call, schema=None):
        # call.system and call.user are the prompt. schema, if given, is the
        # pydantic model of the JSON expected in the reply.
        return my_client.generate(call.system, call.user)


m = Martialis(Settings.load("martialis.yaml"), llm=MyModel())
```

| Argument | Base class | Methods |
|---|---|---|
| `llm` | `martialis.LLM` | `complete(call, schema)` |
| `embedder` | `martialis.Embedder` | `embed(texts)`, one row for each text |
| `extractor` | `martialis.kg_extractor.KGExtractor` | `extract(document)`, `integrate(graph, document_id, store)` |
| `router` | `martialis.router.Router` | `route(request)` |

The prompts are in [`prompts.py`](../src/martialis/prompts.py). To change one, replace its entry in
`martialis.prompts.PROMPTS`. To add rules for a domain, `domain.instructions` is enough.
