<p align="center">
  <img src="src/martialis/web/logo.svg" width="76" alt="">
</p>
<h1 align="center">MARTIALIS</h1>
<p align="center">
  An open framework for Knowledge Graph-based Retrieval Augmented Generation
</p>
<p align="center">
  <a href="https://ceur-ws.org/Vol-4182/paper60.pdf"><img src="https://img.shields.io/badge/paper-SEBD%202025-8a1c4a" alt="Paper: SEBD 2025"></a>
  <a href="https://github.com/DIAG-Sapienza-BPM-Smart-Spaces/Martialis/actions/workflows/ci.yml"><img src="https://github.com/DIAG-Sapienza-BPM-Smart-Spaces/Martialis/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-4f8fc9" alt="Python 3.11 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-17714f" alt="License: Apache 2.0"></a>
</p>

MARTIALIS answers questions about your documents and writes structured texts from them, in any
domain. It builds a Knowledge Graph from the documents, uses it together with the original
passages, checks every statement of an answer against that evidence, and scores the texts it
writes against an ontology.

It implements the framework described in the paper
**[MARTIALIS: An Open Framework for Knowledge Graphs-based Retrieval Augmented Generation](https://ceur-ws.org/Vol-4182/paper60.pdf)**
(SEBD 2025).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/text-dark.png">
  <img src="docs/images/text.png" alt="A report written by MARTIALIS, with the ontology score and the checked elements in the margin">
</picture>
<br>
<sub>The web interface with the contracts example: a report and its validation against the ontology.</sub>

## Quick start

Python 3.11 or later is needed. Nothing else has to be installed or started: the search index and
the graph database are embedded.

```bash
pip install "git+https://github.com/DIAG-Sapienza-BPM-Smart-Spaces/Martialis"

martialis init demo --example contracts
martialis ui -c demo/martialis.yaml
```

The browser opens on a small set of invented contracts. Press **Process the documents** and ask. The examples run offline, without a
language model: fixed rules take its place, so you can see every step of the framework at no cost.

To work on your own documents:

```bash
martialis ui -c my-project/martialis.yaml
```

A new project is created. In the interface, choose a model in **Settings**, add files in
**Documents**, and ask.

| | |
|---|---|
| ![An answer with its evidence in the margin](docs/images/answer.png) | ![The Knowledge Graph of the example](docs/images/graph.png) |
| Each statement of an answer is checked, with its evidence and source. | The Knowledge Graph can be explored and exported to RDF, Cypher and JSON. |

## What it needs from you

1. **Documents** of your domain: PDF, Word, PowerPoint, Excel, HTML, Markdown, text and others.
2. **An ontology**, only to write and validate texts: it says what a text must contain. OWL, RDFS
   and SHACL are supported. MARTIALIS can draft one from the documents, but one made by an expert
   gives better results.
3. **A language model**: OpenAI, or any server with the same API, such as
   [Ollama](https://ollama.com), vLLM or LM Studio on your own computer.

With OpenAI, or any other remote provider, the text of the documents is sent to that provider. For
confidential documents use a local server.

```yaml
# martialis.yaml, with a local model
domain:
  description: Italian contract law
  language: Italian
llm:
  provider: openai_compatible
  model: qwen3:14b
  base_url: http://localhost:11434/v1
embedding:
  provider: openai_compatible
  model: bge-m3
  base_url: http://localhost:11434/v1
```

Every option is described in [docs/configuration.md](docs/configuration.md).

## How it works

![Architecture of MARTIALIS](docs/images/architecture.png)
<sub>Source: Figure 1 of the [paper](https://ceur-ws.org/Vol-4182/paper60.pdf).</sub>

| Step of the paper | What happens | Module |
|---|---|---|
| Preliminary step | New and changed documents are split into passages and indexed. Deleted ones are forgotten. | [`pipeline.py`](src/martialis/pipeline.py), [`store.py`](src/martialis/store.py) |
| Automatic KG-Extractor | Each passage is distilled into plain statements, then entities, then relations are extracted. The result is integrated into the graph of the previous documents. | [`kg_extractor.py`](src/martialis/kg_extractor.py) |
| Routing | The request is recognised as a question or as a text to write. | [`router.py`](src/martialis/router.py) |
| Advanced RAG | Evidence comes from a hybrid search on the passages and from the graph, queried in Cypher written by the model. The draft is checked statement by statement and rewritten if something is not supported. | [`advanced_rag.py`](src/martialis/advanced_rag.py) |
| Ontology-Based Validator | The text is planned on the ontology, written, converted into a graph and scored. If the score is low or a constraint is violated, what is missing is added when the sources report it. | [`ontology_validator.py`](src/martialis/ontology_validator.py) |

The score is Equation 1 of the paper, the share of properties and classes of the ontology that are
found in the text:

$$\text{score}(D) = \frac{\sum_{i=1}^{n} p_i(D) + \sum_{j=1}^{m} c_j(D)}{n + m}$$

It measures how complete a text is, not whether it is true.

[docs/how-it-works.md](docs/how-it-works.md) explains the choices behind each module and what
differs from the paper.

## Command line and Python

The commands work on the project of the current folder, or on the one given with `-c`.

```bash
martialis ask "Which penalties does CTR-2024-001 provide?" --details
martialis ask "Write a report on CTR-2024-001" -o report.md
martialis validate report.md          # score any text against the ontology
martialis export graph.ttl            # or --format cypher, json, dot
martialis draft-ontology draft.ttl    # draft an ontology from the documents
martialis check                       # test the connection to the models
```

```python
from martialis import Martialis

m = Martialis.from_config("martialis.yaml")

answer = m.ask("Which penalties does CTR-2024-001 provide?")
answer.text, answer.verified, answer.claims, answer.cypher

report = m.ask("Write a report on CTR-2024-001")
report.text, report.validation.score, report.validation.missing
```

Any module can be replaced with your own class: `Martialis(settings, llm=..., embedder=...,
extractor=..., router=...)`. See [docs/how-it-works.md](docs/how-it-works.md#replacing-a-module).

## Evaluation

The paper evaluated the framework in a healthcare case study: 32 clinical records, 8 questions for
each, and 18 medical experts for the generated texts.

| Contextual precision | Contextual recall | Faithfulness | Answer relevancy |
|:---:|:---:|:---:|:---:|
| 80.36% | 83.07% | 80.64% | 88.84% |

<sub>Source: Section 4 of the [paper](https://ceur-ws.org/Vol-4182/paper60.pdf). These results were
obtained with GPT-4o and the original implementation. They have not been measured again on this
version.</sub>

The same four metrics can be computed on your own questions, a JSONL file with `question` and
`expected_output`:

```bash
pip install "martialis[eval] @ git+https://github.com/DIAG-Sapienza-BPM-Smart-Spaces/Martialis"
martialis evaluate questions.jsonl --deepeval
```

## Limits

- The quality of the graph, of the answers and of the checks depends on the language model. The
  verification step reduces unsupported statements but does not exclude them: read the evidence.
- Scanned PDFs need OCR first.
- The interface is for one person on their own computer. It has no login.
- Graph and vectors are kept in memory: thousands of documents are fine, millions are not.

## Citation

```bibtex
@inproceedings{bianchini2025martialis,
  author    = {Bianchini, Edoardo and Bianchini, Filippo and Calamo, Marco and
               De Luzi, Francesca and Macr{\`i}, Mattia and Mecella, Massimo},
  title     = {{MARTIALIS}: An Open Framework for Knowledge Graphs-based
               Retrieval Augmented Generation},
  booktitle = {Proceedings of the 33rd Symposium on Advanced Database Systems (SEBD 2025)},
  series    = {CEUR Workshop Proceedings},
  volume    = {4182},
  pages     = {105--114},
  publisher = {CEUR-WS.org},
  year      = {2025},
  url       = {https://ceur-ws.org/Vol-4182/paper60.pdf}
}
```

The framework builds on two previous works by the same group:

- [Enhancing Complex Linguistic Tasks Resolution Through Fine-Tuning LLMs, RAG and Knowledge Graphs](https://doi.org/10.1007/978-3-031-61003-5_13)
- [A Service-Based Pipeline for Complex Linguistic Tasks Adopting LLMs and Knowledge Graphs](https://doi.org/10.1007/978-3-031-72578-4_8)

## Contributing

```bash
git clone https://github.com/DIAG-Sapienza-BPM-Smart-Spaces/Martialis.git
cd Martialis
pip install -e ".[dev]"
pytest
```

Issues and pull requests are welcome. Never add real personal data or API keys to an issue, a test
or an example.

MARTIALIS is developed at Sapienza Università di Roma and released under the
[Apache 2.0 licence](LICENSE). The licences of the bundled web libraries and fonts are listed in
[`src/martialis/web/vendor`](src/martialis/web/vendor/README.md).
