# PolicyPilot — Graph-Enhanced RAG Assistant

PolicyPilot is a Python-based Retrieval-Augmented Generation (RAG) assistant for answering questions about HR policy documents. It combines semantic document retrieval with knowledge-graph retrieval, graph-linked evidence, local multi-hop traversal and cross-encoder reranking to generate grounded answers with source references.

The current implementation is a **working command-line prototype**. FastAPI, Streamlit and cloud Qdrant integration are planned, not completed. The project was designed for development on an 8 GB RAM laptop, using local lightweight embedding models and a cloud-hosted LLM.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Knowledge base](#knowledge-base)
- [Project structure](#project-structure)
- [Installation and usage](#installation-and-usage)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

## Features

- PDF loading, repeated-header removal, page cleaning and duplicate-page filtering.
- Separate document and graph chunking strategies with source metadata.
- Local semantic embeddings and persistent Qdrant vector storage.
- LLM-assisted knowledge-graph extraction with JSON validation, retry handling and cached extraction results.
- Knowledge-graph storage in Neo4j Aura, with evidence and links to supporting document chunks.
- Semantic retrieval over graph relationships and in-memory, bounded multi-hop expansion.
- Hybrid retrieval combining vector search, graph facts and graph-linked document chunks.
- Local cross-encoder reranking, deduplication and context reduction.
- Groq-powered answer generation with document and graph citations, citation normalization and reference validation.
- Retrieval benchmarking, generation-evaluation scripts, token-usage and latency reporting.

## Architecture

```mermaid
flowchart TD
    subgraph ING["Offline ingestion"]
        PDF["HR policy PDF"] --> CLEAN["Load and preprocess pages"]
        CLEAN --> VC["Vector chunks"]
        CLEAN --> GC["Graph chunks"]
        VC --> EMB["Local MiniLM embeddings"]
        EMB --> QD[("Local persistent Qdrant")]
        GC --> EX["Groq entity and relationship extraction"]
        EX --> CACHE["Cached JSON relationships"]
        CACHE --> KG[("Neo4j Aura knowledge graph")]
        VC --> LINK["Map graph chunks to vector chunk IDs"]
        GC --> LINK
        LINK --> KG
    end

    subgraph QA["Online question answering"]
        U["User question (CLI)"] --> QE["Local query embedding"]
        QE --> VS["Semantic vector retrieval"]
        QE --> GS["Semantic graph retrieval"]
        QD --> VS
        KG --> IDX["In-memory relationship embeddings and adjacency"]
        IDX --> GS
        GS --> MH["Bounded multi-hop expansion"]
        IDX --> MH
        GS --> GL["Graph-linked chunk retrieval"]
        MH --> GL
        QD --> GL
        VS --> MERGE["Combine and deduplicate candidates"]
        GS --> MERGE
        MH --> MERGE
        GL --> MERGE
        MERGE --> RR["Local cross-encoder reranking"]
        RR --> CTX["Selected document and graph context"]
        U --> GEN["Groq LLM generation"]
        CTX --> GEN
        GEN --> CIT["Citation normalization and validation"]
        CIT --> OUT["Answer, sources, token usage and latency"]
    end
```

### How it works

1. **Ingestion:** Load the policy PDF, remove the first two non-content pages, clean recurring headers and preserve original page metadata. Create separate chunks for semantic document retrieval and relationship extraction.
2. **Indexing:** Encode document chunks using MiniLM and persist their vectors in Qdrant. Extract relationship triples and supporting evidence using Groq, then insert the cached results into Neo4j Aura. Link graph chunks to supporting vector chunks.
3. **Retrieval:** Search Qdrant using the question embedding and rank graph relationship evidence semantically. Expand relevant graph seeds through an in-memory adjacency index, then fetch linked vector chunks.
4. **Reranking:** Merge and deduplicate candidates. Use a local cross-encoder to rank document passages and graph evidence. Select a compact context before generation.
5. **Generation:** Ask the LLM to answer using retrieved evidence. Normalize citation formats and validate source references against the supplied context.

Graph relationship embeddings and the adjacency index are built in memory during initialization from stored graph facts; the Qdrant vectors remain persisted on disk. Normal application restarts do not require PDF re-ingestion or another LLM extraction run.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Embedding model | Sentence Transformers `all-MiniLM-L6-v2` (384 dimensions) |
| Document vector database | Qdrant, local persistent mode |
| Knowledge graph | Neo4j Aura Cloud, Cypher, Neo4j Python driver |
| Graph semantic retrieval | Local MiniLM embeddings, NumPy cosine similarity |
| Graph traversal | In-memory adjacency index, bounded multi-hop expansion |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Entity extraction and answer generation | Groq API, `openai/gpt-oss-20b` |
| Interface | Python command line |
| Evaluation | Custom Python scripts, labeled questions, CSV/JSON results |
| Future interface | FastAPI and Streamlit (planned) |

The embedding and reranking models run locally on CPU. Groq handles LLM inference remotely; Neo4j Aura hosts the graph. Local graph and vector retrieval do not require LLM token usage.

## Knowledge base

The prototype uses a 28-page HR policy document from Serve Train Educate People's Society, Srikalahasti, stored locally as `HR_Policy.pdf`.

| Item | Observed count |
| --- | ---: |
| Original PDF pages | 28 |
| Skipped cover and index pages | 2 |
| Cleaned pages | 26 |
| Duplicate pages removed | 0 |
| Vector chunks | 71 |
| Graph chunks | 11 |
| Extracted policy relationships | 104 |
| Unprocessed graph chunks | 0 |
| Entity nodes in Neo4j | 121 |
| Graph chunk nodes | 11 |
| Total nodes | 132 |
| Policy relationships | 104 |
| Chunk connections | 128 |
| Total stored graph relationships | 232 |

The graph insertion log reports these counts for the current dataset. They are not a guarantee for other PDFs.

The ingestion pipeline uses smaller overlapping document chunks (800 characters, 100-character overlap) and larger overlapping graph chunks (4,000 characters, 200-character overlap). Document chunks preserve page and chunk identifiers; graph evidence retains source metadata and supporting page ranges.

**Data access:** Use a policy PDF you have permission to process and share. The original document, extracted content, vector files and evaluation evidence should not be uploaded publicly unless redistribution is authorized.

## Project structure

Key modules and directories used in the implementation:

```text
PolicyPilot/
├── src/
│   ├── config.py
│   ├── document_loader.py
│   ├── preprocessing.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── entity_extraction.py
│   ├── knowledge_graph.py
│   ├── graph_retriever.py
│   ├── graph_traversal.py
│   ├── reranker.py
│   ├── hybrid_retriever.py
│   ├── prompts.py
│   └── rag_pipeline.py
├── data/                       # Local PDF and cached extraction data
├── qdrant_data/                # Local persistent vector database
├── evaluation/
│   ├── test_questions.json
│   ├── retrieval_evaluation.py
│   ├── generation_evaluation.py
│   └── results/                # Generated benchmark outputs
├── tests/
│   └── test_citations.py
├── .env                        # Local credentials; never commit
├── .env.example                # Recommended public configuration template
├── .gitignore                  # Recommended before publishing
├── requirements.txt            # Dependency manifest for installation
└── README.md
```

Local/generated folders are shown for clarity; they are not required to be tracked in Git. Check the dependency manifest and the example environment file before publishing; the repository itself was not inspected for this documentation.

## Installation and usage

### 1. Prerequisites

- Python 3 and Git.
- Internet access for initial model downloads, Groq API and Neo4j Aura.
- A Groq API key and a running Neo4j Aura database.
- A readable HR policy PDF approved for use.

Clone the repository after it has been published. The following commands use PowerShell and assume the repository name is `PolicyPilot`:

```powershell
git clone https://github.com/Kesavarao19/PolicyPilot.git
cd PolicyPilot
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Before publishing, include a tested `requirements.txt` from the working environment. Core dependencies include the Qdrant and Neo4j Python clients, Groq SDK, Sentence Transformers, NumPy, python-dotenv and the PDF parsing package imported by the document loader. The exact package versions should come from the working project rather than being guessed here.

### 2. Configure credentials and data

Create a local `.env` file (or copy the repository's `.env.example` if provided). A typical configuration is:

```dotenv
GROQ_API_KEY=your_groq_api_key
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j
```

Use the exact environment variable names expected by `src/config.py` and the connection helpers. Set the Groq model to `openai/gpt-oss-20b` in the corresponding configuration setting. Verify the Neo4j database name against your Aura connection information.

The documented URI uses normal TLS certificate verification. The development logs show a relaxed-verification URI; use verified TLS for a public or production configuration.

Place the authorized input PDF at `data/HR_Policy.pdf` or update the configured PDF path. Use the existing local Qdrant configuration; Docker and Qdrant Cloud are not required for the current prototype.

### 3. Build the indexes (first run or after a document change)

From the project root, run the existing indexing entry points in this order:

```powershell
python -m src.vector_store
python -m src.entity_extraction
python -m src.knowledge_graph
```

The first stage should load, clean, chunk, embed and store the input document; the second extracts and caches graph relationships; the third inserts the graph and supporting chunk links into Neo4j. If the local version exposes vector ingestion through a different entry point, use that entry point instead of `src.vector_store`.

Do not rebuild the indexes on every query. Retain the local Qdrant directory, the extraction cache and the Aura database across restarts. When the source PDF or chunking configuration changes, rebuild the affected indexes and links together.

### 4. Run the assistant

```powershell
python -m src.rag_pipeline
```

Enter a question at the CLI prompt. Example:

```text
Question: Who approves employee salaries?

Answer:
Employee salaries are approved for payment by the President.
The staff payroll is checked by the Treasurer and approved for payment
by the President. [Source 1] [Graph Source 1]
```

The observed run cited document page 14 and a graph evidence page range of 13–17. Citation identifiers refer to the sources selected for that particular query; numbering may change between runs.

Type `exit` to stop the assistant.

### 5. Test retrieval and citations independently

```powershell
python -m src.graph_retriever
python -m src.graph_traversal
python -m src.hybrid_retriever
python -m tests.test_citations
```

### 6. Run evaluation

```powershell
python -m evaluation.retrieval_evaluation
python -m evaluation.generation_evaluation
```

Retrieval evaluation compares multiple configurations on labeled questions. Generation evaluation calls the configured LLM and judge and may consume Groq quota. Run the commands from the project root; adapt module names if your local evaluation filenames differ.

Before pushing to GitHub, ignore credentials, virtual environments, model caches, local Qdrant files and restricted policy content. Publish only authorized evaluation artifacts. Never put live API keys or database passwords in an example configuration.

## Evaluation

### Retrieval ablation study

Observed results from the 10-question evaluation on the current HR policy PDF:

| Configuration | Hit@1 | Hit@3 | MRR@3 | Recall@3 | Mean retrieval time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector only | 0.9000 | 0.9000 | 0.9000 | 0.9000 | 0.0147 s |
| Hybrid | 0.9000 | 0.9000 | 0.9000 | 0.9000 | 0.3125 s |
| Hybrid + reranking | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4959 s |
| Complete (hybrid + reranking + multi-hop) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5212 s |

- **Hit@K:** proportion of questions with a relevant labeled page in the first K ranked results.
- **MRR@3:** mean reciprocal rank of the first relevant result within the first three results.
- **Recall@3:** proportion of labeled relevant pages recovered within the first three results, as measured by the evaluation script.

The benchmark is **page-level retrieval evaluation**, not answer-generation accuracy. Models were warmed up before testing. The baseline retrieved the expected page for 9 out of 10 questions; reranking improved the result to 10 out of 10. Specifically, the question about when employee salaries should be paid was missed by the baseline and hybrid configuration and recovered after reranking.

The results demonstrate a 10-percentage-point improvement on this small benchmark, at higher retrieval latency. Multi-hop expansion did not improve the aggregate retrieval metrics beyond reranking on these questions.

Output files from the observed benchmark:

- `evaluation/results/retrieval_summary.csv`
- `evaluation/results/retrieval_details.json`

### Context selection and graph traversal

For the test question *What is the annual leave policy?*, the complete retrieval pipeline reported:

| Metric | Observed value |
| --- | ---: |
| Candidate context items | 15 |
| Final context items | 6 |
| Context item reduction | 60% |
| Final document chunks | 3 |
| Final graph relationships | 3 |
| Seed graph relationships | 5 |
| Expanded graph relationships | 2 |
| Maximum observed expansion depth | 1 |
| Expanded facts retained after reranking | 0 |
| Final context characters | 2,795 |

The graph expansion step took 22.766 seconds in the earlier test using the slower traversal implementation and 0.021 seconds in the in-memory traversal test. End-to-end retrieval times in those particular runs were 24.041 seconds and 1.494 seconds, respectively. These are individual observations for one question, not averaged benchmark estimates.

Multi-hop expansion is implemented, but the example above observed only one expansion level and none of its expanded facts survived reranking. Its effect on genuinely multi-hop questions still needs separate evaluation.

### Answer generation and citation checks

The assistant reports input/output tokens, total tokens, retrieval time and generation time. The generation-evaluation script assesses correctness, faithfulness, completeness, citation correctness, reference validity and hallucination.

All eight cases in the citation-normalization test passed in the reported run, including Unicode bracket variants, nonstandard spacing, lowercase labels, duplicate references, invalid references and answers without citations.

Earlier evaluation exposed a citation parsing problem: valid-looking Unicode citations were incorrectly treated as missing, which distorted faithfulness and hallucination judgments. Citation normalization and the judge instructions were updated to distinguish unsupported claims from citation failures. The subsequent evaluation was still in progress in the supplied logs, so no aggregate generation scores are claimed.

## Limitations

- **Small evaluation set:** the 10 questions cover one 28-page policy PDF; results may not generalize to other documents or difficult questions.
- **Page-level labels:** retrieving a relevant page does not establish that the exact supporting passage was found or that an answer is correct.
- **Graph extraction quality:** LLM extraction can omit, duplicate or misclassify facts. JSON validation and retries do not guarantee factual accuracy.
- **Graph citation precision:** evidence can be attached to a graph chunk spanning several pages; an exact evidence page is not always established.
- **Multi-hop benefit:** expansion is operational, but a two-hop improvement and retained expanded facts were not demonstrated on the reported benchmark.
- **Conflicting policy statements:** the sample document states 12 days of annual leave and a monthly accrual of 1.5 days, which would equal 18 days over 12 months. The assistant does not consistently flag this inconsistency; HR confirmation is necessary.
- **Latency and quota:** Groq generation latency varied substantially across observed runs, including runs of roughly 43 seconds. API quotas, provider connectivity and rate limits also affect performance.
- **Security and privacy:** the development graph connection used relaxed certificate verification. Verified TLS, credential management and permission checks are needed before production use. Policy text sent to an external LLM must be authorized for that use.
- **Citation validity is not factual verification:** a reference may exist without fully supporting the associated claim.
- **Prototype scope:** the current CLI has no implemented web frontend, FastAPI service, or production deployment.

PolicyPilot is a document assistance tool, not a substitute for an organization's official HR interpretation.

## Roadmap

| Planned improvement | Status |
| --- | --- |
| FastAPI backend exposing question-answering and source retrieval endpoints | Planned |
| Streamlit chat interface with source references and performance metrics | Planned |
| Migrate persistent local Qdrant vectors to Qdrant Cloud | Planned |
| Expand the evaluation dataset with genuine multi-hop, conflicting and unanswerable questions | Planned |
| Complete generation evaluation and publish verified aggregate results | Planned |
| Improve passage-level citation precision, abstention and conflict handling | Planned |
| Harden TLS, credential handling, logging and deployment configuration | Planned |

## Author

**Saladi Kesavarao** — B.Tech, Artificial Intelligence & Data Science

GitHub: [Kesavarao19](https://github.com/Kesavarao19)
