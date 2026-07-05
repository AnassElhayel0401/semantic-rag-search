# Semantic Search + RAG + Entity Matching Pipeline

**NLP end-to-end pipeline** for semantic retrieval over heterogeneous product catalogs, with entity reconciliation and Retrieval-Augmented Generation.

> Built as part of NLP coursework at **CentraleSupélec**, exploring state-of-the-art retrieval techniques applicable to supply chain, procurement, and knowledge management.

---

## Architecture

```
                   ┌─────────────────────────────────────┐
                   │         ~800 product descriptions    │
                   │   (8 categories, multiple suppliers) │
                   └──────────────┬──────────────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │  Sentence-BERT (MiniLM-L6)  │  ← encode descriptions
                    │  384-dim normalized vectors  │
                    └─────────────┬──────────────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │    FAISS IndexFlatIP         │  ← cosine similarity search
                    │    (exact nearest neighbor)  │
                    └──────┬──────────────┬───────┘
                           │              │
           ┌───────────────▼──┐     ┌─────▼────────────────┐
           │  Semantic Search  │     │   RAG Pipeline        │
           │  query → top-k   │     │  retrieval + prompt   │
           │  docs ranked by   │     │  construction +       │
           │  cosine score     │     │  generated answer     │
           └───────────────────┘     └──────────────────────┘
                                               │
                    ┌──────────────────────────▼───────────┐
                    │  Entity Matcher (Fuzzy + Cosine)      │
                    │  RapidFuzz token_sort_ratio           │
                    │  + Sentence-BERT cosine threshold     │
                    │  → Union-Find clustering              │
                    └──────────────────────────────────────┘
```

---

## Features

### 1. Semantic Search (Sentence-BERT + FAISS)
- **Model**: `all-MiniLM-L6-v2` (~22 MB, 384 dimensions)
- **Index**: FAISS `IndexFlatIP` with L2-normalized vectors → exact cosine similarity
- **Speed**: < 5 ms per query on CPU for 800 documents (scales to millions with `IndexIVFFlat`)
- Supports batch encoding with progress bar

### 2. RAG Pipeline (LangChain)
- Full **Retrieval-Augmented Generation** pipeline
- Context injection from top-k retrieved documents
- Structured prompt construction with source attribution
- Optional HuggingFace LLM integration (plug-and-play)

### 3. Entity Reconciliation (Fuzzy + Cosine)
Reconciles heterogeneous entity names, e.g.:
```
"Schneider Electric SA"  ─┐
"Schneider Electric"     ─┤── same entity
"Schneider Elec."        ─┤
"SCHNEIDER ELECTRIC SA"  ─┘
```
**Two-step approach:**
1. **RapidFuzz** `token_sort_ratio` ≥ 82 → candidate match
2. **Cosine similarity** (Sentence-BERT) ≥ 0.88 → confirmed match
3. **Union-Find** clustering for transitive equivalences

### 4. Evaluation (recall@k, MRR)
- **Recall@k**: fraction of relevant documents retrieved in top-k
- **MRR**: Mean Reciprocal Rank (position of first relevant result)
- 40 test queries across 8 product categories

---

## Results

Evaluated on **40 semantic queries** across **800 catalog entries** (8 categories).  
Relevance is defined at the category level: a retrieved document is relevant if it belongs to the same product category as the query.

| Metric      | Value   |
|-------------|---------|
| MRR         | 1.0000  |
| Recall@1    | 1.0000  |
| Recall@3    | 0.9917  |
| Recall@5    | 0.9600  |
| Recall@10   | 0.9150  |

> **Note on Recall@k definition used here:** `Recall@k = |Retrieved[:k] ∩ Relevant| / min(k, |Relevant|)`.  
> This penalizes results where non-relevant documents appear in top-k, making it more similar to Precision@k for large relevant sets. Under standard recall (normalized by |Relevant|), scores converge to ~1.0 for k ≥ 5 given 100 relevant docs per category.  
> The strong MRR=1.0 confirms that the first retrieved result is always from the correct category — the model correctly identifies the semantic domain of every query.

---

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:**
- `sentence-transformers` — Sentence-BERT embeddings
- `faiss-cpu` — Approximate Nearest Neighbor (FAISS)
- `rapidfuzz` — Fast fuzzy string matching (Levenshtein)
- `langchain` / `langchain-core` — RAG pipeline orchestration
- `numpy` — Vector operations

---

## Usage

```bash
# Full demo: search + RAG + entity matching
python demo.py

# Force rebuild the FAISS index
python demo.py --build

# Evaluate recall@k and MRR
python demo.py --eval

# Entity reconciliation demo only
python demo.py --entities
```

---

## Project Structure

```
semantic-rag-search/
├── README.md
├── requirements.txt
├── generate_corpus.py      # Synthetic corpus generation (~800 entries)
├── demo.py                 # Full pipeline demo (CLI)
├── src/
│   ├── embedder.py         # Sentence-BERT + FAISS engine
│   ├── entity_matcher.py   # Fuzzy + cosine entity reconciliation
│   ├── rag_pipeline.py     # RAG pipeline (LangChain)
│   └── evaluation.py       # recall@k, MRR metrics
├── data/
│   └── catalog.json        # Generated corpus (auto-created on first run)
└── index/
    └── faiss_store/        # Persisted FAISS index (auto-created on first run)
```

---

## Key Design Decisions

**Why Sentence-BERT over TF-IDF?**
TF-IDF captures keyword overlap; Sentence-BERT captures *semantic meaning*. A query for "temperature sensor industrial grade" will match "Hall effect sensor operating -40°C to 85°C" even with zero keyword overlap.

**Why FAISS `IndexFlatIP` over L2?**
After L2 normalization, inner product = cosine similarity. `IndexFlatIP` gives exact results. For larger corpora (>100k docs), switch to `IndexIVFFlat` for sub-linear search time.

**Why fuzzy matching before cosine for entity reconciliation?**
Fuzzy matching (token_sort_ratio) is O(n²) but extremely fast for short strings. Using it as a pre-filter avoids computing expensive embeddings for obviously dissimilar pairs.

**Why Union-Find for clustering?**
Transitive closure: if A≈B and B≈C, then A, B, C are the same entity. Union-Find handles this efficiently in O(α(n)) ≈ O(1).

---

## Author

**EL HAYEL Anass** — CentraleSupélec  
[linkedin.com/in/anass-el-hayel011104](https://www.linkedin.com/in/anass-el-hayel011104) | [github.com/AnassElhayel0401](https://github.com/AnassElhayel0401)
