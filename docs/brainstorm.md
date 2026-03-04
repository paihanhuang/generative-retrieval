# Brainstorm: Generative Retrieval vs Embedding-Based Retrieval

A structured brainstorm from all three agent perspectives.

---

## 🎩 Architect — What to Compare

### Core Comparison Dimensions

| Dimension | Embedding Retrieval | Generative Retrieval | Why It Matters |
|-----------|-------------------|---------------------|----------------|
| **Accuracy** (MRR, Recall, NDCG) | Strong on large corpora | Competitive on small-to-medium | The baseline question |
| **Query latency** | ANN search (~1-10ms) | Beam search (~50-500ms) | Production viability |
| **Index size / memory** | Corpus × dim (can be GBs) | Model params only (no index) | Storage cost |
| **Corpus scalability** | Scales well (ANN is sublinear) | Degrades — must memorize all docs | Breaking point analysis |
| **Updatability** | Add vector = instant | Retrain model = expensive | Real-world maintenance |
| **Training cost** | Encoder fine-tuning + index build | Full corpus memorization | Compute budget fairness |
| **Zero-shot transfer** | Encode unseen corpus → search | Must retrain on new corpus | Domain flexibility |
| **Interpretability** | Similarity score = transparent | Generated ID = opaque | Debugging, trust |

### Experimental Variables to Control

```
Fixed across both approaches:
├── Dataset splits (train / dev / test)
├── Preprocessing (tokenization, lowercasing, truncation)
├── Evaluation metrics + cutoffs (MRR@10, Recall@100, NDCG@10)
├── Base pretrained model family (e.g., T5-base for both)
├── Compute budget (equal GPU-hours or equal epochs)
└── Hardware (same GPU, same precision)

Independent variables to sweep:
├── Corpus size: 1K → 10K → 100K → 1M documents
├── Model size: small → base → large
├── Doc ID scheme (generative): atomic, semantic (k-means), hierarchical
├── Index type (embedding): Flat, IVF, HNSW
└── Hard negative strategy (embedding): random, BM25, in-batch
```

### Proposed Experiment Matrix

```mermaid
graph LR
    A[Shared Dataset] --> B[Embedding Pipeline]
    A --> C[Generative Pipeline]
    B --> D[DPR bi-encoder]
    B --> E[ColBERT]
    C --> F[DSI atomic IDs]
    C --> G[DSI semantic IDs]
    C --> H[DSI hierarchical IDs]
    D & E & F & G & H --> I[Unified Evaluation]
    I --> J[Comparison Report]
```

### Key Research Questions

1. **At what corpus size does generative retrieval break down?** — Is there a crossover point where embedding retrieval becomes strictly better?
2. **Do semantic doc IDs close the gap?** — Atomic IDs are trivially bad at scale; do structured IDs help?
3. **Is the "no index" advantage real?** — How much does the model size grow to compensate for memorization?
4. **What's the latency-accuracy Pareto frontier?** — For each approach, what's the best accuracy at a given latency budget?
5. **How do they degrade?** — When results are wrong, are the failure modes different? (e.g., embedding: similar-but-wrong docs; generative: hallucinated IDs)

---

## 🔨 Builder — What's Practically Buildable

### Minimum Viable Experiment (Steel Thread)

> [!TIP]
> Start small. Get one embedding model and one generative model running end-to-end on NQ-320K before scaling up.

**Phase 1: Steel Thread** (~1 week)
- DPR (bi-encoder) on NQ-320K subset (10K docs)
- DSI (T5-small, atomic IDs) on same 10K docs
- Evaluate both with pytrec_eval → single comparison table
- Validate the full pipeline works before investing in scale

**Phase 2: Scale & Ablate** (~2 weeks)
- Scale to full NQ-320K
- Add ColBERT as second embedding baseline
- Add semantic + hierarchical doc ID schemes
- Sweep corpus size (1K, 10K, 100K, 320K)
- Add latency + memory profiling

**Phase 3: Analysis** (~1 week)
- Statistical significance tests (paired bootstrap)
- Pareto frontier plots (accuracy vs latency)
- Scaling curves (accuracy vs corpus size)
- Failure case analysis (qualitative)

### Recommended Datasets

| Dataset | Corpus Size | Why |
|---------|------------|-----|
| **NQ-320K** | 320K passages | Standard in DSI literature, manageable GPU requirements |
| **MS MARCO passage** | 8.8M passages | Industry standard, tests scalability limits |
| **BEIR** (subset) | Varies | Zero-shot / domain transfer evaluation |

### Libraries to Leverage (Not Build)

- `tevatron` or `sentence-transformers` — DPR/bi-encoder training
- HuggingFace `T5ForConditionalGeneration` — DSI backbone
- `faiss-gpu` — index construction and search
- `pytrec_eval` — metric computation
- `beir` — benchmark loading and evaluation harness
- `wandb` — experiment tracking with automatic comparison tables

### Implementation Shortcuts

- **Don't build a custom trainer initially** — use HuggingFace `Trainer` with custom data collator
- **Don't build custom metrics** — `pytrec_eval` is the standard and handles edge cases
- **Don't build doc ID assignment from scratch** — hierarchical IDs via sklearn `KMeans` on embeddings
- **Use existing checkpoints** — `facebook/dpr-question_encoder-single-nq-base` as starting point

---

## 🛡️ Shield — What Could Invalidate Results

### Critical Pitfalls

> [!CAUTION]
> These are the most common ways ML comparison papers get invalidated. Check each one.

| Pitfall | Description | Mitigation |
|---------|-------------|------------|
| **Unequal compute** | Generative model trained for 100 epochs, embedding model for 10 | Fix total GPU-hours OR total training steps |
| **Unfair model size** | T5-base (220M) vs BERT-base (110M) | Use same backbone family + size where possible |
| **Leaky evaluation** | Dev set metrics used to tune, then reported as "results" | Strict train/dev/test protocol; report test only once |
| **Cherry-picked metrics** | Report MRR@10 for one, Recall@100 for the other | Report ALL metrics for ALL approaches |
| **Index tuning asymmetry** | FAISS nprobe tuned on test set | Tune on dev set only |
| **Tokenization mismatch** | Different tokenizers produce different query representations | Use same tokenizer for both where possible |
| **Corpus subset bias** | Generative trained on 10K docs, embedding on full corpus | Same corpus, same splits, always |
| **Non-reproducibility** | Results change across runs | Run 3+ seeds, report mean ± std |

### Sanity Checks Before Any Result Is Trusted

1. **BM25 baseline** — if both learned approaches lose to BM25, something is broken
2. **Training loss converged** — if generative model's loss is still dropping, it hasn't memorized the corpus yet
3. **Recall@1000 for embedding** — should be near-perfect for exact search (Flat index); if not, embeddings are poor
4. **Doc ID uniqueness** — every document must map to exactly one unique ID sequence
5. **No queries in training data** — test queries must NEVER appear in training set

### Statistical Rigor Checklist

- [ ] Report mean ± std over 3+ random seeds
- [ ] Paired bootstrap test for pairwise significance (p < 0.05)
- [ ] Report per-query score distribution (not just mean)
- [ ] Include a table of ALL metrics × ALL approaches (no cherry-picking)
- [ ] Report training cost (GPU-hours) alongside accuracy

---

## 📋 Proposed Experiment Plan

### Phase 1: Foundation (M1)
```
[ ] Retriever interfaces (base.py)
[ ] Dataset loader (NQ-320K, 10K subset)
[ ] Evaluation pipeline (pytrec_eval wrapper)
[ ] Experiment config system (YAML + dataclass)
[ ] BM25 baseline (sanity check reference)
```

### Phase 2: Embedding Baseline (M2)
```
[ ] DPR bi-encoder training on NQ-10K
[ ] FAISS index construction
[ ] Top-k retrieval + evaluation
[ ] Latency + memory profiling
```

### Phase 3: Generative Retrieval (M3)
```
[ ] Doc ID assignment (atomic, semantic clustering)
[ ] DSI training (T5-small on NQ-10K)
[ ] Beam search inference
[ ] Same evaluation pipeline
```

### Phase 4: Comparison (M4)
```
[ ] Scale to NQ-320K
[ ] Add ColBERT + hierarchical IDs
[ ] Scaling curve experiments (1K → 320K)
[ ] Latency-accuracy Pareto analysis
[ ] Statistical significance tests
[ ] Final comparison report
```

---

## 🔑 One-Line Summary from Each Agent

| Agent | Verdict |
|-------|---------|
| **Architect** | Compare on 8 dimensions (accuracy, latency, memory, scalability, updatability, training cost, transfer, interpretability) with controlled variables across corpus sizes |
| **Builder** | Start with DPR + DSI on NQ-10K as steel thread; leverage HuggingFace + FAISS + pytrec_eval instead of building from scratch |
| **Shield** | Equalize compute budget, use same backbone, run 3+ seeds, include BM25 sanity check, never tune on test set |
