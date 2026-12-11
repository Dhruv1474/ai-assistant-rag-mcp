# Labs

Practice experiments built on top of the assistant's own code (`rag.py`, knowledge base, Ollama models).
The main assistant files are **not** changed by these labs.

Run every lab from the project root with `-m`, so `rag.py` can be imported:

```bash
python -m labs.lab1_chroma
```

| File | What it does |
| --- | --- |
| `lab1_chroma.py` | Loads the 32 knowledge-base chunks into a persistent ChromaDB collection (cosine, HNSW) and compares its results with the hand-written cosine search in `rag.py` |
| `lab2_evals.py` | Retrieval eval: 8 test questions with expected chunks, hit rate @2 for both searches (scored 7/8; the miss was a health-insurance question that retrieved the maternity-cover chunk) |
| `lab2_judge.py` | LLM-as-a-judge: generates a grounded answer, then a second LLM call checks it against the context (PASS for the real answer, FAIL for a deliberately wrong one) |
| `lab3_guardrails.py` | Input/output guardrails around the RAG pipeline: regex PII masking, prompt-injection blocking before any LLM call, and a citation check with a safe fallback |
| `lab4_huggingface.py` | Hugging Face NER (`dslim/bert-base-NER`) to mask names and locations; masks from the end of the text so earlier replacements don't shift later positions |

Extra packages for the labs: `chromadb` (lab 1–2) and `transformers torch` (lab 4).
