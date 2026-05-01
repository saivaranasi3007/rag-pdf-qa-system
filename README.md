# PDF Q&A

I wanted to understand RAG properly — not just call a LangChain abstraction and hope it works, but actually build each stage so I know what's happening at every step. So I built this: a small system that lets you upload a PDF and ask it questions, and shows you which parts of the document each answer came from.

Nothing here is novel. The point was to take retrieval-augmented generation apart, build it back up piece by piece, and end up with a working tool I'd actually use to skim long PDFs.

## How it works

The pipeline is seven stages, in order:

```
   PDF                                              question
    │                                                  │
    ▼                                                  ▼
[1 ingest]   raw text, page by page          [5 retrieve]   embed query, search FAISS,
    │                                                       return top-4 chunks
    ▼                                                  │
[2 chunk]    overlapping ~500-token chunks             ▼
    │                                          [6 generate]   Llama 3 (Groq), prompted
    ▼                                                          to answer ONLY from the
[3 embed]    sentence-transformers vectors                     retrieved chunks
    │                                                  │
    ▼                                                  ▼
[4 store]    FAISS in-memory index            [7 respond]    answer + cited chunks
```

In plain English:

1. **Ingest.** Read the PDF page by page with `pypdf`, fall back to `pdfplumber` for pages that come back empty (multi-column layouts and weird font encodings often need it). Track page numbers all the way through so we can cite them later.
2. **Chunk.** Split each page into ~500-token chunks with ~50 tokens of overlap, splitting on paragraph breaks when possible. Overlap matters because if an important sentence happens to land on a chunk boundary it would otherwise get cut in half — overlap means it appears in two adjacent chunks instead.
3. **Embed.** Run each chunk through `all-MiniLM-L6-v2` to get a 384-dim vector. Texts with similar meaning end up near each other in this space — that's the entire trick behind semantic search.
4. **Store.** Drop all the vectors into a FAISS `IndexFlatIP` index. With normalized vectors, inner product equals cosine similarity, which is what we want.
5. **Retrieve.** When a question comes in, embed it with the same model and ask FAISS for the top 4 nearest chunks. If even the best chunk has a low similarity score, we treat the question as off-topic and skip the LLM.
6. **Generate.** Send the chunks plus the question to Llama 3 on Groq, with a system prompt that tells it to answer only from the provided context, to admit when it doesn't know, and to list the source numbers it actually used.
7. **Respond.** Return the answer plus the chunks that backed it. The UI shows both — the answer in the chat, the sources in an expander below.

## Design decisions

**Why overlapping chunks.** The first version I sketched used hard splits at chunk boundaries. The problem became obvious as soon as I tested it on a paper where a definition was at the bottom of one chunk and the example was at the top of the next — neither chunk on its own answered the question. Overlap fixes that by giving every sentence a chance to appear in two consecutive chunks.

**Why sentence-transformers, not OpenAI embeddings.** OpenAI's embeddings are probably better. They also cost money per call and tie the project to an API key. For a portfolio project that anyone should be able to clone and run, free-and-local was the priority. `all-MiniLM-L6-v2` is small, fast on CPU, and good enough for general retrieval. The embedder is wrapped behind a small interface so swapping it later is one file's worth of work.

**Why FAISS, not Chroma or pgvector.** FAISS is a library, not a service. There's no server to run, no dependencies beyond `pip install`. For a single PDF we're indexing a few hundred to a few thousand vectors at most, so the simplest exact-search index (`IndexFlatIP`) is fast enough and has perfect recall. Chroma is great when you want persistence and metadata filtering across many documents, but here it would be overhead.

**Why Llama 3 on Groq.** Free for low-volume use, fast enough that the UI doesn't feel laggy, and good enough for grounded extraction from a few paragraphs of context. RAG offloads most of the "knowledge" work to retrieval, so the generation model doesn't need to be huge — it just needs to be a competent reader.

**Why a relevance threshold.** The tempting thing is to always pass the top-k chunks to the LLM. But if the user's question has nothing to do with the document, the top-k is just the four least-irrelevant chunks, and the LLM will still try to answer. Cutting off below a similarity threshold lets us return *"I couldn't find anything relevant to that"* before the LLM gets a chance to make something up.

## Features

- Upload any text-based PDF and ask questions in plain English
- Answers come with the actual chunks of text they were built from, with page numbers and similarity scores
- Detects scanned PDFs (no extractable text) and tells the user instead of failing silently
- Detects off-topic questions and refuses to answer instead of hallucinating
- Reset button to swap in a new document
- Runs locally, free, except for the Groq call (also free at low volume)

## Tech stack

- Python
- LangChain — text splitter and the recursive-character chunking strategy
- sentence-transformers — local embeddings (`all-MiniLM-L6-v2`)
- FAISS — in-memory vector index
- pypdf + pdfplumber — PDF text extraction with a fallback path
- Groq + Llama 3 — generation
- Streamlit — UI

## How to run

```bash
git clone <this repo>
cd "RAG-Powered PDF Q&A System"

python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# open .env and paste your Groq key from https://console.groq.com

streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501), upload a PDF in the sidebar, and start asking questions.

The first run downloads the embedding model (~80MB) into the Hugging Face cache. After that it loads from disk in a second or two.

## Project layout

```
rag/
  ingestion.py    PDF -> list of (page_number, text)
  chunker.py      pages -> overlapping chunks with page metadata
  embedder.py     sentence-transformers wrapper
  vector_store.py FAISS index + parallel chunk metadata
  retriever.py    question -> top-k chunks (with relevance gate)
  generator.py    chunks + question -> grounded LLM answer
  pipeline.py     wires all of the above into ingest() and ask()
app.py            Streamlit UI
```

## What I learned

A few things I didn't fully appreciate before building this:

**Embeddings are weirder than they look.** Two sentences that mean similar things end up close in 384-dimensional space because the model was trained to put them there. There's no rule, no regex, no keyword overlap — just a learned geometry. Watching `"how do I cancel"` retrieve a paragraph that says `"to terminate your subscription"` made the abstraction click for me.

**Chunk size is the whole game.** I tuned almost nothing else and got dramatically different answer quality just by changing chunk size and overlap. Too big and the embedding becomes a blurry average of multiple topics; too small and chunks don't contain enough context to be useful. The 500-token / 50-overlap rule of thumb is a rule of thumb for a reason.

**Hallucinations come from the prompt, not the model.** My first prompt was *"Use this context to answer the question."* Llama 3 happily wove in things from its training data when the context was thin. Adding *"if the answer isn't in the context, say you don't know"* — and giving it explicit permission to refuse — fixed most of it. The model wasn't broken; I just hadn't told it what I actually wanted.

**Retrieval is the bottleneck, not generation.** When an answer is wrong, it's almost always because the right chunk wasn't retrieved. The LLM was working off bad inputs. Looking at the cited chunks under each answer made this obvious — and made me realize that the citation feature isn't just for users, it's a debugging tool for me.

**LangChain is most useful as a toolbox.** I used its text splitter and looked at its FAISS wrapper, but skipped the `RetrievalQA` chain entirely. Building the seven stages by hand was the whole point — if I'd just called `RetrievalQA.from_chain_type(...)` I'd have a working app and no understanding of what was happening inside it.
