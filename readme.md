# 6-Month RAG + Google ADK Learning Roadmap

> **Goal:** Go from Python basics to building production-grade AI agents, RAG systems, and multi-agent workflows — with a focus on Google ADK, cybersecurity, and browser-based AI tools.

---

## Core Languages & Technologies

| Purpose | Language / Tool |
|---|---|
| Main backend AI development | Python |
| APIs & web servers | Python + FastAPI |
| Frontend (optional) | HTML / CSS / JavaScript |
| Config files | JSON / YAML |
| Deployment & containerization | Docker + Bash |
| Vector databases | Python (client libraries) |
| AI agents | Python + Google ADK |
| Caching & sessions | Redis |
| Real-time communication | WebSockets |

---

## Month 1 — Foundations

### 1. Python Basics

**Language:** Python  
**Difficulty:** Beginner

Python is the backbone of the entire AI ecosystem. Nearly every library, framework, and SDK you'll use is Python-first.

**Core concepts to learn:**

- Variables, data types (strings, ints, lists, dicts, sets)
- Control flow (if/else, loops)
- Functions and scope
- Classes and OOP (Object-Oriented Programming)
- File I/O (reading/writing text files, JSON, CSV)
- Error handling with try/except
- Virtual environments (`venv`, `pip`)
- List comprehensions and lambda functions
- Modules and packages

**Recommended resources:**

- [Python Official Docs](https://docs.python.org/3/)
- *Automate the Boring Stuff with Python* (free online)
- [Real Python](https://realpython.com/)

**Practice project:** Build a CLI tool that reads a `.txt` file, counts word frequencies, and outputs a JSON summary.

---

### 2. APIs with FastAPI

**Language:** Python  
**Framework:** FastAPI  
**Difficulty:** Beginner–Intermediate

APIs are the bridge between your AI models and the outside world. Every chatbot, RAG system, and agent you build will expose or consume APIs.

**What you'll learn:**

- REST principles (GET, POST, PUT, DELETE)
- Path parameters and query parameters
- Request bodies with Pydantic models
- Response models and status codes
- Middleware and CORS
- Background tasks
- Dependency injection

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None

@app.post("/chat")
async def chat(request: ChatRequest):
    # Your AI logic goes here
    return {
        "answer": f"You asked: {request.question}",
        "session_id": request.session_id
    }

@app.get("/health")
def health_check():
    return {"status": "ok"}
```

**Practice project:** Build a simple question-answering API that accepts a question and returns a hardcoded answer — then connect it to an actual AI model later.

---

### 3. JSON & Data Formats

**Type:** Data format (not a programming language)  
**Difficulty:** Beginner

JSON is everywhere in AI — API responses, tool call outputs, memory storage, configuration files, and more.

```json
{
  "question": "What is RAG?",
  "answer": "Retrieval Augmented Generation",
  "metadata": {
    "source": "docs/intro.pdf",
    "page": 3,
    "confidence": 0.92
  },
  "timestamp": "2025-01-15T10:30:00Z"
}
```

**Also learn:**

- YAML (human-friendly configs)
- CSV (tabular data)
- `.env` files (secrets and environment variables)

```yaml
# config.yaml — example agent configuration
model: gemini-2.5-pro
temperature: 0.7
max_tokens: 2048
tools:
  - web_search
  - code_executor
memory:
  type: redis
  ttl: 3600
```

---

### 4. Git & GitHub

**Language:** Git commands + Bash  
**Difficulty:** Beginner

Version control is non-negotiable. Every project you build should live in a Git repository.

```bash
# Initial setup
git config --global user.name "Your Name"
git config --global user.email "you@email.com"

# Daily workflow
git init
git add .
git commit -m "add: RAG pipeline with ChromaDB"
git push origin main

# Branching (for features)
git checkout -b feature/add-vector-search
git merge feature/add-vector-search

# Undoing mistakes
git revert HEAD
git stash
```

**Also learn:**

- `.gitignore` (exclude API keys, `__pycache__`, etc.)
- Pull requests and code review on GitHub
- GitHub Actions (basic CI/CD automation)

---

## Month 2 — Embeddings + Vector Databases

### 5. Embeddings

**Language:** Python  
**Libraries:** `sentence-transformers`, `google-generativeai`, `openai`  
**Difficulty:** Intermediate

Embeddings are numerical representations of text that capture semantic meaning. They are the foundation of every RAG system.

**How they work:**

```
"What is Python?" → [0.23, -0.87, 0.11, 0.56, ...]  (768 or 1536 numbers)
"Python programming" → [0.21, -0.83, 0.14, 0.51, ...]  (similar vector = similar meaning)
"Cats and dogs" → [-0.45, 0.32, -0.71, 0.09, ...]  (very different vector)
```

```python
import google.generativeai as genai

genai.configure(api_key="YOUR_API_KEY")

def embed_text(text: str) -> list[float]:
    result = genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document"
    )
    return result["embedding"]

# Embed a question
question_vector = embed_text("What is retrieval augmented generation?")
print(f"Embedding dimension: {len(question_vector)}")  # 768
```

**Key concepts:**

- Cosine similarity (how similar two vectors are)
- Embedding dimensions (larger = more expressive, slower)
- Task types: `retrieval_document` vs `retrieval_query` vs `semantic_similarity`
- Batching embeddings for efficiency

---

### 6. Vector Databases

**Language:** Python  
**Databases:** ChromaDB, Pinecone, Weaviate, Qdrant  
**Difficulty:** Intermediate

Vector databases are purpose-built for storing and searching embeddings at scale. They enable semantic search: finding documents that are *conceptually* similar, not just keyword-matched.

**ChromaDB (local, great for prototyping):**

```python
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./chroma_db")

# Use Google's embedding model
google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key="YOUR_API_KEY"
)

collection = client.get_or_create_collection(
    name="documents",
    embedding_function=google_ef
)

# Add documents
collection.add(
    documents=["Python is a programming language", "Cats are mammals"],
    metadatas=[{"source": "wiki"}, {"source": "encyclopedia"}],
    ids=["doc1", "doc2"]
)

# Semantic search
results = collection.query(
    query_texts=["programming with Python"],
    n_results=3
)
print(results["documents"])
```

**Pinecone (managed, production-scale):**

```python
from pinecone import Pinecone

pc = Pinecone(api_key="YOUR_API_KEY")
index = pc.Index("my-rag-index")

# Upsert vectors
index.upsert(vectors=[
    {"id": "doc1", "values": [0.1, 0.2, ...], "metadata": {"text": "...", "source": "pdf"}}
])

# Query
results = index.query(vector=[0.1, 0.2, ...], top_k=5, include_metadata=True)
```

**Comparison:**

| Database | Best For | Hosting | Cost |
|---|---|---|---|
| ChromaDB | Local dev, prototyping | Self-hosted | Free |
| Pinecone | Production scale | Managed | Paid |
| Weaviate | Hybrid search, enterprise | Both | Free/Paid |
| Qdrant | High performance, filtering | Both | Free/Paid |

---

### 7. LangChain & LlamaIndex

**Language:** Python  
**Difficulty:** Intermediate

These frameworks provide abstractions for building RAG pipelines — so you don't have to wire everything together manually.

**LangChain — flexible, widely used:**

```python
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load and split a PDF
loader = PyPDFLoader("document.pdf")
pages = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pages)

# Create vector store
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vectorstore = Chroma.from_documents(chunks, embeddings)

# Build a RAG chain
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5})
)

answer = qa_chain.invoke("What is the main topic of this document?")
```

**LlamaIndex — optimized for document intelligence:**

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# Load all documents from a folder
documents = SimpleDirectoryReader("./docs").load_data()

# Build an index
index = VectorStoreIndex.from_documents(documents)

# Query naturally
query_engine = index.as_query_engine()
response = query_engine.query("Summarize the key findings")
print(response)
```

---

## Month 3 — Retrieval Systems

### 8. Chunking Strategies

**Language:** Python  
**Difficulty:** Intermediate

How you split documents dramatically affects retrieval quality. Poor chunking = poor answers.

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    SentenceTransformersTokenTextSplitter
)

text = "Long document text here..."

# Fixed size — simple, works for most cases
fixed_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""]
)

# Semantic chunking — groups sentences by meaning
# Better for narrative content

# Markdown-aware — respects document structure
headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

chunks = fixed_splitter.split_text(text)
print(f"Created {len(chunks)} chunks")
```

**Chunking strategies compared:**

| Strategy | Best For | Tradeoff |
|---|---|---|
| Fixed size | General docs, PDFs | May cut mid-sentence |
| Sentence-based | Narrative text | Chunks vary in size |
| Semantic | Dense technical content | Slower, needs embeddings |
| Markdown-aware | Docs, wikis | Only works for Markdown |
| Hierarchical | Long books, reports | Complex to implement |

---

### 9. Hybrid Search

**Language:** Python  
**Difficulty:** Intermediate–Advanced

Pure vector search misses exact keywords. Pure BM25 misses semantic meaning. Hybrid search combines both.

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# BM25 — keyword-based (fast, no embeddings needed)
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# Vector retriever — semantic search
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Combine them
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]  # 40% keyword, 60% semantic
)

results = hybrid_retriever.invoke("Python async functions")
```

**Advanced retrieval techniques:**

- **MMR (Maximal Marginal Relevance):** Reduces redundancy in results
- **Re-ranking:** Use a cross-encoder model to re-rank retrieved chunks
- **Contextual compression:** Extract only the relevant part of each chunk
- **Multi-query retrieval:** Generate multiple query variants to improve recall

---

### 10. Vector DB Deep Dive

**Language:** Python  
**Databases:** ChromaDB, Pinecone, Qdrant, Weaviate  
**Difficulty:** Intermediate–Advanced

You covered the basics in Month 2. Now it's time to go deeper — metadata filtering, namespaces, index tuning, and production patterns.

---

#### Metadata Filtering

Filtering lets you search within a subset of your data, like only searching docs from a specific source, date range, or category.

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("docs")

collection.add(
    documents=[
        "Python is great for AI development",
        "JavaScript is used for web frontends",
        "Phishing attacks target credentials",
        "SQL injection exploits database queries"
    ],
    metadatas=[
        {"category": "programming", "year": 2024},
        {"category": "programming", "year": 2024},
        {"category": "security", "year": 2023},
        {"category": "security", "year": 2022}
    ],
    ids=["d1", "d2", "d3", "d4"]
)

# Only search within security documents
results = collection.query(
    query_texts=["how attackers steal passwords"],
    n_results=3,
    where={"category": "security"}  # metadata filter
)

# Filter by multiple conditions
results = collection.query(
    query_texts=["recent attack vectors"],
    n_results=5,
    where={"$and": [{"category": "security"}, {"year": {"$gte": 2023}}]}
)
```

---

#### Qdrant — High Performance with Filtering

Qdrant is built for production workloads where you need fast filtered vector search.

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, Range
)

client = QdrantClient(url="http://localhost:6333")

# Create a collection
client.create_collection(
    collection_name="rag_docs",
    vectors_config=VectorParams(size=768, distance=Distance.COSINE)
)

# Insert vectors with rich metadata (called "payload" in Qdrant)
client.upsert(
    collection_name="rag_docs",
    points=[
        PointStruct(
            id=1,
            vector=[0.1, 0.2, ...],  # your embedding
            payload={
                "text": "Phishing attack overview",
                "source": "security_report.pdf",
                "page": 12,
                "category": "security",
                "severity": "high"
            }
        )
    ]
)

# Search with filter
results = client.search(
    collection_name="rag_docs",
    query_vector=[0.1, 0.2, ...],
    query_filter=Filter(
        must=[
            FieldCondition(key="category", match=MatchValue(value="security")),
            FieldCondition(key="severity", match=MatchValue(value="high"))
        ]
    ),
    limit=5
)
```

---

#### Weaviate — Hybrid Search Built-In

Weaviate natively supports BM25 + vector hybrid search without extra plumbing.

```python
import weaviate
from weaviate.classes.query import MetadataQuery

client = weaviate.connect_to_local()
collection = client.collections.get("Document")

# Pure vector search
results = collection.query.near_text(
    query="phishing email detection",
    limit=5,
    return_metadata=MetadataQuery(score=True)
)

# Hybrid search (BM25 + vector, alpha controls the balance)
results = collection.query.hybrid(
    query="phishing email detection",
    alpha=0.5,      # 0 = pure BM25, 1 = pure vector
    limit=5,
    return_metadata=MetadataQuery(score=True)
)

for obj in results.objects:
    print(obj.properties["text"], obj.metadata.score)

client.close()
```

---

#### Pinecone — Namespaces for Multi-Tenancy

Namespaces let you isolate data per user or project within a single index.

```python
from pinecone import Pinecone

pc = Pinecone(api_key="YOUR_API_KEY")
index = pc.Index("rag-index")

# Store documents under a user-specific namespace
index.upsert(
    vectors=[
        {
            "id": "doc1",
            "values": [0.1, 0.2, ...],
            "metadata": {"text": "...", "source": "upload.pdf"}
        }
    ],
    namespace="user_alice"  # isolated to Alice
)

# Query only Alice's documents
results = index.query(
    vector=[0.1, 0.2, ...],
    top_k=5,
    namespace="user_alice",
    include_metadata=True
)

# Fetch stats per namespace
stats = index.describe_index_stats()
print(stats["namespaces"])
```

---

#### Indexing Strategies

The index type controls how vectors are stored and searched. Wrong choice = slow queries or poor recall.

| Index Type | Speed | Recall | Best For |
|---|---|---|---|
| **Flat (brute force)** | Slow | 100% | < 10k vectors, max accuracy |
| **HNSW** | Fast | ~95–99% | Most production use cases |
| **IVF** | Medium | ~90–95% | Very large datasets (millions) |
| **IVF + PQ** | Very fast | ~85–92% | Huge scale, memory-constrained |

```python
# Qdrant HNSW configuration
from qdrant_client.models import HnswConfigDiff

client.update_collection(
    collection_name="rag_docs",
    hnsw_config=HnswConfigDiff(
        m=16,             # Connections per node (higher = better recall, more memory)
        ef_construct=100  # Build-time search width (higher = better quality index)
    )
)
```

---

#### Similarity Metrics

| Metric | Formula | Best For |
|---|---|---|
| **Cosine similarity** | `cos(θ)` between vectors | Text embeddings (most common) |
| **Dot product** | `a · b` | When vectors are normalized |
| **Euclidean distance** | `‖a - b‖` | Image embeddings, spatial data |

For text RAG: always use **cosine similarity**.

---

#### Vector DB Comparison (Updated)

| Database | Hosting | Filtering | Hybrid Search | Namespaces | Best For |
|---|---|---|---|---|---|
| **ChromaDB** | Self-hosted | Basic | No (manual) | Collections | Local dev, prototyping |
| **Pinecone** | Managed cloud | Yes | Yes (sparse+dense) | Yes | Managed production |
| **Qdrant** | Both | Advanced | Yes | Yes | High-perf, self-hosted prod |
| **Weaviate** | Both | Yes | Built-in | Yes | Enterprise, multi-modal |

**Recommended path:** ChromaDB locally → Qdrant or Pinecone in production.

---

## Month 4 — Google ADK

### 11. Google ADK (Agent Development Kit)

**Language:** Python  
**Official Docs:** [Google ADK Docs](https://google.github.io/adk-docs/)  
**Difficulty:** Intermediate–Advanced

Google ADK is an open-source framework for building, testing, and deploying AI agents. It handles the orchestration of tools, memory, sessions, and multi-step reasoning.

**Core ADK modules:**

| Module | What It Does |
|---|---|
| `Agents` | Define agent behavior and instructions |
| `Tools` | Functions the agent can call |
| `Sessions` | Manage conversation state |
| `Memory` | Store and retrieve long-term context |
| `Workflows` | Chain agents together |
| `Multi-agent systems` | Coordinate specialized agents |
| `Evaluators` | Measure and benchmark agent quality |

**Basic agent setup:**

```python
from google.adk.agents import Agent
from google.adk.tools import Tool

# Define a tool
def get_stock_price(ticker: str) -> dict:
    """Get the current price for a stock ticker."""
    # In production, call a real stock API
    return {"ticker": ticker, "price": 150.25, "currency": "USD"}

# Create the agent
stock_agent = Agent(
    name="StockAnalyst",
    model="gemini-2.5-pro",
    description="An agent that can look up stock prices and provide analysis.",
    instructions="""
    You are a financial assistant. When asked about stocks:
    1. Use the get_stock_price tool to get current prices
    2. Provide context about the company
    3. Never give investment advice — only factual information
    """,
    tools=[Tool(func=get_stock_price)]
)

response = stock_agent.run("What is the current price of GOOGL?")
print(response.text)
```

---

### 12. Tool Calling

**Language:** Python  
**Difficulty:** Intermediate

Tool calling lets an agent invoke external functions, APIs, or services to complete tasks. The model decides *when* and *how* to use tools.

```python
import requests
from google.adk.agents import Agent
from google.adk.tools import Tool

def search_web(query: str, num_results: int = 5) -> list[dict]:
    """
    Search the web for information.

    Args:
        query: The search query string
        num_results: Number of results to return (default 5)

    Returns:
        List of search results with title and snippet
    """
    # Example: use SerpAPI or similar
    results = [
        {"title": "Result 1", "snippet": "...", "url": "https://example.com"}
    ]
    return results

def read_file(filepath: str) -> str:
    """Read the contents of a local file."""
    with open(filepath, "r") as f:
        return f.read()

def execute_python(code: str) -> str:
    """Execute Python code and return the output."""
    import subprocess
    result = subprocess.run(
        ["python", "-c", code],
        capture_output=True, text=True, timeout=10
    )
    return result.stdout or result.stderr

research_agent = Agent(
    name="Researcher",
    model="gemini-2.5-pro",
    tools=[
        Tool(func=search_web),
        Tool(func=read_file),
        Tool(func=execute_python)
    ]
)
```

**Best practices for tools:**

- Always write clear docstrings — the model reads them to decide when to call the tool
- Use typed parameters (`str`, `int`, `list[str]`)
- Return structured data (dicts/lists), not raw strings
- Handle errors gracefully and return error messages the model can reason about

---

### 13. Sessions & Memory

**Language:** Python  
**Difficulty:** Intermediate–Advanced

Sessions track the conversation within a single interaction. Memory persists information across sessions.

```python
from google.adk.agents import Agent
from google.adk.sessions import InMemorySessionService
from google.adk.memory import InMemoryMemoryService

# Session service — tracks conversation history
session_service = InMemorySessionService()

# Memory service — stores facts between sessions
memory_service = InMemoryMemoryService()

agent = Agent(
    name="AssistantWithMemory",
    model="gemini-2.5-pro",
    session_service=session_service,
    memory_service=memory_service,
    instructions="Remember important facts about the user across conversations."
)

# First conversation
session1 = session_service.create_session(user_id="user_123")
agent.run("My name is Alex and I prefer Python.", session_id=session1.id)

# Later conversation — the agent remembers
session2 = session_service.create_session(user_id="user_123")
agent.run("What's my name?", session_id=session2.id)
# Agent recalls: "Your name is Alex."
```

---

## Month 5 — Production Systems

### 14. Backend Development with FastAPI

**Language:** Python  
**Framework:** FastAPI  
**Difficulty:** Intermediate–Advanced

```python
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import AsyncGenerator
import asyncio

app = FastAPI(title="RAG API", version="1.0.0")

# CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str
    session_id: str
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    try:
        # Retrieve relevant docs
        docs = retriever.get_relevant_documents(request.question)

        # Generate answer
        answer = rag_chain.invoke({
            "question": request.question,
            "context": "\n".join([d.page_content for d in docs])
        })

        return QueryResponse(
            answer=answer,
            sources=[d.metadata.get("source", "unknown") for d in docs],
            session_id=request.session_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**Production API checklist:**

- Authentication (API keys, JWT tokens)
- Rate limiting (prevent abuse)
- Input validation with Pydantic
- Async handlers for non-blocking I/O
- Structured logging (e.g., `structlog`)
- Health check endpoints (`/health`, `/ready`)
- API versioning (`/v1/`, `/v2/`)

---

### 15. Streaming Responses

**Languages:** Python (backend) + JavaScript (frontend)  
**Difficulty:** Intermediate

Streaming makes AI responses feel instant instead of waiting for the full output.

**FastAPI streaming backend:**

```python
from fastapi.responses import StreamingResponse

@app.post("/stream")
async def stream_chat(request: QueryRequest):
    async def generate():
        async for chunk in llm.astream(request.question):
            yield f"data: {chunk.content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
```

**JavaScript frontend consumer:**

```javascript
async function streamChat(question) {
    const response = await fetch("/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, session_id: "abc123" })
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split("\n\n");
        for (const line of lines) {
            if (line.startsWith("data: ") && line !== "data: [DONE]") {
                const text = line.replace("data: ", "");
                document.getElementById("output").textContent += text;
            }
        }
    }
}
```

---

### 16. Docker

**Language:** Dockerfile + Bash  
**Difficulty:** Intermediate

Docker packages your application so it runs identically everywhere — your laptop, a server, or the cloud.

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (for layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Start the API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml — run app + services together
version: "3.9"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - GEMINI_API_KEY=${GEMINI_API_KEY}
      - QDRANT_URL=http://qdrant:6333
    depends_on:
      - qdrant
      - redis

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

volumes:
  qdrant_data:
```

---

### 17. Redis

**Purpose:** Caching, sessions, rate limiting, pub/sub  
**Languages:** Python (`redis-py`)  
**Difficulty:** Beginner–Intermediate

```python
import redis
import json

r = redis.Redis(host="localhost", port=6379, decode_responses=True)

# Cache an expensive API response (expires in 1 hour)
def get_cached_answer(question: str):
    cache_key = f"answer:{hash(question)}"

    cached = r.get(cache_key)
    if cached:
        return json.loads(cached)

    # Compute the expensive result
    answer = call_ai_model(question)

    # Store in cache with TTL
    r.setex(cache_key, 3600, json.dumps(answer))
    return answer

# Store session chat history
def save_message(session_id: str, role: str, content: str):
    message = json.dumps({"role": role, "content": content})
    r.rpush(f"session:{session_id}:messages", message)
    r.expire(f"session:{session_id}:messages", 86400)  # 24hr TTL

def get_history(session_id: str) -> list[dict]:
    messages = r.lrange(f"session:{session_id}:messages", 0, -1)
    return [json.loads(m) for m in messages]
```

---

## Month 6 — Advanced AI Systems

### 18. Multi-Agent Systems

**Language:** Python  
**Difficulty:** Advanced

Instead of one AI doing everything, multi-agent systems use specialized agents that collaborate.

```python
from google.adk.agents import Agent
from google.adk.workflows import SequentialWorkflow, ParallelWorkflow

# Specialized agents
retriever_agent = Agent(
    name="Retriever",
    model="gemini-2.5-pro",
    instructions="Find relevant documents from the knowledge base for a given query.",
    tools=[vector_search_tool]
)

analyst_agent = Agent(
    name="Analyst",
    model="gemini-2.5-pro",
    instructions="Analyze retrieved documents and identify key insights."
)

writer_agent = Agent(
    name="Writer",
    model="gemini-2.5-pro",
    instructions="Write clear, accurate answers based on the analysis provided."
)

fact_checker_agent = Agent(
    name="FactChecker",
    model="gemini-2.5-pro",
    instructions="Verify claims against sources and flag any inaccuracies."
)

# Sequential pipeline: Retrieve → Analyze → Write → Check
pipeline = SequentialWorkflow(
    agents=[retriever_agent, analyst_agent, writer_agent, fact_checker_agent]
)

result = pipeline.run("Explain the risks of phishing attacks in corporate environments.")
```

**Common multi-agent patterns:**

| Pattern | Description | Use Case |
|---|---|---|
| Sequential | Agent A → Agent B → Agent C | Report generation |
| Parallel | Run A, B, C simultaneously | Research aggregation |
| Supervisor | One agent delegates to others | Complex task planning |
| Debate | Multiple agents argue, one judges | Decision making |
| Critic-Reviser | Generator + Reviewer loop | Code / writing quality |

---

### 19. MCP (Model Context Protocol)

**Languages:** Python, JSON-RPC, WebSockets  
**Difficulty:** Advanced

MCP is an open standard (by Anthropic) for connecting AI models to external tools, data sources, and services in a standardized way.

```python
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

server = Server("my-rag-server")

@server.list_tools()
async def list_tools():
    return [
        Tool(
            name="search_documents",
            description="Search internal knowledge base for relevant information",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "top_k": {"type": "integer", "default": 5}
                },
                "required": ["query"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "search_documents":
        results = vector_db.search(arguments["query"], arguments.get("top_k", 5))
        return [TextContent(type="text", text=str(results))]

async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
```

---

### 20. Evaluation & Observability

**Language:** Python  
**Libraries:** `ragas`, `deepeval`, `langfuse`  
**Difficulty:** Advanced

You can't improve what you don't measure. Evaluation tells you if your RAG system is actually working.

**RAG-specific metrics:**

| Metric | What It Measures |
|---|---|
| Faithfulness | Does the answer only use retrieved context? |
| Answer Relevancy | Is the answer relevant to the question? |
| Context Recall | Did retrieval find the right documents? |
| Context Precision | Are the retrieved docs actually useful? |
| Hallucination Rate | How often does the model make things up? |

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall

# Evaluate your RAG system
results = evaluate(
    dataset=your_test_dataset,
    metrics=[faithfulness, answer_relevancy, context_recall]
)

print(results)
# Output:
# faithfulness     : 0.87
# answer_relevancy : 0.91
# context_recall   : 0.78
```

**Tracing with Langfuse:**

```python
from langfuse import Langfuse

langfuse = Langfuse()

with langfuse.trace(name="rag-query") as trace:
    span = trace.span(name="retrieval")
    docs = retriever.get_relevant_documents(question)
    span.end(output={"doc_count": len(docs)})

    span2 = trace.span(name="generation")
    answer = llm.invoke(question)
    span2.end(output={"answer": answer})
```

---

## Full Tech Stack Summary

| Component | Technology |
|---|---|
| AI Backend | Python 3.11+ |
| Web Framework | FastAPI |
| AI Models | Gemini 2.5 (via Google AI) |
| Agent Framework | Google ADK |
| RAG Framework | LlamaIndex / LangChain |
| Vector Database | ChromaDB (dev), Qdrant / Pinecone (prod) |
| Caching | Redis |
| Frontend | React + TypeScript |
| Deployment | Docker + Docker Compose |
| Config Files | YAML / JSON |
| Real-time | WebSockets / SSE |
| Observability | Langfuse + Ragas |
| Version Control | Git + GitHub |

---

## Learning Priority

### Priority 1 — Must Master First
- Python fundamentals
- FastAPI + REST APIs
- JSON / YAML
- Git basics
- Embeddings and vector search
- Basic RAG pipeline

### Priority 2 — Core Skill Set
- ChromaDB → Qdrant or Pinecone
- LangChain or LlamaIndex
- Google ADK (agents + tools)
- Docker basics

### Priority 3 — Production Ready
- Redis
- Streaming responses
- Multi-agent workflows
- MCP (Model Context Protocol)
- Evaluation with RAGAS
- React frontend

---

## What You Can Build After 6 Months

### Beginner Projects
- PDF chatbot (upload a PDF, ask questions about it)
- Website Q&A bot (scrape a site, answer questions)
- Semantic search engine over a document collection

### Intermediate Projects
- Multi-document RAG with source attribution
- AI browser assistant (Chrome extension + FastAPI backend)
- Research agent that searches the web and synthesizes findings
- Phishing URL detection with an AI classifier

### Advanced Projects
- Multi-agent AI system (planner → researcher → writer → reviewer)
- SaaS RAG platform with user accounts and billing
- Cybersecurity AI assistant (log analysis, threat detection)
- Autonomous AI workflow engine with MCP integrations

---

## Suggested Final Stack (For Cybersecurity + AI Focus)

| Layer | Technology | Why |
|---|---|---|
| Backend | Python + FastAPI | Fast, async, great DX |
| AI Models | Gemini 2.5 Pro | Best reasoning + long context |
| Agents | Google ADK | Purpose-built for agents |
| RAG | LlamaIndex | Excellent for document intelligence |
| Vector DB | ChromaDB → Qdrant | Local first, scale later |
| Cache | Redis | Fast session + cache layer |
| Frontend | React + TypeScript | Component-based, widely used |
| Deployment | Docker + Compose | Portable, reproducible |
| Observability | Langfuse | Trace and debug AI calls |

---

> **Tip:** Don't try to learn everything at once. Follow the month-by-month structure, build a small project at the end of each month, and move on when you can explain the core concepts to someone else.