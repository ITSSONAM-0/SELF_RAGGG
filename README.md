# 🧠 Self-RAG: Self-Correcting Retrieval-Augmented Generation

A production-oriented learning project that demonstrates how a RAG system can **decide when retrieval is necessary, retrieve relevant information, verify whether the generated answer is actually supported by the retrieved context, revise unsupported answers, judge whether the answer is useful, and retry retrieval with a rewritten query when necessary.**

The project is implemented progressively through multiple Jupyter notebooks, making it useful for understanding Self-RAG from beginner concepts to a more advanced agentic retrieval workflow.

---

## 📌 What is Self-RAG?

Traditional RAG generally follows a simple pipeline:

```text
User Question
      ↓
Retrieve Documents
      ↓
Generate Answer
```

The problem is that a basic RAG pipeline may:

- retrieve documents even when retrieval is unnecessary
- retrieve irrelevant documents
- generate claims that are not supported by the retrieved context
- provide an answer that technically uses the context but does not actually answer the user's question
- fail when the first retrieval query is poorly formulated

This project improves that workflow by adding **self-evaluation and corrective loops**.

The final Self-RAG workflow is approximately:

```text
                    ┌──────────────────────┐
                    │     User Question    │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Decide: Need RAG?    │
                    └──────────┬───────────┘
                         ┌─────┴─────┐
                         │           │
                        No          Yes
                         │           │
                         ↓           ↓
                  Direct Answer   Retrieve
                                     ↓
                              Relevance Check
                                     ↓
                              Relevant Docs?
                               ┌─────┴─────┐
                              No           Yes
                               │             │
                               ↓             ↓
                         No Answer       Generate
                                             ↓
                                      IsSUP Verification
                                             ↓
                                    ┌────────┴────────┐
                                    │                 │
                                Supported        Unsupported
                                    │                 │
                                    ↓                 ↓
                                 IsUSE           Revise Answer
                                    │                 │
                              ┌─────┴─────┐           │
                             Useful     Not Useful    │
                               │            │          │
                               ↓            ↓          │
                              END     Rewrite Query    │
                                            │          │
                                            └────→ Retrieve
```

This creates a **feedback-driven RAG system** rather than a one-shot retrieval pipeline.

---

# ✨ Key Features

- ✅ Conditional retrieval decision
- ✅ Direct answering for general questions
- ✅ PDF document ingestion
- ✅ Recursive text chunking
- ✅ OpenAI embeddings
- ✅ FAISS vector database
- ✅ Semantic retrieval
- ✅ Document-level relevance filtering
- ✅ Context-grounded answer generation
- ✅ **IsSUP** answer-support verification
- ✅ Automatic answer revision when grounding is weak
- ✅ **IsUSE** answer-usefulness evaluation
- ✅ Retrieval-query rewriting
- ✅ Retry loop for failed retrieval
- ✅ Maximum retry limits to prevent infinite loops
- ✅ LangGraph-based stateful workflow
- ✅ Structured LLM outputs using Pydantic
- ✅ Optional web-search fallback implementation
- ✅ Progressive notebooks from Step 1 → Step 7

---

# 🏗️ Project Architecture

The project contains two main approaches:

## 1. Progressive Self-RAG

The `self_rag_step1.ipynb` → `self_rag_step7.ipynb` notebooks build the system incrementally.

```text
Step 1
Retrieval Decision
      ↓
Step 2
+ Relevance Evaluation
      ↓
Step 3
+ Context-Based Generation
      ↓
Step 4
+ IsSUP Verification
      ↓
Step 5
+ Answer Revision Loop
      ↓
Step 6
+ IsUSE Evaluation
      ↓
Step 7
+ Retrieval Query Rewriting
      ↓
Self-Correcting RAG
```

## 2. Web-Enabled RAG

`self_rag_web.ipynb` demonstrates a different extension:

```text
Question
   ↓
Need Retrieval?
   ↓
Vector Retrieval
   ↓
Relevant?
   ├── Yes → Generate Answer
   │
   └── No
        ↓
   Rewrite Web Query
        ↓
   Tavily Web Search
        ↓
   Relevance Check
        ↓
   Generate Answer
```

---

# 📂 Project Structure

```text
self-rag/
│
├── documents/
│   ├── Company_Policies.pdf
│   ├── Company_Profile.pdf
│   ├── Product_and_Pricing.pdf
│   └── readme.md
│
├── self_rag_step1.ipynb
├── self_rag_step2.ipynb
├── self_rag_step3.ipynb
├── self_rag_step4.ipynb
├── self_rag_step5.ipynb
├── self_rag_step6.ipynb
├── self_rag_step7.ipynb
│
├── self_rag_web.ipynb
│
└── README.md
```

---

# 📚 Knowledge Base

The example knowledge base contains three internal company documents:

### `Company_Policies.pdf`

Contains company-policy information such as HR/policy-related facts.

### `Company_Profile.pdf`

Contains company profile information.

### `Product_and_Pricing.pdf`

Contains product, plan, pricing, trial, refund, and related commercial information.

These PDFs are used as the internal knowledge source for the RAG pipeline.

---

# 🔧 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM/RAG components |
| LangGraph | Stateful workflow orchestration |
| OpenAI GPT-4o-mini | Generation + evaluation |
| OpenAI text-embedding-3-large | Document embeddings |
| FAISS | Vector similarity search |
| Pydantic | Structured LLM outputs |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |
| Tavily | Web-search fallback |
| Jupyter Notebook | Experimentation and learning |
| python-dotenv | Environment variable loading |

---

# ⚙️ Core Pipeline

## 1. Load Documents

The system loads the company PDFs using `PyPDFLoader`.

```python
docs = (
    PyPDFLoader("./documents/Company_Policies.pdf").load()
    + PyPDFLoader("./documents/Company_Profile.pdf").load()
    + PyPDFLoader("./documents/Product_and_Pricing.pdf").load()
)
```

The resulting pages are represented as LangChain `Document` objects.

Each document contains:

```text
page_content
metadata
```

---

# ✂️ 2. Text Chunking

Large documents are divided into smaller chunks.

The project uses:

```python
RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=150
)
```

### Why chunking?

LLMs and embedding models work better when information is divided into manageable semantic units.

### `chunk_size=600`

Each chunk targets approximately 600 characters/tokens depending on the splitter's behavior.

### `chunk_overlap=150`

Adjacent chunks share overlapping content.

This reduces the chance of losing important information at chunk boundaries.

Example:

```text
Chunk 1:
A B C D E F G

Chunk 2:
        E F G H I J K
```

The overlap helps preserve context.

---

# 🧬 3. Embeddings

The project uses:

```text
text-embedding-3-large
```

Each chunk is converted into a numerical vector.

Conceptually:

```text
"Refunds are available within 30 days..."
                    ↓
              Embedding Model
                    ↓
        [0.021, -0.183, 0.771, ...]
```

These vectors allow semantic similarity search.

---

# 🗄️ 4. FAISS Vector Store

FAISS stores the document embeddings and allows fast similarity search.

```python
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)
```

The retriever is configured with:

```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)
```

So the initial retrieval stage attempts to return up to four relevant chunks.

---

# 🤖 5. LLM

The project uses:

```text
GPT-4o-mini
```

with:

```python
temperature=0
```

A temperature of `0` is useful for this project because several LLM calls are evaluators/classifiers, where consistent structured decisions are preferred.

---

# 🧭 6. Retrieval Decision

The first major Self-RAG idea is:

> **Do we actually need retrieval?**

A structured Pydantic model is used:

```python
class RetrieveDecision(BaseModel):
    should_retrieve: bool
```

The LLM decides:

```text
Question
   ↓
Need specific internal information?
   ├── No  → Direct Answer
   └── Yes → Retrieval
```

### Example

General question:

```text
What is a vector database?
```

Possible route:

```text
Question → No Retrieval → Direct Answer
```

Company-specific question:

```text
What is NexaAI's refund policy?
```

Possible route:

```text
Question → Retrieval Required → Search Internal PDFs
```

This prevents unnecessary retrieval for every question.

---

# 🔎 7. Document Retrieval

If retrieval is required:

```python
docs = retriever.invoke(retrieval_query)
```

The retriever searches the FAISS index using semantic similarity.

---

# 🎯 8. Relevance Evaluation

Retrieving a document does not automatically mean that the document is useful.

Therefore, the project introduces a separate relevance evaluator.

```python
class RelevanceDecision(BaseModel):
    is_relevant: bool
```

Each retrieved document is evaluated against the question.

Conceptually:

```text
Question
   +
Retrieved Document
   ↓
Relevance LLM
   ↓
Relevant / Not Relevant
```

Only relevant documents are passed to generation.

This is an important distinction:

```text
Retrieved ≠ Relevant
```

---

# 📝 9. Context-Based Generation

Once relevant documents are identified, their contents are combined into a context block.

```text
Relevant Document 1
        +
Relevant Document 2
        +
Relevant Document 3
        ↓
      Context
        ↓
       LLM
        ↓
      Answer
```

The generation prompt instructs the model to answer using the supplied context and avoid outside knowledge.

This helps reduce hallucination.

---

# 🛡️ 10. IsSUP: Answer Support Verification

One of the most important parts of the project is **IsSUP**.

IsSUP asks:

> "Is the generated answer actually supported by the retrieved context?"

The evaluator returns one of three states:

```text
fully_supported
partially_supported
no_support
```

It also returns evidence snippets.

---

## Fully Supported

Every meaningful claim in the answer is explicitly supported by the context.

```text
Context:
"Employees receive 20 annual leave days."

Answer:
"Employees receive 20 annual leave days."

→ fully_supported
```

---

## Partially Supported

The core information may be correct, but the answer introduces unsupported interpretation.

For example:

```text
Context:
"Employees receive 20 annual leave days."

Answer:
"The company provides generous leave benefits that support employee wellbeing."
```

The number may be supported, but words such as:

```text
generous
support employee wellbeing
```

are interpretations unless explicitly stated in the source.

Therefore:

```text
→ partially_supported
```

---

## No Support

The answer makes claims that the context does not support.

```text
Context:
"Employees receive 20 annual leave days."

Answer:
"The company provides free health insurance to all employees."

→ no_support
```

---

# 🔁 11. Automatic Answer Revision

If IsSUP determines that an answer is not fully supported, the system does not immediately accept it.

Instead:

```text
Generate Answer
      ↓
   IsSUP
      ↓
Supported?
   ┌──┴──┐
  Yes    No
   │      │
   ↓      ↓
 IsUSE   Revise
          │
          ↓
        IsSUP
```

The answer revision stage is intentionally strict.

The revision prompt requires the revised answer to use only information supported by the context.

---

# ♻️ 12. Retry Protection

Self-correction can theoretically create an infinite loop.

To prevent that, the project uses a retry limit.

```python
MAX_RETRIES = 10
```

This creates a safety boundary:

```text
Revise → Verify → Revise → Verify ...
                       ↓
                Maximum retries
                       ↓
                    Continue
```

This is important in real agentic systems because every loop consumes:

- API calls
- latency
- compute
- money

---

# 🎯 13. IsUSE: Answer Usefulness Evaluation

Even a grounded answer can fail to answer the actual question.

Therefore the project adds another evaluator:

**IsUSE**

It asks:

> "Did the answer actually answer what the user asked?"

The output is:

```text
useful
```

or

```text
not_useful
```

This creates two different quality checks:

### IsSUP

Checks:

```text
Is the answer supported by the evidence?
```

### IsUSE

Checks:

```text
Does the answer actually address the user's question?
```

These are different dimensions of answer quality.

---

# 🔄 14. Retrieval Query Rewriting

If the answer is not useful, the system does not simply give up.

It rewrites the retrieval query.

For example:

```text
Original Question:
What does NexaAI offer if I cancel my subscription?
```

Could become:

```text
NexaAI cancellation refund policy subscription charges
```

The rewritten query is optimized for semantic retrieval.

The process becomes:

```text
Question
   ↓
Retrieve
   ↓
Generate
   ↓
IsSUP
   ↓
IsUSE
   ↓
Not Useful
   ↓
Rewrite Retrieval Query
   ↓
Retrieve Again
   ↓
Generate Again
```

This is the key feature that makes the final Step 7 pipeline more adaptive.

---

# 🧠 Final Self-RAG State Machine

The complete Step 7 workflow can be understood as:

```text
START
  │
  ▼
Decide Retrieval
  │
  ├────────────── No ──────────────► Direct Generation ──► END
  │
 Yes
  │
  ▼
Retrieve
  │
  ▼
Relevance Check
  │
  ├── No Relevant Docs ──► No Answer ──► END
  │
  ▼
Generate from Context
  │
  ▼
IsSUP
  │
  ├── Not Fully Supported
  │          │
  │          ▼
  │      Revise Answer
  │          │
  │          └──────────────► IsSUP
  │
  └── Fully Supported
             │
             ▼
           IsUSE
             │
       ┌─────┴─────┐
       │           │
    Useful      Not Useful
       │           │
       ▼           ▼
      END     Rewrite Query
                   │
                   ▼
                Retrieve
                   │
                   └──────────────► ...
```

---

# 🌐 Web Search Extension

The `self_rag_web.ipynb` notebook demonstrates an additional fallback mechanism using Tavily.

If internal retrieval does not produce relevant documents:

```text
Internal Retrieval
       ↓
Relevant?
   ┌───┴────┐
  Yes       No
   │         │
   ↓         ↓
Generate   Rewrite Web Query
             ↓
          Tavily Search
             ↓
        Search Results
             ↓
       Relevance Check
             ↓
          Generate
```

This is useful when the question requires information that is not contained in the local company PDFs.

For example:

```text
Who won the Aus vs Zim World T20 match 2026?
```

The internal company PDFs are unlikely to contain the answer, so the web-enabled version can rewrite the question and search the web.

---

# 📓 Notebook Roadmap

## Step 1 — Retrieval Decision

Introduces:

- document loading
- chunking
- embeddings
- FAISS
- basic retrieval decision
- direct generation
- LangGraph basics

Main idea:

```text
Should I retrieve or answer directly?
```

---

## Step 2 — Relevance Filtering

Adds:

- retrieved-document evaluation
- relevance classification

Main idea:

```text
Retrieved documents need to be checked before generation.
```

---

## Step 3 — Context-Based Generation

Adds:

- relevant document filtering
- context construction
- grounded answer generation
- no-relevant-document handling

Main idea:

```text
Generate answers from relevant retrieved context.
```

---

## Step 4 — IsSUP

Adds:

- support verification
- evidence extraction
- groundedness evaluation

Main idea:

```text
Is the generated answer supported by the retrieved evidence?
```

---

## Step 5 — Self-Correction

Adds:

- answer revision
- verification loop
- retry limit

Main idea:

```text
Badly grounded answer → revise → verify again
```

---

## Step 6 — IsUSE

Adds:

- usefulness evaluation
- separation of grounding and usefulness

Main idea:

```text
Grounded answer ≠ necessarily useful answer
```

---

## Step 7 — Retrieval Query Rewriting

Adds:

- retrieval query rewriting
- retry-based retrieval
- adaptive retrieval
- end-to-end Self-RAG behavior

Main idea:

```text
Not useful answer → improve retrieval query → retrieve again
```

---

## Web Version — External Search Fallback

Adds:

- Tavily search
- web query rewriting
- web result conversion into LangChain Documents
- relevance checking of web results

Main idea:

```text
Internal knowledge unavailable → search the web
```

---

# 🔐 Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

`TAVILY_API_KEY` is required only for the web-enabled notebook.

Never commit real API keys to GitHub.

Add this to `.gitignore`:

```gitignore
.env
.ipynb_checkpoints/
__pycache__/
```

---

# 🚀 Installation

## 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/self-rag.git
cd self-rag
```

## 2. Create a virtual environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -U langchain langchain-community langchain-openai langchain-text-splitters langgraph faiss-cpu pypdf pydantic python-dotenv tavily-python
```

If you are only running `self_rag_step1.ipynb` through `self_rag_step7.ipynb`, Tavily is optional.

---

# ▶️ Running the Project

Start Jupyter:

```bash
jupyter notebook
```

or:

```bash
jupyter lab
```

Then open:

```text
self_rag_step1.ipynb
```

Run the notebooks sequentially:

```text
Step 1
   ↓
Step 2
   ↓
Step 3
   ↓
Step 4
   ↓
Step 5
   ↓
Step 6
   ↓
Step 7
```

After understanding the progressive implementation, try:

```text
self_rag_web.ipynb
```

---

# 🧪 Example Questions

The internal company knowledge base can be used for questions such as:

```text
What is NexaAI's refund policy?

Do NexaAI plans include a free trial?

What are the company's employee policies?

What products does NexaAI offer?

What are the pricing plans?

Who are the company's leaders?

What is the company's profile?
```

The system can decide whether these questions require retrieval and then evaluate the retrieved information before generating an answer.

---

# 📊 Traditional RAG vs Self-RAG

| Feature | Basic RAG | This Self-RAG |
|---|---:|---:|
| Retrieval | ✅ | ✅ |
| Conditional retrieval | ❌ | ✅ |
| Relevance checking | Usually ❌ | ✅ |
| Context-grounded generation | ✅ | ✅ |
| Support verification | ❌ | ✅ |
| Answer revision | ❌ | ✅ |
| Usefulness evaluation | ❌ | ✅ |
| Query rewriting | Usually ❌ | ✅ |
| Retry loop | Usually ❌ | ✅ |
| Web fallback | Optional | ✅ Separate notebook |
| Stateful graph | Optional | ✅ LangGraph |

---

# 🧩 Why LangGraph?

A normal function chain is suitable for:

```text
A → B → C → D
```

But Self-RAG requires conditional routing and loops:

```text
A
↓
B
├── C
└── D
     ↓
     E
     ├── F
     └── G → E
```

LangGraph is useful because it provides:

- state management
- nodes
- conditional edges
- loops
- explicit workflow control
- agentic execution patterns

The system's `State` acts as the shared memory passed between graph nodes.

---

# 🧠 Important Concepts Demonstrated

This project is useful for learning several modern LLM engineering concepts:

### RAG

Retrieval-Augmented Generation.

### Semantic Search

Finding information by meaning rather than exact keyword matching.

### Embeddings

Converting text into numerical vector representations.

### Vector Database

Storing and searching embeddings.

### Structured Output

Forcing LLM decisions into predictable Pydantic schemas.

### Agentic Routing

Allowing the model to decide which workflow path should execute.

### Self-Evaluation

Using an LLM to evaluate another LLM's output.

### Groundedness

Checking whether generated claims are supported by evidence.

### Query Rewriting

Improving retrieval by transforming a natural-language question into a retrieval-optimized query.

### Iterative Retrieval

Trying again when the first retrieval/generation attempt is insufficient.

### Stateful Workflows

Maintaining intermediate state throughout a multi-step process.

---

# ⚠️ Limitations

This project is primarily an educational and experimental implementation.

Important limitations include:

1. **LLM-based evaluators are not perfect.**  
   IsSUP and IsUSE can themselves make incorrect judgments.

2. **No persistent FAISS index is saved.**  
   The vector store is created when the notebook runs.

3. **API calls can become expensive.**  
   A single question may trigger multiple LLM calls because of relevance checking, support verification, revision, usefulness checking, and retrieval retries.

4. **Latency can increase.**  
   Self-correction introduces additional model calls and loops.

5. **The example knowledge base is small.**  
   Production systems generally require better ingestion, metadata handling, indexing, monitoring, and evaluation.

6. **The web notebook has a different workflow.**  
   It demonstrates web fallback but does not include the complete IsSUP/IsUSE correction loop from Step 7.

7. **No production authentication/UI is included.**  
   The repository focuses on the RAG/agent workflow rather than deployment infrastructure.

---

# 🔮 Future Improvements

Possible extensions include:

- [ ] Persistent FAISS index
- [ ] PostgreSQL/pgvector integration
- [ ] Chroma/Qdrant/Weaviate integration
- [ ] Hybrid keyword + vector retrieval
- [ ] Metadata filtering
- [ ] Reranking models
- [ ] Multi-query retrieval
- [ ] Parent-document retrieval
- [ ] Citation generation
- [ ] Claim-level verification
- [ ] Better web-source validation
- [ ] Streaming responses
- [ ] FastAPI backend
- [ ] React frontend
- [ ] Authentication
- [ ] Conversation memory
- [ ] LangSmith tracing
- [ ] Automated RAG evaluation
- [ ] Hallucination benchmarks
- [ ] Docker deployment
- [ ] Cloud deployment

---

# 💡 Production-Level Architecture

A more production-ready version could look like:

```text
                    ┌─────────────────┐
                    │   React Client  │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │  FastAPI Server │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │    LangGraph    │
                    │  Self-RAG Agent │
                    └────────┬────────┘
                             ↓
              ┌──────────────┼──────────────┐
              ↓              ↓              ↓
        Query Router     Retriever       Web Search
              ↓              ↓              ↓
              └──────────────┼──────────────┘
                             ↓
                       Reranker
                             ↓
                     Context Builder
                             ↓
                       LLM Generator
                             ↓
                    ┌────────┴────────┐
                    ↓                 ↓
                  IsSUP             IsUSE
                    ↓                 ↓
                Revision         Query Rewrite
                    │                 │
                    └───────┬─────────┘
                            ↓
                         Answer
```

---

# 🎯 Learning Objectives

After completing this project, you should understand:

- how a basic RAG pipeline works
- why retrieval should sometimes be conditional
- how embeddings and vector stores work
- why retrieval results need relevance filtering
- how grounded generation differs from normal generation
- how to verify generated answers against context
- how self-correction loops work
- how usefulness differs from factual support
- how query rewriting improves retrieval
- how LangGraph can orchestrate complex LLM workflows
- how an LLM can act as both a generator and an evaluator

---

# 📈 Project Flow in One Sentence

> **The system does not blindly retrieve and generate; it decides whether retrieval is needed, checks the retrieved evidence, generates an answer, verifies its support, evaluates its usefulness, and can rewrite the retrieval query and try again when the result is insufficient.**

---

# 👩‍💻 Author

**Sonam Kumari**

B.Tech — Computer Science & Engineering (Data Science)

Interested in:

- Generative AI
- RAG
- AI Agents
- LangChain
- LangGraph
- LLM Applications
- Full-Stack Development
- Java & DSA

---

# ⭐ If You Find This Project Useful

If this project helped you understand Self-RAG, consider giving the repository a ⭐ on GitHub.

