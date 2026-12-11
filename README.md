# AI Assistant with RAG, Tool Calling & MCP (runs 100% locally)

A command-line AI assistant for employees of a fictional company, **Zorvex Technologies**.
It answers general questions from the model's own knowledge, and answers **company policy questions only from a private knowledge base** (RAG), with a source citation for every answer.

Everything runs on your own laptop with [Ollama](https://ollama.com) — no paid API, no data leaves the machine.

## Features

| Feature | How it works | File |
|---|---|---|
| Chat with a local LLM | OpenAI Python SDK pointed at Ollama's OpenAI-compatible endpoint (`qwen3:4b`) | `simple_ai_assistent.py` |
| Streaming replies | `stream=True`; text deltas are printed word by word; Ctrl+C stops a reply | `simple_ai_assistent.py` |
| Tool / function calling | 4 tools described in JSON Schema; the model decides when to call them | `tools.py` |
| Agent loop | Up to `MAX_STEPS = 5` model → tool → model rounds per question | `simple_ai_assistent.py` |
| RAG from scratch | Paragraph chunking → `nomic-embed-text` embeddings (768-dim) → cosine similarity → top-k chunks | `rag.py` |
| Vector store cache | Embeddings are saved to `knowledge_base/vector_store.json` so documents are embedded only once | `rag.py` |
| Grounded answers | System prompt forces knowledge-base answers to come only from retrieved text, cite `(file #chunk)`, and say *"I could not find this in the knowledge base."* otherwise | `simple_ai_assistent.py` |
| Persistent chat memory | Chats saved as JSON (atomic write); `/new`, `/chats`, `/resume` commands | `memory.py` |
| MCP servers | Time, weather and **knowledge-base search (RAG)** tools exposed through the Model Context Protocol using FastMCP | `mcp_servers/` |
| MCP test client | Starts a server over stdio, discovers tools with `list_tools()`, calls them with sample inputs | `Code Snippet/mcp_client_test.py` |
| Vector DB experiment | Same retrieval using ChromaDB (HNSW index, cosine space) | `Code Snippet/chroma_simple.py` |

## Architecture

```
User question
     │
     ▼
Agent loop (max 5 steps) ──► LLM (qwen3:4b via Ollama, streaming)
     ▲                              │
     │                     wants a tool?
     │                    ┌────┴─────┐
     │                   no         yes
     │                    │          │
     │              final answer   run_tool()
     │                               ├─ get_current_time
     │                               ├─ get_city_weather  (wttr.in)
     │                               ├─ get_my_city
     │                               └─ search_knowledge_base
     │                                      │
     │                                      ▼
     │                          embed query → cosine similarity
     │                          over 32 stored chunks → top 2
     └────────── tool result added to messages ◄──┘
```

## Knowledge base

7 small policy documents in `knowledge_base/` (leave, medical, HR, hiring, tech, incident RCA, travel expense), split into **32 chunks** on blank lines.

## Run it locally

1. Install [Ollama](https://ollama.com) and pull the models:
   ```bash
   ollama pull qwen3:4b
   ollama pull nomic-embed-text
   ```
2. Create a virtual environment and install packages:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` (the defaults work with Ollama).
4. Start the assistant:
   ```bash
   python simple_ai_assistent.py
   ```

### Example questions
- `How many weeks of maternity leave do we get?` → answered from `leave_policy.txt` with a citation
- `What is the weather in Chennai?` → calls the weather tool
- `Explain recursion in 2 lines` → answered from the model's own knowledge

### Test an MCP server
```bash
python "Code Snippet/mcp_client_test.py"
```
Set `SERVER_FILE` in that script to the server you want to test (e.g. `mcp_servers/knowledgeBase/knowledgeBaseServer.py`).

### Chat commands
| Command | Action |
|---|---|
| `/new` | Start a new chat (old one stays saved) |
| `/chats` | List saved chats |
| `/resume` | Pick a saved chat to continue |
| `exit` / `bye` | Quit |

## Tech stack
Python · OpenAI SDK · Ollama (Qwen3 4B) · nomic-embed-text · NumPy · ChromaDB · FastMCP · python-dotenv · Requests

## Planned improvements
- Use `tool_call_id` in tool messages for strict OpenAI-API compatibility
- Connect the main agent to the MCP servers instead of local `tools.py`
- Add an evaluation set (retrieval hit-rate + answer faithfulness) and input/output guardrails (e.g. PII masking)
- Smarter chunking with overlap, and a web UI

Built while following the *Advanced AI* playlist by codestorywithMIK.
