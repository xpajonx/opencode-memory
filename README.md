# Local-Memory-RAG

Distributed local-first RAG memory layer for **opencode**.

Keeps a persistent vector index of your per-project wiki markdown files. Exposed as an MCP server so memory tools (`memory_search`, `memory_write`, `memory_stats`, `memory_index`) are always available in every opencode session — no subagent invocation needed.

---

## How It Works

```mermaid
graph TB
    subgraph "Your Projects"
        YT["youtube-shorts/directives/wiki_*.md"]
        RS["research-slide/directives/design_wiki.md"]
        AL["AI Learning Hub/courses/**/*.md"]
    end

    subgraph "Memory MCP Server (~/.config/opencode/memory/)"
        engine["memory_mcp_server.py<br/>(FastMCP over stdio)"]
        core["memory_engine.py<br/>(index + search)"]
        DB[".local_vector_db/ ChromaDB"]
        engine --> core
        core --> DB
    end

    subgraph "opencode Session"
        OC["opencode Agent"]
    end

    OC -- "tool: memory_search()" --> engine
    OC -- "tool: memory_write()" --> engine
    OC -- "tool: memory_stats()" --> engine
    OC -- "tool: memory_index()" --> engine

    core -.->|"indexes wiki/*.md"| YT
    core -.->|"indexes wiki/*.md"| RS
    core -.->|"indexes wiki/*.md"| AL
```

### Key Pillars
1. **Wiki stays per-project** — No migration needed. Files live where they are. The engine crawls and indexes in-place.
2. **MCP server, not subagent** — Exposed as an opencode MCP server. Tools are always available, no `@memory` needed.
3. **Warm model** — Embedding model (`BAAI/bge-small-en-v1.5`) loads once on MCP startup and stays hot for the session.
4. **Local & Free** — ChromaDB + fastembed via ONNX Runtime on CPU. Zero API cost, no PyTorch.
5. **Markdown as Source of Truth** — Files stay Git-friendly. The vector DB is a disposable search index.
6. **Smart Auto-Linking** — Writing a new entry auto-discovers semantic neighbors and appends a `## Related Knowledge` section.

---

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/xpajonx/local-memory-rag.git ~/.config/opencode/memory
cd ~/.config/opencode/memory
```

### 2. Create virtual environment & install dependencies
```bash
uv venv .venv
uv pip install -r requirements.txt
uv pip install fastmcp
```

### 3. Index your wikis
The engine scans `~/projects/*/directives/*.md` and any `.md` with "wiki" in its path.
```bash
uv run python execution/memory_cli.py index
```
Expect ~3s on first run (model download + ONNX compilation). Subsequent runs are incremental via SHA256 hashing.

### 4. Register the MCP server in opencode

Add this to `~/.config/opencode/opencode.jsonc` under `"mcp"`:

```jsonc
"mcp": {
  // ... your other MCP servers ...
  "memory": {
    "type": "local",
    "command": ["uv", "run", "--directory", "/home/$USER/.config/opencode/memory", "python", "-m", "execution.memory_mcp_server"],
    "enabled": true,
    "timeout": 20000
  }
}
```

### 5. Restart opencode

The `memory_search`, `memory_write`, `memory_stats`, and `memory_index` tools now appear automatically.

---

## Available Tools

| Tool | Description |
|------|-------------|
| `memory_search(query, k=3, project="")` | Semantic search across all indexed wikis. Optional `project` filter. |
| `memory_write(project, filename, content)` | Write a new wiki entry. Auto-links related docs. |
| `memory_stats()` | Show corpus stats (total docs, chunks, projects, DB size). |
| `memory_index(force=False)` | Incremental re-index. Use `force=True` for full rebuild. |

---

## Directory Structure

```
~/.config/opencode/memory/
├── execution/
│   ├── memory_engine.py         # Core engine: scan, chunk, embed, search, write
│   ├── memory_cli.py            # CLI wrapper (index, search, write, stats)
│   ├── memory_mcp_server.py     # FastMCP server (exposes tools for opencode)
│   └── test_memory.py           # Test suite (isolated temp paths)
├── .local_vector_db/            # ChromaDB files (gitignored)
├── requirements.txt             # Python deps (chromadb, fastembed, etc.)
├── .venv/                       # Virtual environment (gitignored)
├── wiki_registry.json           # SHA256 hash registry (gitignored)
├── README.md                    # This file
└── .gitignore
```

---

## CLI Usage (manual)

Still useful for one-off operations without opencode:

```bash
# Index
uv run python execution/memory_cli.py index
uv run python execution/memory_cli.py index --force

# Search
uv run python execution/memory_cli.py search "buffer API quirks"

# Search filtered by project
uv run python execution/memory_cli.py search "typography guides" --project research-slide

# Write
uv run python execution/memory_cli.py write youtube-shorts hook_guidelines "# Hook Styles..."

# Stats
uv run python execution/memory_cli.py stats
```

---

## Wiki Discovery Rules

The engine discovers markdown files under `~/projects/` that match either:
- Inside a `directives/` folder (any depth)
- Have "wiki" in the path or filename

Commonly excluded: `.git`, `node_modules`, `.venv`, `__pycache__`, `.local_vector_db`, `dist`, `build`.

---

## Testing

```bash
cd ~/.config/opencode/memory
uv run python execution/test_memory.py
```
