# opencode-memory (Local-Memory-RAG)

Distributed local-first RAG memory layer and **Harness Engineering Framework** bootstrapper for **opencode** agents.

Keeps a persistent hybrid vector and keyword index of your per-project wiki markdown files. Exposed as an MCP server so memory tools are globally available in every opencode session — with standard dynamic pre-injection and a gorgeous real-time visual console TUI inside your chat window.

---

## How It Works

```mermaid
graph TB
    subgraph "Your Projects"
        YT["youtube-shorts/directives/wiki_*.md"]
        RS["research-slide/directives/design_wiki.md"]
        AL["AI Learning Hub/courses/**/*.md"]
    end

    subgraph "opencode-memory Engine (~/.config/opencode/memory/)"
        engine["memory_mcp_server.py<br/>(FastMCP over stdio)"]
        core["memory_engine.py<br/>(dense vector + sparse BM25)"]
        tui["tui_renderer.py<br/>(Visual Console TUI)"]
        DB[".local_vector_db/ ChromaDB"]
        engine --> core
        engine --> tui
        core --> DB
    end

    subgraph "opencode Session"
        OC["opencode Agent"]
    end

    OC -- "tool: memory_session_start()" --> engine
    OC -- "tool: memory_search()" --> engine
    OC -- "tool: memory_init_project()" --> engine
    OC -- "tool: memory_consolidate()" --> engine

    core -.->|"indexes wiki/*.md"| YT
    core -.->|"indexes wiki/*.md"| RS
    core -.->|"indexes wiki/*.md"| AL
```

### Key Pillars
1. **Dynamic Pre-Injection (Option A)** — On session startup, the agent reads `progress.md` and `session-handoff.md`, performs a background semantic search, and dynamically preloads key wiki concepts into its active brain state.
2. **Double-Border TUI Console Visualizer** — Renders stunning double-lined Unicode status dashboards (`╔═══╗`) in real-time, detailing search statistics, project initializations, and organization details inside the agent's chat stdout.
3. **Sparse + Dense Hybrid Search** — Integrates fast dense embeddings (`BAAI/bge-small-en-v1.5` via ONNX) with pure-Python sparse keyword scoring (BM25) to guarantee 100% exact term accuracy (APIs, function names, configurations).
4. **Harness Auto-Bootstrapper** — Single-command bootstrap creates standard Harness Engineering 3-layer layouts (`directives/`, `execution/`, `state/`, `project/`) and standard lifecycle files (`AGENTS.md`, `CLAUDE.md`) in blank repositories.
5. **Smart Concept Consolidation** — Multi-file deduplication maintainer that scans wiki folders, identifies overlapping files, merges paragraphs cleanly, and removes redundant copies automatically.
6. **Local & CPU-First** — Powered by ChromaDB + fastembed over ONNX Runtime on CPU. Zero API costs, zero external server dependencies, and immediate warm-model performance on standard hardware.

---

## UI Console TUI Dashboard Example

All tool results are formatted with professional terminal styling:

```text
╔══════════════════════════════════════════════════════════════════════╗
║                    Harness Bootstrapping | 🚀 SUCCESS                ║
╠══════════════════════════════════════════════════════════════════════╣
║ Successfully initialized Harness framework in opencode-memory.      ║
║                                                                      ║
║ Created Directories:                                                 ║
║   📁 directives                                                      ║
║   📁 directives/wiki_concepts                                        ║
║   📁 execution/core                                                  ║
║   📁 state                                                           ║
║                                                                      ║
║ Created Baseline Documents:                                          ║
║   📄 AGENTS.md                                                       ║
║   📄 CLAUDE.md                                                       ║
║   📄 directives/wiki_inbox.md                                        ║
║   📄 directives/progress.md                                          ║
║   📄 directives/session-handoff.md                                   ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/xpajonx/opencode-memory.git ~/.config/opencode/memory
cd ~/.config/opencode/memory
```

### 2. Create virtual environment & install dependencies
```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install fastmcp
```

### 3. Index your projects
The engine scans `~/projects/*/directives/*.md` and any `.md` with "wiki" in its path.
```bash
uv run python execution/memory_cli.py index
```

### 4. Register the MCP server in opencode

Add this to `~/.config/opencode/opencode.jsonc` under `"mcp"`:

```jsonc
"mcp": {
  "memory": {
    "type": "local",
    "command": ["uv", "run", "--directory", "/home/$USER/.config/opencode/memory", "python", "-m", "execution.memory_mcp_server"],
    "enabled": true,
    "timeout": 60000
  }
}
```

### 5. Restart opencode

The memory tools now appear automatically in your tool list.

---

## Expose Tools Summary

| Tool Name | Parameters | Purpose / Behavior |
|:---|:---|:---|
| `memory_session_start` | `project` | Reads local logs, auto-retrieves past context, preloads memories. |
| `memory_search` | `query`, `k`, `project` | BM25 sparse + dense semantic hybrid search across concept files. |
| `memory_init_project` | `project`, `variant` | Bootstraps the full Harness Framework 3-layer architecture tree. |
| `memory_consolidate` | `project` | Multi-file semantic deduplication and link graph cleaner. |
| `memory_write` | `project`, `filename`, `content` | Writes a new wiki concept entry and auto-links related files. |
| `memory_organize` | `project` | Programmatic equivalent of the Harness Graph Maintainer skill. |
| `memory_stats` | *(none)* | Displays file counts, vector chunks, and database disk sizes. |
| `memory_index` | `force` | Triggers a delta or full indexing crawl across all projects. |

---

## CLI Usage (Manual Operations)

Still useful for quick configurations or local terminal executions:

```bash
# Bootstrap Harness framework in a new workspace
uv run python execution/memory_cli.py init new-project-name

# Run auto-prefetch at the start of a terminal session
uv run python execution/memory_cli.py session-start project-name

# Perform Hybrid search (dense embeddings + sparse BM25)
uv run python execution/memory_cli.py search "buffer API configurations"

# Consolidate overlapping concepts / deduplicate notes
uv run python execution/memory_cli.py consolidate project-name

# Run incremental indexing crawl
uv run python execution/memory_cli.py index --force
```

---

## Testing

```bash
cd ~/.config/opencode/memory
uv run python execution/test_memory.py
```
