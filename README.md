# opencode-memory (Local-Memory-RAG)

Distributed local-first RAG memory layer and **Knowledge Formation Engine** for **opencode** agents.

Keeps a persistent hybrid vector and keyword index of your per-project wiki markdown files. Distills conversation logs and workspace modifications into highly durable kebab-case concept nodes, managing an Obsidian-style bidirectional link graph. Exposed as a globally accessible MCP server for every opencode session — with a gorgeous real-time visual console TUI inside your chat window.

---

## How It Works

```mermaid
graph TB
    subgraph "Your Projects"
        YT["project-alpha/directives/wiki_*.md"]
        RS["project-beta/directives/design_wiki.md"]
        AL["learning-hub/courses/**/*.md"]
        CO["wiki_concepts/*.md (Concept Nodes)"]
        SE["sessions/YYYY-MM-DD.md (Learnings)"]
    end

    subgraph "opencode-memory Engine (~/.config/opencode/memory/)"
        engine["memory_mcp_server.py<br/>(FastMCP over stdio)"]
        core["memory_engine.py<br/>(Knowledge Formation & Search)"]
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
    OC -- "tool: memory_session_commit()" --> engine
    OC -- "tool: memory_search()" --> engine
    OC -- "tool: memory_init_project()" --> engine

    core -.->|"reflects and materialize"| SE
    core -.->|"grows & bidirectionally links"| CO
    core -.->|"indexes hybrid search"| YT
    core -.->|"indexes hybrid search"| RS
    core -.->|"indexes hybrid search"| AL
```

### Key Pillars
1. **Dynamic Pre-Injection (Session Start)** — On session startup, the agent reads progress files, restores goals/blockers, and dynamically preloads key historical concepts into its active brain state.
2. **Session Reflection Engine** — At session end, the agent reflects on conversation logs and workspace deltas, generating structured YAML/markdown **Session Learning Reports** (`directives/sessions/YYYY-MM-DD.md`) as an explainable audit trail.
3. **Concept Materialization & Evolution (Session Commit)** — Automatically distills learning reports into lowercase kebab-case concept files (e.g. `directives/wiki_concepts/hook-formats.md`), tracking evidence count, sessions observed, and scaling up confidence metrics (1-5).
4. **Reciprocal Bidirectional Graph Auto-Linking** — Scans nodes and auto-establishes reciprocal Obsidian-style `[[wikilinks]]` between semantically overlapping concepts to maintain graph density with zero manual work.
5. **Sparse + Dense Hybrid Search** — Integrates fast dense embeddings (`BAAI/bge-small-en-v1.5` via ONNX) with pure-Python sparse keyword scoring (BM25) to guarantee 100% exact term accuracy (APIs, configurations).
6. **Harness Auto-Bootstrapper** — Single-command bootstrap creates standard Harness Engineering 3-layer layouts (`directives/`, `execution/`, `state/`, `project/`) and standard lifecycle files (`AGENTS.md`, `CLAUDE.md`) in blank repositories.
7. **Local & CPU-First** — Powered by ChromaDB + fastembed over ONNX Runtime on CPU. Zero API costs and immediate warm-model performance.

---

## Visual Console Panel Example

All tool results are formatted with professional terminal TUI styling:

```text
╔══════════════════════════════════════════════════════════════════════╗
║                    Session Commit Complete | 🟢 SUCCESS               ║
╠══════════════════════════════════════════════════════════════════════╣
║ Master session commit succeeded.                                     ║
║ Report: 2026-06-01.md                                                ║
║                                                                      ║
║ Extracted Knowledge:                                                 ║
║   New Concepts:      Hook Formats, Voice Over                        ║
║   Updated Concepts:  None                                            ║
║   Decisions Made:    1 items                                         ║
║   Discoveries Made:  1 items                                         ║
║   Open Questions:    1 items                                         ║
║                                                                      ║
║ Graph & Index Evolution:                                             ║
║   Materialized:      2 concepts                                      ║
║   Bidirectional links: 2 links updated                               ║
║   Vector Index stats: 2 new, 0 updated chunks                        ║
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

## Exposed Tools Summary

| Tool Name | Parameters | Purpose / Behavior |
|:---|:---|:---|
| `memory_session_start` | `project` | Reads local logs, auto-retrieves past context, preloads memories. |
| `memory_reflect_session` | `project`, `conversation_text` | Analyzes workspace deltas & logs to write YYYY-MM-DD.md learning reports. |
| `memory_materialize_concepts` | `project` | Distills report learnings into kebab-case concept files with confidence frontmatter. |
| `memory_update_graph` | `project` | Analyzes concept nodes and establishes reciprocal bidirectional `[[wikilinks]]`. |
| `memory_session_commit` | `project`, `conversation_text` | Unified pipeline: runs reflection, concept materialization, graph linking, and indexing. |
| `memory_search` | `query`, `k`, `project` | BM25 sparse + dense semantic hybrid search across concept files. |
| `memory_init_project` | `project`, `variant` | Bootstraps the full Harness Framework 3-layer architecture tree. |
| `memory_consolidate` | `project` | Multi-file semantic deduplication and link graph cleaner. |
| `memory_stats` | *(none)* | Displays file counts, vector chunks, and database disk sizes. |
| `memory_index` | `force` | Triggers a delta or full indexing crawl across all projects. |

---

## CLI Usage (Manual Operations)

Still useful for quick configurations or local terminal executions:

```bash
# Unified Session Commit (reflect, materialize, bidirectional link, re-index)
uv run python execution/memory_cli.py session-commit project-name --chat "We added voiceover details."

# Bootstrap Harness framework in a new workspace
uv run python execution/memory_cli.py init new-project-name

# Run auto-prefetch at the start of a session
uv run python execution/memory_cli.py session-start project-name

# Perform Hybrid search (dense embeddings + sparse BM25)
uv run python execution/memory_cli.py search "buffer API configurations"

# Consolidate overlapping concepts / deduplicate notes
uv run python execution/memory_cli.py consolidate project-name
```

---

## Testing

```bash
cd ~/.config/opencode/memory
uv run python -m unittest execution/test_memory.py
```
