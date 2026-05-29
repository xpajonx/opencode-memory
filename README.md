# 🧠 Local-Memory-RAG

Distributed Local-First RAG (Retrieval-Augmented Generation) memory layer for the **opencode** autonomous agent setup.

This system enables your autonomous agents (using LangGraph, CrewAI, or custom loops) to dynamically search local project wikis, directives, and operational patterns on session startup, and append new discoveries on session completion—maintaining continuous, expandable memory without bloating context limits or incurring API costs.

---

## 🎨 System Architecture

```mermaid
graph TB
    subgraph "Your Projects (scattered wikis)"
        YT["youtube-shorts/<br/>directives/wiki_inbox.md<br/>directives/wiki_concepts/"]
        RS["research-slide/<br/>directives/design_wiki.md<br/>directives/design_wiki_concepts/"]
        TH["Threads Autoresearch/<br/>*.md knowledge files"]
        QK["Quran Khatam Journey/<br/>RFCS.md, RULES.md"]
        AL["AI Learning Hub/<br/>courses/**/*.md"]
    end

    subgraph "Global Memory Layer (~/.config/opencode/memory/)"
        IDX["memory_engine.py<br/>(indexer + searcher)"]
        DB[(".local_vector_db/<br/>ChromaDB<br/>(search index only)")]
        SA["agents/memory.md<br/>(opencode subagent)"]
    end

    subgraph "Agent Session"
        MA["Main Agent<br/>(Claude/GPT)"]
    end

    MA -->|"@memory search 'hook style'"| SA
    SA -->|"runs CLI"| IDX
    IDX -->|"semantic search"| DB
    DB -->|"top 3 results"| SA
    SA -->|"context injected"| MA

    IDX -->|"indexes on session start"| YT
    IDX -->|"indexes on session start"| RS
    IDX -->|"indexes on session start"| TH
    IDX -->|"indexes on session start"| QK
    IDX -->|"indexes on session start"| AL

    MA -->|"@memory write youtube hook_v2 '...'"| SA
    SA -->|"writes .md + upserts"| YT
```

### Key Pillars:
1. **Wiki stays per-project** — No migration or centralization. Wikis are scattered across directories. The engine crawls, parses, and maintains a unified index.
2. **Native opencode subagent** — Registers as `@memory` with strict, secure shell access boundaries.
3. **Local & Free Embeddings** — Powered by `chromadb` + `fastembed` (`BAAI/bge-small-en-v1.5`) running via ONNX Runtime on your CPU with **0 API cost** and **no PyTorch footprint**.
4. **Markdown as Source of Truth** — Your files stay in Git-friendly markdown. The vector database is simply a volatile search index that can be rebuilt instantly.
5. **Smart Auto-Linking** — Writing a new wiki entry automatically queries semantic neighbors and links them under a `## Related Knowledge` section.

---

## 📂 Project Directory Structure

```
~/.config/opencode/memory/
├── execution/
│   ├── memory_engine.py       # Core Engine: scan, chunk, index, search, write
│   ├── memory_cli.py          # Structured CLI wrapper
│   └── test_memory.py         # Test suite (uses isolated temp paths)
├── .local_vector_db/          # Local ChromaDB files (gitignored)
├── requirements.txt           # Python dependencies
├── .venv/                     # Dedicated Python virtual environment (gitignored)
├── wiki_registry.json         # Hash tracking file for incremental builds (gitignored)
├── README.md                  # This documentation
└── .gitignore                 # Safe workspace config
```

---

## 🛠️ CLI Interface Commands

Execute memory commands using the virtual environment interpreter:

### 1. Auto-Discovery & Indexing
Builds or incremental updates the vector space. SHA256 hashing ensures only modified files are processed.
```bash
~/.config/opencode/memory/.venv/bin/python3 ~/.config/opencode/memory/execution/memory_cli.py index
```
*Force full re-indexing:*
```bash
~/.config/opencode/memory/.venv/bin/python3 ~/.config/opencode/memory/execution/memory_cli.py index --force
```

### 2. Semantic Search
Search all project wikis simultaneously.
```bash
~/.config/opencode/memory/.venv/bin/python3 ~/.config/opencode/memory/execution/memory_cli.py search "buffer API quirks"
```
*Search filtered by a single project:*
```bash
~/.config/opencode/memory/.venv/bin/python3 ~/.config/opencode/memory/execution/memory_cli.py search "typography guides" --project research-slide
```

### 3. Save New Learnings (Write + Link)
Writes a new Markdown document to the specified project directives. The engine automatically finds highly-related topics and appends a `## Related Knowledge` links section.
```bash
~/.config/opencode/memory/.venv/bin/python3 ~/.config/opencode/memory/execution/memory_cli.py write youtube-shorts hook_guidelines "# Hook Styles\nUse visual interruption..."
```

### 4. Corpus Statistics
Check the size and scale of your knowledge base.
```bash
~/.config/opencode/memory/.venv/bin/python3 ~/.config/opencode/memory/execution/memory_cli.py stats
```

---

## 🤖 Integrating with opencode TUI

### 1. Subagent Definition (`~/.config/opencode/agents/memory.md`)
Declares the memory agent with custom instructions and restricted execution boundaries:
- Model: `deepseek/deepseek-chat`
- Restricts shell access to the `memory_cli.py` binary.

### 2. Global Registry (`~/.config/opencode/opencode.jsonc`)
Registers the memory subagent into your active environment config.

### 3. Autonomous Session Instructions (`~/.agents/rules/memory-rag-rules.md`)
A global context rule indicating when the main session agent should trigger `@memory` (e.g., at the start for task context, at the end to commit discoveries).

---

## 🧪 Verification & Unit Testing

Run isolated smoke and integration tests that use a transient temp directories:
```bash
cd ~/.config/opencode/memory/
.venv/bin/python3 execution/test_memory.py
```
