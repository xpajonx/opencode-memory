import os
import sys
import hashlib
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Force CPU execution to minimize resource footprint
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import chromadb
from fastembed import TextEmbedding

# Setup paths
USER_HOME = Path.home()
MEMORY_DIR = USER_HOME / ".config" / "opencode" / "memory"
DB_DIR = MEMORY_DIR / ".local_vector_db"
REGISTRY_FILE = MEMORY_DIR / "wiki_registry.json"
PROJECTS_DIR = USER_HOME / "projects"

# Ensure directories exist
MEMORY_DIR.mkdir(parents=True, exist_ok=True)

class MemoryEngine:
    def __init__(self):
        self._model = None
        self._chroma_client = None
        self._collection = None

    @property
    def model(self):
        if self._model is None:
            print("Loading BAAI/bge-small-en-v1.5 via fastembed...", file=sys.stderr)
            self._model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        return self._model

    @property
    def chroma_client(self):
        if self._chroma_client is None:
            self._chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
        return self._chroma_client

    @property
    def collection(self):
        if self._collection is None:
            # We manage embeddings manually for maximum reliability
            self._collection = self.chroma_client.get_or_create_collection(
                name="opencode_memory",
                metadata={"hnsw:space": "cosine"}
            )
        return self._collection

    def calculate_sha256(self, filepath: Path) -> str:
        """Calculate SHA256 of file content to detect changes."""
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def discover_wikis(self) -> List[Dict[str, Any]]:
        """
        Recursively discover wiki-like markdown files under ~/projects.
        Matches directives/*.md and files/folders with 'wiki' in their paths.
        """
        if not PROJECTS_DIR.exists():
            return []

        discovered = []
        # Walk through ~/projects recursively
        for root, dirs, files in os.walk(PROJECTS_DIR):
            root_path = Path(root)
            
            # Skip common noise dirs to keep index fast
            if any(part in root_path.parts for part in (".git", "node_modules", ".venv", "venv", "__pycache__", ".local_vector_db", "dist", "build")):
                continue

            for file in files:
                if not file.endswith(".md"):
                    continue

                file_path = root_path / file
                rel_path = file_path.relative_to(PROJECTS_DIR)
                parts = rel_path.parts
                
                if not parts:
                    continue

                project_name = parts[0]
                
                # Check if it fits option B: inside directives/ folder
                is_directive = "directives" in parts
                
                # Check if path or file has "wiki" in its name (priority)
                has_wiki = any("wiki" in part.lower() for part in parts)
                
                # We prioritize all .md files in directives/ folder,
                # and any .md files with "wiki" in their paths
                if is_directive or has_wiki:
                    category = "wiki" if has_wiki else "directive"
                    # If it's a concept subfolder inside directives, extract that subcategory
                    sub_category = None
                    if is_directive:
                        dir_idx = parts.index("directives")
                        if len(parts) > dir_idx + 2:
                            sub_category = parts[dir_idx + 1]

                    discovered.append({
                        "path": str(file_path),
                        "project": project_name,
                        "category": category,
                        "subcategory": sub_category or "general",
                        "filename": file_path.name,
                        "rel_path": str(rel_path)
                    })

        return discovered

    def chunk_markdown(self, filepath: Path, rel_path: str) -> List[Dict[str, Any]]:
        """
        Split a markdown file into logical sections based on headers.
        Each section includes the main document path context for the embedding model.
        """
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            print(f"Error reading {filepath}: {e}", file=sys.stderr)
            return []

        # If file is empty, return nothing
        if not content.strip():
            return []

        # Parse sections using markdown headers
        # Split on headers (# , ## , ### , ####)
        header_pattern = re.compile(r"^(#{1,4}\s+.*)$", re.MULTILINE)
        parts = header_pattern.split(content)
        
        chunks = []
        current_title = "Introduction"
        
        # The split returns [initial_text, header_1, section_1, header_2, section_2, ...]
        if parts[0].strip():
            chunks.append({
                "title": current_title,
                "text": parts[0].strip()
            })

        for i in range(1, len(parts), 2):
            header = parts[i].strip()
            section_body = parts[i+1].strip() if i+1 < len(parts) else ""
            
            # Extract header text
            title = header.lstrip("#").strip()
            
            if section_body:
                chunks.append({
                    "title": title,
                    "text": f"{header}\n\n{section_body}"
                })

        # If no header chunks were created, just treat the whole file as one chunk
        if not chunks:
            chunks.append({
                "title": "Full Document",
                "text": content.strip()
            })

        formatted_chunks = []
        for idx, chunk in enumerate(chunks):
            section_text = f"Document: {rel_path}\nSection: {chunk['title']}\n\n{chunk['text']}"
            links = list(set(re.findall(r"\[\[([^\]]+)\]\]", chunk["text"])))
            formatted_chunks.append({
                "chunk_id": f"{rel_path}#chunk_{idx}",
                "text": section_text,
                "title": chunk["title"],
                "raw_body": chunk["text"],
                "linked_concepts": links
            })

        return formatted_chunks

    def load_registry(self) -> Dict[str, str]:
        if REGISTRY_FILE.exists():
            try:
                with open(REGISTRY_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def save_registry(self, registry: Dict[str, str]):
        try:
            with open(REGISTRY_FILE, "w") as f:
                json.dump(registry, f, indent=2)
        except Exception as e:
            print(f"Error saving registry: {e}", file=sys.stderr)

    def index_all(self, force: bool = False) -> Dict[str, Any]:
        """Scan projects, compute hashes, update vector DB only for new/changed wikis."""
        discovered = self.discover_wikis()
        registry = self.load_registry()
        
        stats = {
            "scanned": len(discovered),
            "new": 0,
            "updated": 0,
            "unchanged": 0,
            "failed": 0
        }

        # Track active paths to purge deleted files later
        active_paths = set()
        new_registry = {}

        to_index = [] # List of tuples: (file_info, filepath, old_hash, new_hash)

        for info in discovered:
            path_str = info["path"]
            filepath = Path(path_str)
            active_paths.add(path_str)

            if not filepath.exists():
                continue

            try:
                current_hash = self.calculate_sha256(filepath)
                old_hash = registry.get(path_str)
                new_registry[path_str] = current_hash

                if force or old_hash != current_hash:
                    if old_hash is None:
                        stats["new"] += 1
                    else:
                        stats["updated"] += 1
                    to_index.append((info, filepath, old_hash, current_hash))
                else:
                    stats["unchanged"] += 1
            except Exception as e:
                print(f"Failed to hash {path_str}: {e}", file=sys.stderr)
                stats["failed"] += 1
                if path_str in registry:
                    new_registry[path_str] = registry[path_str]

        # Execute indexing for new/changed files
        if to_index:
            # We load model only when there's actual indexing to do
            model = self.model
            col = self.collection

            for info, filepath, old_hash, new_hash in to_index:
                # 1. Clean up old chunks for this file
                if old_hash is not None:
                    # ChromaDB metadata allows filtering or we delete by ID prefix matching
                    # Since chunk IDs start with rel_path, we can query or just delete
                    # ChromaDB doesn't support wildcards for IDs easily, so we query the IDs first
                    try:
                        existing = col.get(where={"source": info["path"]})
                        if existing and existing["ids"]:
                            col.delete(ids=existing["ids"])
                    except Exception as e:
                        print(f"Error purging old chunks for {info['rel_path']}: {e}", file=sys.stderr)

                # 2. Chunk markdown
                chunks = self.chunk_markdown(filepath, info["rel_path"])
                if not chunks:
                    continue

                ids = [c["chunk_id"] for c in chunks]
                texts = [c["text"] for c in chunks]
                metadatas = [{
                    "source": info["path"],
                    "rel_path": info["rel_path"],
                    "project": info["project"],
                    "category": info["category"],
                    "subcategory": info["subcategory"],
                    "title": c["title"],
                    "content_hash": new_hash,
                    "linked_concepts": ",".join(c["linked_concepts"])
                } for c in chunks]

                # Generate embeddings
                try:
                    embeddings = [[float(val) for val in e] for e in model.embed(texts)]
                    col.add(
                        ids=ids,
                        embeddings=embeddings,
                        documents=texts,
                        metadatas=metadatas
                    )
                except Exception as e:
                    print(f"Failed indexing chunks for {info['rel_path']}: {e}", file=sys.stderr)
                    stats["failed"] += 1

        # 3. Detect deleted files and remove them from DB
        deleted_paths = set(registry.keys()) - active_paths
        if deleted_paths:
            col = self.collection
            for path in deleted_paths:
                try:
                    existing = col.get(where={"source": path})
                    if existing and existing["ids"]:
                        col.delete(ids=existing["ids"])
                    print(f"Purged deleted file from index: {path}", file=sys.stderr)
                except Exception as e:
                    print(f"Error purging deleted file {path}: {e}", file=sys.stderr)

        self.save_registry(new_registry)
        return stats

    def compute_bm25_scores(self, query: str, documents: List[str]) -> List[float]:
        """Compute pure-Python BM25 scores for a list of candidate documents."""
        import math
        query_terms = [t.lower() for t in re.findall(r"\w+", query) if len(t) > 1]
        if not query_terms or not documents:
            return [0.0] * len(documents)
        
        doc_terms_list = []
        for doc in documents:
            doc_terms_list.append([t.lower() for t in re.findall(r"\w+", doc)])
        
        doc_count = len(documents)
        df = {}
        for terms in doc_terms_list:
            unique_terms = set(terms)
            for term in unique_terms:
                df[term] = df.get(term, 0) + 1
                
        k1 = 1.5
        b = 0.75
        avg_doc_len = sum(len(terms) for terms in doc_terms_list) / max(doc_count, 1)
        
        scores = []
        for terms in doc_terms_list:
            score = 0.0
            doc_len = len(terms)
            term_counts = {}
            for term in terms:
                term_counts[term] = term_counts.get(term, 0) + 1
                
            for q_term in query_terms:
                if q_term in term_counts:
                    n = df.get(q_term, 0)
                    idf = math.log((doc_count - n + 0.5) / (n + 0.5) + 1.0)
                    tf = term_counts[q_term]
                    tf_score = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / max(avg_doc_len, 1)))
                    score += idf * tf_score
            scores.append(score)
            
        max_score = max(scores) if scores else 0
        if max_score > 0:
            scores = [s / max_score for s in scores]
        return scores

    def search(self, query: str, k: int = 3, project: str = None, hybrid: bool = True) -> List[Dict[str, Any]]:
        """Semantic/Hybrid search across indexed wikis with wikilink expansion."""
        col = self.collection
        model = self.model

        if col.count() == 0:
            return []

        # Query candidate pool (k*4 or at least 20 docs) to run BM25 reranking
        candidate_count = min(col.count(), max(20, k * 4))
        
        query_vector = [[float(val) for val in e] for e in model.embed([query])][0]

        where_filter = None
        if project:
            where_filter = {"project": project}

        results = col.query(
            query_embeddings=[query_vector],
            n_results=candidate_count,
            where=where_filter
        )

        formatted = []
        if not results or not results["ids"] or not results["ids"][0]:
            return []

        # Compute BM25 scores for reranking
        doc_texts = results["documents"][0]
        bm25_scores = self.compute_bm25_scores(query, doc_texts) if hybrid else [0.0] * len(doc_texts)

        seen_ids = set()
        for i in range(len(results["ids"][0])):
            doc_id = results["ids"][0][i]
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            meta = results["metadatas"][0][i]
            
            # Hybrid scoring: 0.7 * dense cosine similarity + 0.3 * sparse BM25 score
            dense_score = 1 - results["distances"][0][i]
            sparse_score = bm25_scores[i]
            final_score = (0.7 * dense_score + 0.3 * sparse_score) if hybrid else dense_score
            
            formatted.append({
                "id": doc_id,
                "document": results["documents"][0][i],
                "metadata": meta,
                "score": final_score
            })

        # Sort candidates based on hybrid score and select top k
        formatted.sort(key=lambda x: x["score"], reverse=True)
        formatted = formatted[:k]

        # Expand sources using Obsidian wikilinks
        expanded_sources = set()
        for res in formatted:
            links = res["metadata"].get("linked_concepts", "")
            if not links:
                continue
            for concept in links.split(","):
                concept = concept.strip()
                if not concept:
                    continue
                linked = col.get(where={"$contains": concept})
                if linked and linked["ids"]:
                    for j, linked_id in enumerate(linked["ids"]):
                        if linked_id in seen_ids:
                            continue
                        is_rel = (
                            linked["metadatas"][j].get("rel_path", "")
                            != res["metadata"].get("rel_path", "")
                        )
                        if not is_rel:
                            continue
                        seen_ids.add(linked_id)
                        expanded_sources.add(linked["metadatas"][j].get("rel_path", ""))
                        formatted.append({
                            "id": linked_id,
                            "document": linked["documents"][j],
                            "metadata": linked["metadatas"][j],
                            "score": res["score"] * 0.9
                        })

        return formatted

    def write_wiki(self, project: str, filename: str, content: str) -> Tuple[str, List[str]]:
        """Write new wiki entry to project directives folder and auto-link related docs."""
        project_dir = PROJECTS_DIR / project
        if not project_dir.exists():
            raise ValueError(f"Project directory {project_dir} does not exist.")

        directives_dir = project_dir / "directives"
        
        # Check if wiki_concepts exists inside directives, otherwise write directly in directives
        concepts_dir = directives_dir / "wiki_concepts"
        if concepts_dir.exists():
            target_dir = concepts_dir
        else:
            target_dir = directives_dir
            target_dir.mkdir(parents=True, exist_ok=True)

        # Ensure filename ends with .md
        if not filename.endswith(".md"):
            filename += ".md"

        filepath = target_dir / filename
        
        # Clean markdown formatting (normalize line breaks, etc.)
        content = content.strip()

        # Step 1: Write initial content to file
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        # Step 2: Temporarily index this file so we can find links, OR search before indexing it
        # Actually, let's search for related documents across ALL projects first
        related_links = []
        try:
            # Rebuild index of all OTHER files first to ensure search is fresh
            self.index_all()
            
            # Search using the title/intro of the new wiki entry
            # Extract first 200 chars or title
            search_query = filename.replace(".md", "").replace("_", " ")
            search_results = self.search(query=search_query, k=4, project=None)
            
            # Filter results to find highly relevant docs (score > 0.65) and exclude the file itself
            seen_paths = set()
            for res in search_results:
                src_path = Path(res["metadata"]["source"])
                if src_path == filepath:
                    continue
                
                score = res["score"]
                if score > 0.50 and src_path not in seen_paths:
                    seen_paths.add(src_path)
                    
                    # Calculate relative path from target_dir to src_path
                    try:
                        # Find path relative to PROJECTS_DIR or just a clean relative path
                        # If both are in projects, we can compute relative path
                        rel_link = os.path.relpath(src_path, start=target_dir)
                        # Normalize path separators for markdown
                        rel_link = rel_link.replace("\\", "/")
                        related_links.append(f"- [{src_path.name}]({rel_link}) (Similarity: {score:.2f})")
                    except Exception:
                        related_links.append(f"- [{src_path.name}](file://{src_path.as_posix()}) (Similarity: {score:.2f})")
        except Exception as e:
            print(f"Auto-linking failed: {e}", file=sys.stderr)

        # Step 3: Append related docs section if any found
        if related_links:
            related_section = "\n\n## Related Knowledge\n" + "\n".join(related_links) + "\n"
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(related_section)

        # Step 4: Re-index specifically to get the final chunk with related links
        self.index_all()

        return str(filepath), related_links

    def stats(self) -> Dict[str, Any]:
        """Retrieve corpus stats."""
        col = self.collection
        registry = self.load_registry()

        total_chunks = col.count()
        total_files = len(registry)

        project_counts = {}
        for path, _ in registry.items():
            try:
                rel = Path(path).relative_to(PROJECTS_DIR)
                project = rel.parts[0]
                project_counts[project] = project_counts.get(project, 0) + 1
            except Exception:
                project_counts["unknown"] = project_counts.get("unknown", 0) + 1

        db_size_bytes = 0
        if DB_DIR.exists():
            for f in DB_DIR.glob("**/*"):
                if f.is_file():
                    db_size_bytes += f.stat().st_size

        return {
            "total_files": total_files,
            "total_chunks": total_chunks,
            "projects": project_counts,
            "db_size_mb": db_size_bytes / (1024 * 1024)
        }

    def consolidate_wiki(self, project: str) -> Dict[str, Any]:
        """Deduplicate and consolidate redundant wiki markdown files under a project's directives/wiki_concepts or design_wiki_concepts."""
        from collections import defaultdict
        
        project_dir = PROJECTS_DIR / project
        if not project_dir.exists():
            return {"status": "error", "message": f"Project directory {project_dir} does not exist."}

        directives_dir = project_dir / "directives"
        concepts_dir = directives_dir / "wiki_concepts"
        if not concepts_dir.exists():
            concepts_dir = directives_dir / "design_wiki_concepts"
            
        if not concepts_dir.exists():
            return {"status": "error", "message": "No wiki_concepts/ or design_wiki_concepts/ directory found."}

        md_files = list(concepts_dir.glob("**/*.md"))
        if len(md_files) < 2:
            return {"status": "success", "message": "Fewer than 2 concept files. No consolidation needed.", "merged": []}

        merged_count = 0
        merged_details = []
        
        file_contents = {}
        for f in md_files:
            try:
                with open(f, "r", encoding="utf-8") as file:
                    file_contents[f] = file.read()
            except Exception:
                pass
                
        already_merged = set()
        for i in range(len(md_files)):
            f1 = md_files[i]
            if f1 in already_merged or f1 not in file_contents:
                continue
                
            for j in range(i + 1, len(md_files)):
                f2 = md_files[j]
                if f2 in already_merged or f2 not in file_contents:
                    continue
                    
                stem1 = f1.stem.lower().replace("_", " ").replace("-", " ")
                stem2 = f2.stem.lower().replace("_", " ").replace("-", " ")
                
                words1 = set(re.findall(r"\w+", stem1))
                words2 = set(re.findall(r"\w+", stem2))
                common_words = words1.intersection(words2)
                
                is_duplicate = False
                if len(common_words) >= min(len(words1), len(words2)) and len(common_words) > 0:
                    is_duplicate = True
                
                if is_duplicate:
                    # Target the file with the shorter filename as the master concept
                    if len(f1.name) > len(f2.name):
                        f1, f2 = f2, f1
                        
                    content1 = file_contents[f1].strip()
                    content2 = file_contents[f2].strip()
                    
                    merged_content = f"{content1}\n\n## Consolidated Concept: {f2.stem.replace('_', ' ').title()}\n{content2}"
                    
                    try:
                        with open(f1, "w", encoding="utf-8") as file:
                            file.write(merged_content)
                            
                        f2.unlink()
                        already_merged.add(f2)
                        
                        merged_count += 1
                        merged_details.append(f"Merged duplicate {f2.name} into {f1.name}")
                        file_contents[f1] = merged_content
                    except Exception as e:
                        print(f"Error merging {f2} into {f1}: {e}", file=sys.stderr)
                        
        if merged_count > 0:
            self.index_all(force=True)
            
        return {
            "status": "success",
            "message": f"Consolidated {merged_count} duplicate wiki documents.",
            "merged": merged_details
        }

    def init_project(self, project_name: str, variant: str = "wiki") -> Dict[str, Any]:
        """Bootstrap the Harness Engineering Framework structure in a new or existing project folder."""
        project_dir = PROJECTS_DIR / project_name
        
        # 1. Create Directories
        dirs_to_create = [
            project_dir / "directives",
            project_dir / "directives" / ("wiki_concepts" if variant == "wiki" else "design_wiki_concepts"),
            project_dir / "execution" / "core",
            project_dir / "execution" / "utils",
            project_dir / "execution" / "scratch",
            project_dir / "state",
            project_dir / "project",
        ]
        
        created_dirs = []
        for d in dirs_to_create:
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)
                created_dirs.append(str(d.relative_to(PROJECTS_DIR) if d != project_dir else d.name))

        # 2. Write standard documents
        files_written = []
        
        agents_md = project_dir / "AGENTS.md"
        if not agents_md.exists():
            agents_md.write_text(f"# Harness Engineering Framework — {project_name}\n\nMUST read at EVERY session start AND end.\n\n## Project Overview\nThis repository contains the {project_name} workspace structured under a deterministic 3-layer architecture.\n\n## Lifecycle Status\n| Phase | Status | Description |\n|---|---|---|\n| PHASE_ONE | `[ ]` Pending | Initialization and Setup |\n\n## Lifecycle Protocol\n- **Start:** Read `directives/progress.md` and `directives/session-handoff.md`\n- **End:** Save learnings to inbox, run wiki maintainer, and update `directives/progress.md`\n", encoding="utf-8")
            files_written.append("AGENTS.md")

        claude_md = project_dir / "CLAUDE.md"
        if not claude_md.exists():
            claude_md.write_text("# CLAUDE.md\nRefer to [AGENTS.md](AGENTS.md) for workspace lifecycle details.\n", encoding="utf-8")
            files_written.append("CLAUDE.md")

        # Create wiki inbox
        inbox_name = "wiki_inbox.md" if variant == "wiki" else "design_wiki.md"
        inbox_file = project_dir / "directives" / inbox_name
        if not inbox_file.exists():
            label = "Wiki Inbox" if variant == "wiki" else "Design Wiki Inbox"
            inbox_file.write_text(f"# {label}\n\nAppend raw lessons, API observations, and style guidelines here.\n", encoding="utf-8")
            files_written.append(f"directives/{inbox_name}")

        # Create progress.md
        progress_file = project_dir / "directives" / "progress.md"
        if not progress_file.exists():
            progress_file.write_text(f"# Project Progress Log — {project_name}\n\n- **2026-06-01:** System bootstrapped using Local-Memory-RAG MCP bootstrapper.\n", encoding="utf-8")
            files_written.append("directives/progress.md")

        # Create session-handoff.md
        handoff_file = project_dir / "directives" / "session-handoff.md"
        if not handoff_file.exists():
            handoff_file.write_text(f"# Session Handoff\n\n## Next Action\nComplete phase one requirements.\n\n## CLI Startup Commands\n`make check`\n", encoding="utf-8")
            files_written.append("directives/session-handoff.md")

        # Create state files
        state_file = project_dir / "state" / "workflow_state.json"
        if not state_file.exists():
            import json
            state_data = {
                "current_phase": "PHASE_ONE",
                "completed_steps": [],
                "history": []
            }
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(state_data, f, indent=2)
            files_written.append("state/workflow_state.json")

        feature_file = project_dir / "state" / "feature_list.json"
        if not feature_file.exists():
            import json
            feature_data = {
                "phases": [
                    {"id": "PHASE_ONE", "name": "System Setup", "completed": False}
                ]
            }
            with open(feature_file, "w", encoding="utf-8") as f:
                json.dump(feature_data, f, indent=2)
            files_written.append("state/feature_list.json")

        # Create bootstrap scripts
        init_sh = project_dir / "init.sh"
        if not init_sh.exists():
            init_sh.write_text("#!/bin/bash\n# Bootstrap virtual environment and workspace\necho \"Bootstrapping Harness environment...\"\npython3 -m venv .venv\nsource .venv/bin/activate\nif [ -f requirements.txt ]; then\n  pip install -r requirements.txt\nfi\necho \"Workspace bootstrap complete.\"\n", encoding="utf-8")
            try:
                os.chmod(init_sh, 0o755)
            except Exception:
                pass
            files_written.append("init.sh")

        gitignore = project_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(".venv/\n.tmp/\n.env\n__pycache__/\n", encoding="utf-8")
            files_written.append(".gitignore")

        return {
            "status": "success",
            "message": f"Successfully initialized Harness framework in {project_name}.",
            "created_directories": created_dirs,
            "created_files": files_written
        }
