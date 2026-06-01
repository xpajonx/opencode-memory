import os
import sys
import hashlib
import json
import re
import time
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

    def derive_importance_rating(self, rel_path: str, text: str) -> str:
        """Derive importance rating for metadata tagging."""
        path_lower = rel_path.lower()
        if "agents.md" in path_lower or "claude.md" in path_lower or "workflow_state.json" in path_lower or "feature_list.json" in path_lower:
            return "critical"
        elif "scratch" in path_lower:
            return "low"
        elif "directives" in path_lower and not ("concepts" in path_lower or "wiki" in path_lower):
            return "high"
        return "medium"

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

                mtime_val = os.path.getmtime(filepath) if filepath.exists() else time.time()
                imp = self.derive_importance_rating(info["rel_path"], "")
                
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
                    "linked_concepts": ",".join(c["linked_concepts"]),
                    "created_at": str(mtime_val),
                    "updated_at": str(mtime_val),
                    "last_accessed": str(time.time()),
                    "access_count": "0",
                    "importance": imp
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

    def compute_recency_score(self, created_at_str: str) -> float:
        """Compute an exponential decay recency score based on creation timestamp (half-life of 14 days)."""
        import math
        try:
            created_at = float(created_at_str)
            age_days = (time.time() - created_at) / (24 * 3600)
            return math.exp(-0.05 * max(0.0, age_days))
        except Exception:
            return 1.0

    def compute_importance_score(self, importance_str: str) -> float:
        """Translate metadata importance string into numeric multiplier score."""
        imp = str(importance_str or "").lower()
        if imp == "critical":
            return 1.0
        elif imp == "high":
            return 0.7
        elif imp == "medium":
            return 0.5
        elif imp == "low":
            return 0.2
        return 0.5

    def search(self, query: str, k: int = 3, project: str = None, hybrid: bool = True) -> List[Dict[str, Any]]:
        """Semantic/Hybrid search across indexed wikis with Recency & Importance weighting (v2)."""
        col = self.collection
        model = self.model

        if col.count() == 0:
            return []

        # Query candidates (k*4 or at least 20 docs) to run BM25/Recency reranking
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

        doc_texts = results["documents"][0]
        bm25_scores = self.compute_bm25_scores(query, doc_texts) if hybrid else [0.0] * len(doc_texts)

        seen_ids = set()
        for i in range(len(results["ids"][0])):
            doc_id = results["ids"][0][i]
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            meta = results["metadatas"][0][i]
            
            dense_score = 1 - results["distances"][0][i]
            sparse_score = bm25_scores[i]
            
            # Extract new v2 metrics
            recency_score = self.compute_recency_score(meta.get("created_at", str(time.time())))
            importance_score = self.compute_importance_score(meta.get("importance", "medium"))
            
            # v2 Formula: 0.45 * Dense + 0.30 * BM25 + 0.15 * Recency + 0.10 * Importance
            if hybrid:
                final_score = (0.45 * dense_score) + (0.30 * sparse_score) + (0.15 * recency_score) + (0.10 * importance_score)
            else:
                final_score = dense_score
            
            formatted.append({
                "id": doc_id,
                "document": results["documents"][0][i],
                "metadata": meta,
                "score": final_score
            })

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

    def explain_search(self, query: str, k: int = 3, project: str = None) -> List[Dict[str, Any]]:
        """Explain search query ranking parameters with detailed mathematical score breakdowns."""
        col = self.collection
        model = self.model

        if col.count() == 0:
            return []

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

        doc_texts = results["documents"][0]
        bm25_scores = self.compute_bm25_scores(query, doc_texts)

        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i]
            
            dense_score = 1 - results["distances"][0][i]
            sparse_score = bm25_scores[i]
            recency_score = self.compute_recency_score(meta.get("created_at", str(time.time())))
            importance_score = self.compute_importance_score(meta.get("importance", "medium"))
            
            final_score = (0.45 * dense_score) + (0.30 * sparse_score) + (0.15 * recency_score) + (0.10 * importance_score)
            
            formatted.append({
                "rel_path": meta["rel_path"],
                "title": meta.get("title", "Unknown"),
                "dense": dense_score,
                "bm25": sparse_score,
                "recency": recency_score,
                "importance": importance_score,
                "final": final_score
            })

        formatted.sort(key=lambda x: x["final"], reverse=True)
        return formatted[:k]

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

    def restore_session_state(self, project: str) -> Dict[str, Any]:
        """Session Restoration Engine (Phase 1): Parses Harness state logs and auto-restores context."""
        project_dir = PROJECTS_DIR / project
        if not project_dir.exists():
            return {"status": "error", "message": f"Project directory {project_dir} does not exist."}

        directives = project_dir / "directives"
        state = project_dir / "state"

        progress = directives / "progress.md"
        handoff = directives / "session-handoff.md"
        goals = state / "current-goals.md"
        issues = state / "open-issues.md"
        decisions = state / "active-decisions.md"

        active_goals = []
        blockers = []
        discoveries = []
        full_content = ""

        def parse_items(filepath, only_bullet_points=True):
            if not filepath.exists():
                return []
            try:
                content = filepath.read_text(encoding="utf-8")
                items = []
                for line in content.split("\n"):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if only_bullet_points:
                        if line.startswith("-"):
                            clean = re.sub(r"^-\s*(?:\[[ xX/]\])?\s*", "", line)
                            if clean.strip():
                                items.append(clean.strip())
                    else:
                        clean = re.sub(r"^-\s*(?:\[[ xX/]\])?\s*", "", line)
                        if clean.strip():
                            items.append(clean.strip())
                return items
            except Exception:
                return []

        if goals.exists():
            active_goals.extend(parse_items(goals, only_bullet_points=True))
            full_content += goals.read_text(encoding="utf-8")
        elif handoff.exists():
            handoff_content = handoff.read_text(encoding="utf-8")
            match = re.search(r"## Next Action\s*\n\s*(?:-\s*)?([^\n#]+)", handoff_content)
            if match:
                active_goals.append(match.group(1).strip())
            full_content += handoff_content

        if issues.exists():
            blockers.extend(parse_items(issues, only_bullet_points=True))
            full_content += issues.read_text(encoding="utf-8")
        
        if decisions.exists():
            discoveries.extend(parse_items(decisions, only_bullet_points=False))
            full_content += decisions.read_text(encoding="utf-8")
        
        if progress.exists():
            full_content += "\n" + progress.read_text(encoding="utf-8")

        keywords = " ".join(re.findall(r"\w+", full_content.strip())[:15])
        
        recommended_files = []
        if keywords:
            try:
                results = self.search(keywords, k=4, project=project)
                recommended_files = [res["metadata"]["rel_path"] for res in results]
            except Exception:
                pass

        return {
            "status": "success",
            "project": project,
            "active_goals": active_goals[:5],
            "blockers": blockers[:5],
            "recent_discoveries": discoveries[:5],
            "recommended_files": recommended_files,
            "query_context": keywords[:60]
        }

    def _get_wiki_paths(self, project: str) -> Dict[str, Path]:
        """Detect wiki naming convention for a project."""
        directives = PROJECTS_DIR / project / "directives"
        design_concepts = directives / "design_wiki_concepts"
        wiki_concepts = directives / "wiki_concepts"
        
        if design_concepts.exists():
            return {
                "inbox": directives / "design_wiki.md",
                "concepts": design_concepts,
                "variant": "design_wiki"
            }
        return {
            "inbox": directives / "wiki_inbox.md",
            "concepts": wiki_concepts,
            "variant": "wiki"
        }

    def detect_workspace_deltas(self, project: str) -> Dict[str, List[str]]:
        """Scan project's directives/ for any new, modified, or deleted files compared to wiki_registry.json."""
        project_dir = PROJECTS_DIR / project
        if not project_dir.exists():
            return {"created": [], "modified": [], "deleted": []}

        directives_dir = project_dir / "directives"
        registry = self.load_registry()
        
        discovered_paths = set()
        created = []
        modified = []
        
        if directives_dir.exists():
            for root, _, files in os.walk(directives_dir):
                root_path = Path(root)
                # Skip common noise dirs
                if any(part in root_path.parts for part in (".git", "node_modules", ".venv", "venv", "__pycache__", ".local_vector_db")):
                    continue
                for file in files:
                    if not file.endswith(".md"):
                        continue
                    file_path = root_path / file
                    path_str = str(file_path)
                    discovered_paths.add(path_str)
                    
                    if not file_path.exists():
                        continue
                        
                    current_hash = self.calculate_sha256(file_path)
                    old_hash = registry.get(path_str)
                    
                    if old_hash is None:
                        created.append(path_str)
                    elif old_hash != current_hash:
                        modified.append(path_str)
                        
        # Detect deleted files for this project
        deleted = []
        for path_str in registry.keys():
            try:
                rel = Path(path_str).relative_to(PROJECTS_DIR)
                if rel.parts[0] == project and "directives" in rel.parts:
                    if path_str not in discovered_paths:
                        deleted.append(path_str)
            except Exception:
                pass
                
        return {
            "created": created,
            "modified": modified,
            "deleted": deleted
        }

    def _load_event_store(self, project: str) -> List[Dict[str, Any]]:
        """Load project's state/events.jsonl."""
        project_dir = PROJECTS_DIR / project
        events_file = project_dir / "state" / "events.jsonl"
        if not events_file.exists():
            return []
        
        events = []
        try:
            with open(events_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        events.append(json.loads(line))
        except Exception as e:
            print(f"Error loading event store: {e}", file=sys.stderr)
        return events

    def _append_event(self, project: str, event: Dict[str, Any]):
        """Append a valid Knowledge Event to project's state/events.jsonl."""
        project_dir = PROJECTS_DIR / project
        state_dir = project_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        events_file = state_dir / "events.jsonl"
        
        # Validate schema
        required_keys = ["event_id", "timestamp", "project", "session_id", "event_type", "concept_candidates", "summary", "evidence", "confidence", "source", "schema_version"]
        for key in required_keys:
            if key not in event:
                raise ValueError(f"Missing required field {key} in Knowledge Event schema.")
        
        # Ensure exact type checks
        if not isinstance(event["event_id"], str):
            raise TypeError("event_id must be a string")
        if not isinstance(event["timestamp"], str):
            raise TypeError("timestamp must be a string")
        if not isinstance(event["project"], str):
            raise TypeError("project must be a string")
        if not isinstance(event["session_id"], str):
            raise TypeError("session_id must be a string")
        if not isinstance(event["event_type"], str) or event["event_type"] not in ["hypothesis", "observation", "experiment", "validation", "failure", "decision", "deprecation"]:
            raise ValueError(f"Invalid event_type: {event.get('event_type')}")
        if not isinstance(event["concept_candidates"], list):
            raise TypeError("concept_candidates must be a list of strings")
        if not isinstance(event["summary"], str):
            raise TypeError("summary must be a string")
        if not isinstance(event["evidence"], str):
            raise TypeError("evidence must be a string")
        if not isinstance(event["confidence"], int) or not (1 <= event["confidence"] <= 5):
            raise ValueError("confidence must be an integer between 1 and 5")
        if not isinstance(event["source"], str):
            raise TypeError("source must be a string")
        if not isinstance(event["schema_version"], int):
            raise TypeError("schema_version must be an integer")
            
        try:
            with open(events_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            print(f"Error appending event: {e}", file=sys.stderr)
            raise e

    def reflect_session(self, project: str, conversation_text: str = "", workspace_changes: Dict[str, List[str]] = None, session_id: str = "") -> Dict[str, Any]:
        """Perform Session Reflection. Scans workspace deltas and extracts event-driven knowledge events."""
        if workspace_changes is None:
            workspace_changes = self.detect_workspace_deltas(project)
        
        if not session_id:
            session_id = f"session_{time.strftime('%Y%m%d_%H%M%S')}"

        knowledge_events = []
        
        # 1. Automatically classify concepts from workspace file deltas
        created_paths = workspace_changes.get("created", [])
        modified_paths = workspace_changes.get("modified", [])
        
        for path_str in created_paths:
            p = Path(path_str)
            if "wiki_concepts" in p.parts or "design_wiki_concepts" in p.parts:
                concept_name = p.stem.replace("_", " ").replace("-", " ").title()
                knowledge_events.append({
                    "type": "decision",
                    "concept": concept_name,
                    "evidence": f"Created concept node: {p.name}",
                    "confidence": 1,
                    "source": "diff"
                })
                
        for path_str in modified_paths:
            p = Path(path_str)
            if "wiki_concepts" in p.parts or "design_wiki_concepts" in p.parts:
                concept_name = p.stem.replace("_", " ").replace("-", " ").title()
                knowledge_events.append({
                    "type": "observation",
                    "concept": concept_name,
                    "evidence": f"Modified concept node: {p.name}",
                    "confidence": 1,
                    "source": "diff"
                })

        # 2. Try parsing structured data from conversation_text (JSON / YAML / Markdown sections)
        parsed_structured = False
        text_clean = conversation_text.strip()
        
        # Check for JSON
        if text_clean.startswith("{") and text_clean.endswith("}"):
            try:
                data = json.loads(text_clean)
                if "knowledge_events" in data:
                    knowledge_events.extend(data["knowledge_events"])
                    parsed_structured = True
            except Exception:
                pass
                
        # Check for YAML-like list block of knowledge_events
        if not parsed_structured:
            events_match = re.findall(r"-\s*type:\s*(\w+)\s*\n\s*concept:\s*([^\n]+)(?:\s*\n\s*evidence:\s*([^\n]+))?", conversation_text)
            if events_match:
                for t, c, ev in events_match:
                    knowledge_events.append({
                        "type": t.strip(),
                        "concept": c.strip(),
                        "evidence": ev.strip() if ev else "Session logs",
                        "confidence": 1,
                        "source": "chat"
                    })
                parsed_structured = True

        # Heuristic extraction if raw unformatted text
        if not parsed_structured and conversation_text:
            sentences = re.split(r"[.!?\n]+", conversation_text)
            for s in sentences:
                s_clean = s.strip()
                if not s_clean or len(s_clean) < 10:
                    continue
                
                lower_s = s_clean.lower()
                event_type = None
                
                if any(k in lower_s for k in ["we think", "we believe", "it might", "hypothesis"]):
                    event_type = "hypothesis"
                elif any(k in lower_s for k in ["we tested", "we tried", "testing", "experiment"]):
                    event_type = "experiment"
                elif any(k in lower_s for k in ["improved", "success", "confirmed", "validated", "validation"]):
                    event_type = "validation"
                elif any(k in lower_s for k in ["failed", "bug", "error", "produced noisy", "failure"]):
                    event_type = "failure"
                elif any(k in lower_s for k in ["we decided", "let's use", "decision"]):
                    event_type = "decision"
                elif any(k in lower_s for k in ["deprecated", "no longer recommended", "retired", "deprecation"]):
                    event_type = "deprecation"
                elif any(k in lower_s for k in ["observed", "noticed", "discovered", "learned", "observation"]):
                    event_type = "observation"
                
                if event_type:
                    matched_concept = "General Learning"
                    quoted = re.findall(r"['\"`]([^'\n`\"]+)['\"`]", s_clean)
                    if quoted:
                        matched_concept = quoted[0].title()
                    else:
                        registry = self._load_concept_registry(project)
                        for cid, data in registry.items():
                            cname = data["canonical_name"].lower()
                            if cname.replace("-", " ") in lower_s:
                                matched_concept = data["canonical_name"].title()
                                break
                            for alias in data.get("aliases", []):
                                if alias.lower() in lower_s:
                                    matched_concept = alias.title()
                                    break
                                    
                    knowledge_events.append({
                        "type": event_type,
                        "concept": matched_concept,
                        "evidence": s_clean,
                        "confidence": 1,
                        "source": "chat"
                    })

        # Deduplicate events based on type, concept candidate, and evidence
        seen_events = set()
        deduped_events = []
        import uuid
        canonical_events = []
        
        for ev in knowledge_events:
            e_type = ev.get("type", "observation").lower().strip()
            valid_types = ["hypothesis", "observation", "experiment", "validation", "failure", "decision", "deprecation"]
            if e_type not in valid_types:
                e_type = "observation"
                
            concept_name = ev.get("concept", "General Learning")
            concept_candidate = re.sub(r"[^a-zA-Z0-9\s-]", "", concept_name).strip().replace(" ", "-").lower()
            if not concept_candidate:
                concept_candidate = "general-learning"
                
            evidence = ev.get("evidence", "").strip()
            if not evidence:
                evidence = "Extracted from session logs."
                
            key = (e_type, concept_candidate, evidence.lower())
            if key not in seen_events:
                seen_events.add(key)
                deduped_events.append(ev)
                
                # Build canonical schema v1 event
                event_id = str(uuid.uuid4())
                timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                summary = f"{e_type.title()}: {concept_name}"
                confidence = ev.get("confidence", 1)
                if not isinstance(confidence, int) or not (1 <= confidence <= 5):
                    confidence = 1
                source = ev.get("source", "chat")
                
                canonical_event = {
                    "event_id": event_id,
                    "timestamp": timestamp,
                    "project": project,
                    "session_id": session_id,
                    "event_type": e_type,
                    "concept_candidates": [concept_candidate],
                    "summary": summary,
                    "evidence": evidence,
                    "confidence": confidence,
                    "source": source,
                    "schema_version": 1
                }
                canonical_events.append(canonical_event)

        # Write each canonical event to event store
        for ev in canonical_events:
            self._append_event(project, ev)

        # Write Session Learning Report
        project_dir = PROJECTS_DIR / project
        sessions_dir = project_dir / "directives" / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        
        date_str = time.strftime("%Y-%m-%d")
        report_file = sessions_dir / f"{date_str}.md"
        
        if report_file.exists():
            report_file = sessions_dir / f"{date_str}_{int(time.time() % 100000)}.md"

        import yaml
        yaml_events = []
        for ev in canonical_events:
            yaml_events.append({
                "type": ev["event_type"],
                "concept": ev["concept_candidates"][0].replace("-", " ").title(),
                "evidence": ev["evidence"],
                "confidence": ev["confidence"]
            })
            
        yaml_content = yaml.dump({"knowledge_events": yaml_events}, default_flow_style=False)

        report_content = f"""---
date: {date_str}
project: {project}
---
# Session Learning Report — {date_str}

## Knowledge Events
```yaml
{yaml_content.strip()}
```
"""
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_content)

        return {
            "status": "success",
            "report_path": str(report_file),
            "knowledge_events": yaml_events,
            "canonical_events": canonical_events
        }

    def _load_concept_registry(self, project: str) -> Dict[str, Any]:
        """Load project's state/concept_registry.json."""
        project_dir = PROJECTS_DIR / project
        reg_file = project_dir / "state" / "concept_registry.json"
        if reg_file.exists():
            try:
                with open(reg_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_concept_registry(self, project: str, registry: Dict[str, Any]):
        """Save project's state/concept_registry.json."""
        project_dir = PROJECTS_DIR / project
        reg_dir = project_dir / "state"
        reg_dir.mkdir(parents=True, exist_ok=True)
        reg_file = reg_dir / "concept_registry.json"
        try:
            with open(reg_file, "w", encoding="utf-8") as f:
                json.dump(registry, f, indent=2)
        except Exception as e:
            print(f"Error saving concept registry: {e}", file=sys.stderr)

    def _resolve_concept(self, project: str, term: str) -> Tuple[str, Dict[str, Any]]:
        """
        Resolve a term (canonical name or alias) against the registry.
        Returns (concept_id, concept_data) if found, otherwise returns (new_id, new_data_stub).
        """
        registry = self._load_concept_registry(project)
        term_clean = term.strip().lower()
        
        # 1. Direct match on canonical name or aliases
        for cid, data in registry.items():
            canonical = data.get("canonical_name", "").lower()
            aliases = [a.lower() for a in data.get("aliases", [])]
            if term_clean == canonical or term_clean in aliases:
                return cid, data

        # 2. Fast semantic/substring check
        for cid, data in registry.items():
            canonical = data.get("canonical_name", "").lower()
            c_words = set(re.findall(r"\w+", canonical))
            t_words = set(re.findall(r"\w+", term_clean))
            if c_words and t_words and len(c_words.intersection(t_words)) >= max(1, min(len(c_words), len(t_words))):
                if term not in data.get("aliases", []):
                    data.setdefault("aliases", []).append(term)
                    self._save_concept_registry(project, registry)
                return cid, data

        # 3. Create a new concept stub if not found
        next_num = len(registry) + 1
        new_id = f"concept_{next_num:03d}"
        
        canonical_name = re.sub(r"[^a-zA-Z0-9\s-]", "", term).strip().replace(" ", "-").lower()
        if not canonical_name:
            canonical_name = f"concept-{next_num}"
            
        new_data = {
            "canonical_name": canonical_name,
            "aliases": [term],
            "status": "candidate",
            "confidence": 1,
            "evidence_count": 0,
            "session_count": 0
        }
        
        registry[new_id] = new_data
        self._save_concept_registry(project, registry)
        return new_id, new_data

    def materialize_concepts(self, project: str) -> Dict[str, Any]:
        """Parse session learning reports, update Concept Registry, and materialize validated concept nodes."""
        project_dir = PROJECTS_DIR / project
        if not project_dir.exists():
            return {"status": "error", "message": f"Project directory {project_dir} does not exist."}

        directives_dir = project_dir / "directives"
        sessions_dir = directives_dir / "sessions"
        if not sessions_dir.exists():
            return {"status": "success", "message": "No session reports found.", "materialized": []}

        paths = self._get_wiki_paths(project)
        concepts_dir = paths["concepts"]
        concepts_dir.mkdir(parents=True, exist_ok=True)

        session_files = sorted(sessions_dir.glob("*.md"))
        if not session_files:
            return {"status": "success", "message": "No session reports found.", "materialized": []}

        latest_report = session_files[-1]
        
        try:
            content = latest_report.read_text(encoding="utf-8")
        except Exception as e:
            return {"status": "error", "message": f"Failed to read latest session report: {e}"}

        date_str = time.strftime("%Y-%m-%d")
        date_match = re.search(r"date:\s*([^\s\n]+)", content)
        if date_match:
            date_str = date_match.group(1).strip()

        # Parse YAML block of knowledge_events
        knowledge_events = []
        yaml_match = re.search(r"```yaml\n(.*?)\n```", content, re.DOTALL)
        if yaml_match:
            try:
                import yaml
                data = yaml.safe_load(yaml_match.group(1))
                if isinstance(data, dict) and "knowledge_events" in data:
                    knowledge_events = data["knowledge_events"]
            except Exception as e:
                print(f"Error parsing YAML from report: {e}", file=sys.stderr)

        if not knowledge_events:
            return {"status": "success", "message": "No knowledge events found to materialize.", "materialized": []}

        registry = self._load_concept_registry(project)
        materialized_log = []

        import yaml
        # Process each event and update registry
        for event in knowledge_events:
            concept_name = event.get("concept", "General Learning")
            event_type = event.get("type", "observation").lower()
            evidence = event.get("evidence", "")
            
            cid, cdata = self._resolve_concept(project, concept_name)
            
            cdata["evidence_count"] = cdata.get("evidence_count", 0) + (1 if evidence else 0)
            cdata["session_count"] = cdata.get("session_count", 0) + 1
            
            confidence = cdata.get("confidence", 1)
            if event_type == "validation":
                confidence = min(5, confidence + 1)
            elif event_type == "failure":
                confidence = max(1, confidence - 1)
            cdata["confidence"] = confidence
            
            current_status = cdata.get("status", "candidate")
            
            if event_type == "deprecation":
                new_status = "deprecated"
            elif cdata["session_count"] >= 5 and cdata["confidence"] >= 4:
                new_status = "canonical"
            elif cdata["evidence_count"] >= 3 or current_status == "validated":
                new_status = "validated"
            elif cdata["session_count"] >= 2:
                new_status = "emerging"
            else:
                new_status = "candidate"
                
            cdata["status"] = new_status
            
            registry[cid] = cdata
            self._save_concept_registry(project, registry)

            concept_file = concepts_dir / f"{cid}.md"
            
            if new_status in ["validated", "canonical"]:
                existing_body = ""
                is_new = not concept_file.exists()

                if not is_new:
                    try:
                        existing_text = concept_file.read_text(encoding="utf-8")
                        fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", existing_text, re.DOTALL)
                        if fm_match:
                            existing_body = fm_match.group(2).strip()
                        else:
                            existing_body = existing_text.strip()
                    except Exception:
                        pass

                learnings_text = f"- **{event_type.title()}**: {evidence}" if evidence else ""
                
                if is_new:
                    body_content = f"# {cdata['canonical_name'].replace('-', ' ').title()}\n\nThis concept is a validated organizational knowledge node.\n\n## Learnings ({date_str})\n{learnings_text}\n"
                else:
                    body_content = existing_body
                    if learnings_text:
                        body_content += f"\n\n## Learnings ({date_str})\n{learnings_text}\n"

                fm_aliases = yaml.dump(cdata.get("aliases", []), default_flow_style=True).strip()
                concept_content = f"""---
concept_id: {cid}
canonical_name: {cdata['canonical_name']}
status: {new_status}
confidence: {cdata['confidence']}
evidence_count: {cdata['evidence_count']}
session_count: {cdata['session_count']}
aliases: {fm_aliases}
---
{body_content}"""

                try:
                    concept_file.write_text(concept_content.strip() + "\n", encoding="utf-8")
                    materialized_log.append(f"Materialized validated node: {cid} ({cdata['canonical_name']}) status={new_status}")
                except Exception as e:
                    print(f"Failed to materialize {cid}: {e}", file=sys.stderr)
                    
            elif new_status == "deprecated":
                if concept_file.exists():
                    try:
                        concept_file.unlink()
                        materialized_log.append(f"Archived/Deleted deprecated node: {cid} ({cdata['canonical_name']})")
                    except Exception as e:
                        print(f"Failed to delete deprecated node {cid}: {e}", file=sys.stderr)
            else:
                if concept_file.exists():
                    try:
                        concept_file.unlink()
                    except Exception:
                        pass
                materialized_log.append(f"Registry updated: {cid} ({cdata['canonical_name']}) status={new_status} (Not materialized on disk)")

        return {
            "status": "success",
            "materialized": materialized_log
        }

    def update_concept_graph(self, project: str) -> Dict[str, Any]:
        """Analyze all materialized concept nodes in a project and establish reciprocal bidirectional ID-based links: [[concept_XXX|Canonical Name]]."""
        project_dir = PROJECTS_DIR / project
        if not project_dir.exists():
            return {"status": "error", "message": f"Project directory {project_dir} does not exist."}

        directives_dir = project_dir / "directives"
        paths = self._get_wiki_paths(project)
        concepts_dir = paths["concepts"]

        if not concepts_dir.exists():
            return {"status": "success", "message": "No concepts directory exists yet.", "links_added_or_normalized": 0}

        concept_files = list(concepts_dir.glob("concept_*.md"))
        if not concept_files:
            return {"status": "success", "message": "No concept files found.", "links_added_or_normalized": 0}

        registry = self._load_concept_registry(project)
        concepts_data = {}
        
        for f in concept_files:
            cid = f.stem
            if cid not in registry:
                continue
                
            try:
                text = f.read_text(encoding="utf-8")
                cdata = registry[cid]
                
                links = set(re.findall(r"\[\[(concept_\d+)(?:\|[^\]]*)?\]\]", text))
                
                concepts_data[cid] = {
                    "path": f,
                    "name": cdata["canonical_name"].replace("-", " ").title(),
                    "text": text,
                    "links": links
                }
            except Exception:
                pass

        connections = {cid: set(data["links"]) for cid, data in concepts_data.items()}

        for cid_a, data_a in concepts_data.items():
            text_lower = data_a["text"].lower()
            fm_match = re.match(r"^---\s*\n.*?\n---\s*\n(.*)$", data_a["text"], re.DOTALL)
            body_text = fm_match.group(1).lower() if fm_match else text_lower

            for cid_b, data_b in concepts_data.items():
                if cid_a == cid_b:
                    continue
                
                bdata = registry[cid_b]
                b_canonical = bdata["canonical_name"].lower()
                b_spaced = b_canonical.replace("-", " ")
                
                matched = False
                if re.search(rf"\b{re.escape(cid_b)}\b", body_text) or \
                   re.search(rf"\b{re.escape(b_canonical)}\b", body_text) or \
                   re.search(rf"\b{re.escape(b_spaced)}\b", body_text):
                    matched = True
                else:
                    for alias in bdata.get("aliases", []):
                        if re.search(rf"\b{re.escape(alias.lower())}\b", body_text):
                            matched = True
                            break
                            
                if matched:
                    connections[cid_a].add(cid_b)

        reciprocal_connections = {cid: set(conn) for cid, conn in connections.items()}
        for cid_a, conns in connections.items():
            for cid_b in conns:
                if cid_b in reciprocal_connections:
                    reciprocal_connections[cid_b].add(cid_a)

        links_added_count = 0
        for cid, data in concepts_data.items():
            filepath = data["path"]
            current_text = data["text"]
            target_links = reciprocal_connections[cid]
            
            target_links = {l for l in target_links if l in concepts_data and l != cid}
            
            if not target_links:
                continue

            fm_match = re.match(r"^(---\s*\n.*?\n---\s*\n)(.*)$", current_text, re.DOTALL)
            if not fm_match:
                continue
                
            header = fm_match.group(1)
            body = fm_match.group(2)
            
            body_clean = re.split(r"\n##\s+(?:Related Knowledge|Related)\b", body, flags=re.IGNORECASE)[0].strip()
            
            related_lines = []
            for target_cid in sorted(target_links):
                target_name = registry[target_cid]["canonical_name"].replace("-", " ").title()
                related_lines.append(f"- [[{target_cid}|{target_name}]] — {target_name}")

            related_section = "\n\n## Related Knowledge\n" + "\n".join(related_lines)
            new_content = header + body_clean + related_section + "\n"

            if new_content != current_text:
                try:
                    filepath.write_text(new_content, encoding="utf-8")
                    links_added_count += len(target_links) - len(data["links"])
                except Exception:
                    pass

        return {
            "status": "success",
            "message": f"Successfully updated bidirectional Graph links across {len(concept_files)} nodes using Concept IDs.",
            "links_added_or_normalized": links_added_count
        }

    def memory_get_events(self, project: str, concept: str = None, event_type: str = None, session_id: str = None) -> List[Dict[str, Any]]:
        """Query Event Store filtered by concept candidate, event type, or session ID."""
        events = self._load_event_store(project)
        filtered = []
        for ev in events:
            if concept:
                c_clean = concept.strip().replace(" ", "-").lower()
                if c_clean not in [c.lower() for c in ev.get("concept_candidates", [])]:
                    continue
            if event_type:
                if ev.get("event_type", "").lower() != event_type.strip().lower():
                    continue
            if session_id:
                if ev.get("session_id", "").lower() != session_id.strip().lower():
                    continue
            filtered.append(ev)
        return filtered

    def memory_get_event(self, project: str, event_id: str) -> Dict[str, Any]:
        """Retrieve a single Knowledge Event by its unique ID."""
        events = self._load_event_store(project)
        for ev in events:
            if ev.get("event_id") == event_id:
                return ev
        raise KeyError(f"Event ID {event_id} not found in project {project}.")

    def memory_explain_event(self, project: str, event_id: str) -> Dict[str, Any]:
        """Explain an event by returning a structured YAML format including type, source, evidence, and confidence."""
        ev = self.memory_get_event(project, event_id)
        return {
            "event": ev["event_id"],
            "type": ev["event_type"],
            "source": ev["source"],
            "evidence": ev["evidence"],
            "confidence": ev["confidence"]
        }

    def session_commit(self, project: str, conversation_text: str = "", workspace_changes: Dict[str, List[str]] = None, session_id: str = "") -> Dict[str, Any]:
        """Master Proactive Session Commit (Sprint 1). Extracts, validates, and persists Knowledge Events (no concept graph/files)."""
        res = self.reflect_session(project, conversation_text, workspace_changes, session_id)
        if res["status"] == "error":
            return res
            
        index_stats = self.index_all(force=True)
        
        return {
            "status": "success",
            "report_path": res["report_path"],
            "knowledge_events": res["knowledge_events"],
            "materialized_log": [],
            "links_updated": 0,
            "index_stats": index_stats
        }

