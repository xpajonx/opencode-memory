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

    def search(self, query: str, k: int = 3, project: str = None) -> List[Dict[str, Any]]:
        """Semantic search across indexed wikis with wikilink expansion."""
        col = self.collection
        model = self.model

        if col.count() == 0:
            return []

        query_vector = [[float(val) for val in e] for e in model.embed([query])][0]

        where_filter = None
        if project:
            where_filter = {"project": project}

        results = col.query(
            query_embeddings=[query_vector],
            n_results=k,
            where=where_filter
        )

        formatted = []
        if not results or not results["ids"] or not results["ids"][0]:
            return []

        seen_ids = set()
        for i in range(len(results["ids"][0])):
            doc_id = results["ids"][0][i]
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            meta = results["metadatas"][0][i]
            formatted.append({
                "id": doc_id,
                "document": results["documents"][0][i],
                "metadata": meta,
                "score": 1 - results["distances"][0][i]
            })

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
