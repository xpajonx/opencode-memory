import sys
import os
import re
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.absolute()))

import memory_engine as mem
from memory_engine import MemoryEngine
from fastmcp import FastMCP

engine = MemoryEngine()
# Pre-warm: eagerly load the embedding model so first tool call is instant
_ = engine.model

mcp = FastMCP("memory")


@mcp.tool()
def memory_discover(project: str) -> str:
    """Locate wiki folders inside a project's directives/. Returns paths to wiki_inbox.md and wiki_concepts/."""
    project_dir = mem.PROJECTS_DIR / project
    if not project_dir.exists():
        return f"Error: Project directory {project_dir} does not exist."

    directives_dir = project_dir / "directives"
    if not directives_dir.exists():
        return f"Error: No directives/ folder in {project}"

    inbox = directives_dir / "wiki_inbox.md"
    concepts_dir = directives_dir / "wiki_concepts"

    lines = [f"[MEMORY DISCOVER: {project}]"]
    if inbox.exists():
        lines.append(f"Inbox: {inbox}")
    else:
        lines.append(f"Inbox: {inbox} (not yet created)")
    if concepts_dir.exists():
        subdirs = sorted(d.name for d in concepts_dir.iterdir() if d.is_dir())
        if subdirs:
            lines.append(f"Categories ({len(subdirs)}):")
            for s in subdirs:
                files = [f.name for f in (concepts_dir / s).iterdir() if f.suffix == ".md"]
                lines.append(f"  {s}/ ({len(files)} files)")
        else:
            lines.append(f"wiki_concepts/: empty")
    else:
        lines.append(f"wiki_concepts/: (not yet created)")
    return "\n".join(lines)


@mcp.tool()
def memory_search(query: str, k: int = 3, project: str = "") -> str:
    try:
        results = engine.search(query, k=k, project=project or None)
    except Exception as e:
        return f"Error: {e}"
    if not results:
        return "[MEMORY SEARCH: 0 results]"
    lines = [f"[MEMORY SEARCH: {len(results)} results for \"{query}\"]"]
    for res in results:
        meta = res["metadata"]
        lines.append("---")
        lines.append(f"[Source: {meta['rel_path']} | Project: {meta['project']} | Score: {res['score']:.4f}]")
        lines.append(res["document"])
    lines.append("---\n[NO MORE RESULTS]")
    return "\n".join(lines)


@mcp.tool()
def memory_list(project: str = "") -> str:
    """List all indexed files, optionally filtered by project."""
    try:
        registry = engine.load_registry()
    except Exception as e:
        return f"Error: {e}"
    if not registry:
        return "[MEMORY LIST: 0 files]"

    files_by_project = {}
    for file_path, hash_val in registry.items():
        try:
            rel_path = Path(file_path).relative_to(mem.PROJECTS_DIR)
            proj = rel_path.parts[0]
        except Exception:
            rel_path = Path(file_path).name
            proj = "unknown"
        if project and proj != project:
            continue
        files_by_project.setdefault(proj, []).append((str(rel_path), hash_val[:8]))

    if not files_by_project:
        return f"[MEMORY LIST: 0 files for project \"{project}\"]"

    lines = [f"[MEMORY LIST: {sum(len(v) for v in files_by_project.values())} files]"]
    for proj in sorted(files_by_project):
        lines.append(f"  {proj}/ ({len(files_by_project[proj])} files)")
        for rel_path, h in sorted(files_by_project[proj]):
            lines.append(f"    {rel_path}")
    return "\n".join(lines)


@mcp.tool()
def memory_delete(path: str) -> str:
    """Delete a wiki file from disk and remove its chunks from the index.
    Path is relative to ~/projects, e.g. 'research-slide/directives/some-note.md'."""
    full_path = mem.PROJECTS_DIR / path
    if not full_path.exists():
        return f"Error: {full_path} does not exist."

    try:
        col = engine.collection
        existing = col.get(where={"source": str(full_path)})
        if existing and existing["ids"]:
            col.delete(ids=existing["ids"])
        full_path.unlink()

        registry = engine.load_registry()
        if str(full_path) in registry:
            del registry[str(full_path)]
            engine.save_registry(registry)

        return f"[MEMORY DELETE: Removed {path}]"
    except Exception as e:
        return f"Error deleting {path}: {e}"


@mcp.tool()
def memory_inbox_write(project: str, content: str) -> str:
    """Append raw learning content to wiki_inbox.md for later organization."""
    project_dir = mem.PROJECTS_DIR / project
    if not project_dir.exists():
        return f"Error: Project directory {project_dir} does not exist."

    inbox = project_dir / "directives" / "wiki_inbox.md"
    inbox.parent.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y-%m-%d %H:%M")
    entry = f"\n## Ingest {timestamp}\n\n{content.strip()}\n"
    inbox.write_text(inbox.read_text() + entry) if inbox.exists() else inbox.write_text(f"# Wiki Inbox\n{entry}")

    return f"[MEMORY INBOX: Appended to {inbox}]"


@mcp.tool()
def memory_inbox_read(project: str) -> str:
    """Read the current wiki_inbox.md content."""
    inbox = mem.PROJECTS_DIR / project / "directives" / "wiki_inbox.md"
    if not inbox.exists():
        return "[MEMORY INBOX: Empty]"
    return inbox.read_text()


@mcp.tool()
def memory_write(project: str, filename: str, content: str) -> str:
    """Write a new wiki entry directly to wiki_concepts/. Creates the file and indexes it."""
    project_dir = mem.PROJECTS_DIR / project
    if not project_dir.exists():
        return f"Error: Project directory {project_dir} does not exist."

    targets_dir = project_dir / "directives" / "wiki_concepts"
    targets_dir.mkdir(parents=True, exist_ok=True)

    if not filename.endswith(".md"):
        filename += ".md"
    filepath = targets_dir / filename
    filepath.write_text(content.strip())

    related_links = []
    try:
        query = filename.replace(".md", "").replace("_", " ")
        results = engine.search(query=query, k=4, project=None)
        seen = set()
        for res in results:
            src = Path(res["metadata"]["source"])
            if src == filepath or src in seen:
                continue
            seen.add(src)
            if res["score"] > 0.50:
                rel = os.path.relpath(src, start=targets_dir).replace("\\", "/")
                related_links.append(f"- [{src.name}]({rel}) (Similarity: {res['score']:.2f})")
    except Exception:
        pass

    if related_links:
        filepath.write_text(filepath.read_text() + "\n\n## Related Knowledge\n" + "\n".join(related_links) + "\n")

    s = engine.index_all()

    lines = [f"[MEMORY WRITE: Saved to {filepath}]"]
    if related_links:
        lines.append(f"[AUTO-LINKED: {len(related_links)} related docs]")
        for link in related_links:
            lines.append(f"  {link}")
    else:
        lines.append("[AUTO-LINKED: 0 related docs]")
    lines.append(f"[INDEX: {s['new']} new, {s['updated']} updated]")
    return "\n".join(lines)


@mcp.tool()
def memory_organize(project: str) -> str:
    """Organize wiki_inbox.md: parse into concepts, file into wiki_concepts/<category>/, add wikilinks, clear inbox."""
    project_dir = mem.PROJECTS_DIR / project
    if not project_dir.exists():
        return f"Error: Project directory {project_dir} does not exist."

    inbox = project_dir / "directives" / "wiki_inbox.md"
    if not inbox.exists():
        return "[MEMORY ORGANIZE: No wiki_inbox.md found]"

    source = inbox.read_text().strip()
    if not source:
        return "[MEMORY ORGANIZE: Inbox is empty]"

    concepts_dir = project_dir / "directives" / "wiki_concepts"
    concepts_dir.mkdir(parents=True, exist_ok=True)

    sections = re.split(r"\n##\s+", source)
    if not sections or (len(sections) == 1 and "Wiki Inbox" in sections[0]):
        return "[MEMORY ORGANIZE: No concept sections found in inbox]"

    header = sections.pop(0)  # "# Wiki Inbox" preamble

    processed = []
    skipped = []

    for section in sections:
        lines = section.strip().split("\n")
        title = lines[0].strip() if lines else "untitled"
        body = "\n".join(lines[1:]).strip()

        if not title or not body:
            continue

        safe_name = re.sub(r"[^a-zA-Z0-9_\-\s]", "", title).strip().replace(" ", "_").lower()
        if not safe_name:
            safe_name = f"concept_{int(time.time())}"

        cats = sorted(d.name for d in concepts_dir.iterdir() if d.is_dir())

        best_cat = None
        best_score = 0.0
        if cats:
            try:
                cat_queries = [f"concept about {c.replace('_', ' ')}" for c in cats]
                cat_embeddings = list(engine.model.embed(cat_queries))
                concept_embedding = list(engine.model.embed([f"{title}: {body[:200]}"]))[0]

                for i, cat_emb in enumerate(cat_embeddings):
                    sim = sum(a * b for a, b in zip(concept_embedding, cat_emb)) / (
                        (sum(a * a for a in concept_embedding) ** 0.5) * (sum(b * b for b in cat_emb) ** 0.5) + 1e-10
                    )
                    if sim > best_score:
                        best_score = sim
                        best_cat = cats[i]
            except Exception:
                pass

        cat_dir = concepts_dir / (best_cat if best_cat and best_score > 0.55 else f"topic_{safe_name}")
        cat_dir.mkdir(parents=True, exist_ok=True)

        existing_files = sorted(cat_dir.glob("*.md"))

        related_links = []
        try:
            results = engine.search(query=f"{title}: {body[:200]}", k=3, project=project)
            seen = set()
            for res in results:
                src = Path(res["metadata"]["source"])
                if src in seen:
                    continue
                seen.add(src)
                if res["score"] > 0.60:
                    rel = os.path.relpath(src, start=cat_dir).replace("\\", "/")
                    related_links.append(f"- [{src.stem.replace('_', ' ')}]({rel})")
        except Exception:
            pass

        concept_content = f"# {title}\n\n{body}\n"
        if related_links:
            concept_content += "\n## Related\n" + "\n".join(related_links) + "\n"

        concept_content += f"\n---\n*Organized from inbox on {time.strftime('%Y-%m-%d %H:%M')}*\n"

        concept_file = cat_dir / f"{safe_name}.md"
        concept_file.write_text(concept_content)

        link_ref = f"[[{safe_name}]]"
        for ef in existing_files:
            existing_content = ef.read_text()
            if link_ref not in existing_content and title not in existing_content:
                ef.write_text(existing_content.rstrip() + f"\n- {link_ref} — {title}\n")
                if ef not in related_links:
                    pass  # already linked above

        processed.append(f"  {concept_file} {'→ ' + best_cat if best_cat else ''}")

    inbox.write_text("# Wiki Inbox\n")
    s = engine.index_all()

    lines = [f"[MEMORY ORGANIZE: Filed {len(processed)} concepts into {project}]"]
    for p in processed:
        lines.append(p)
    if skipped:
        lines.append(f"[Skipped: {len(skipped)}]")
    lines.append(f"[INDEX: {s['new']} new, {s['updated']} updated]")
    lines.append(f"[Inbox cleared]")
    return "\n".join(lines)


@mcp.tool()
def memory_stats() -> str:
    try:
        stats = engine.stats()
    except Exception as e:
        return f"Error: {e}"
    lines = ["[MEMORY STATS]"]
    lines.append(f"Total docs: {stats['total_files']}")
    lines.append(f"Total chunks: {stats['total_chunks']}")
    lines.append("Projects:")
    for proj, count in sorted(stats["projects"].items()):
        lines.append(f"  - {proj}: {count}")
    lines.append(f"DB size: {stats['db_size_mb']:.2f} MB")
    return "\n".join(lines)


@mcp.tool()
def memory_index(force: bool = False) -> str:
    start = time.time()
    try:
        s = engine.index_all(force=force)
    except Exception as e:
        return f"Error: {e}"
    duration = time.time() - start
    return (
        f"[MEMORY INDEX: {s['scanned']} files scanned, "
        f"{s['new']} new, {s['updated']} updated, "
        f"{s['unchanged']} unchanged, {s['failed']} failed "
        f"in {duration:.2f}s]"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
