import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.absolute()))

from memory_engine import MemoryEngine
from fastmcp import FastMCP

engine = MemoryEngine()
mcp = FastMCP("memory")

@mcp.tool()
def memory_search(query: str, k: int = 3, project: str = "") -> str:
    try:
        results = engine.search(query, k=k, project=project or None)
    except Exception as e:
        return f"Error: {e}"
    if not results:
        return "[MEMORY: 0 results]"
    lines = [f"[MEMORY SEARCH: {len(results)} results for \"{query}\"]"]
    for res in results:
        meta = res["metadata"]
        lines.append("---")
        lines.append(f"[Source: {meta['rel_path']} | Project: {meta['project']} | Score: {res['score']:.4f}]")
        lines.append(res["document"])
    lines.append("---")
    lines.append("[NO MORE RESULTS]")
    return "\n".join(lines)

@mcp.tool()
def memory_write(project: str, filename: str, content: str) -> str:
    from pathlib import Path
    import os

    project_dir = engine.PROJECTS_DIR / project
    if not project_dir.exists():
        return f"Error: Project directory {project_dir} does not exist."

    directives_dir = project_dir / "directives"
    target_dir = directives_dir / "wiki_concepts" if (directives_dir / "wiki_concepts").exists() else directives_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if not filename.endswith(".md"):
        filename += ".md"
    filepath = target_dir / filename
    filepath.write_text(content.strip())

    related_links = []
    try:
        search_query = filename.replace(".md", "").replace("_", " ")
        results = engine.search(query=search_query, k=4, project=None)
        seen = set()
        for res in results:
            src = Path(res["metadata"]["source"])
            if src == filepath or src in seen:
                continue
            seen.add(src)
            if res["score"] > 0.50:
                rel = os.path.relpath(src, start=target_dir).replace("\\", "/")
                related_links.append(f"- [{src.name}]({rel}) (Similarity: {res['score']:.2f})")
    except Exception as e:
        related_links = []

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
    import time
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
