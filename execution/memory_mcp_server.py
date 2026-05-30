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
    try:
        filepath, related = engine.write_wiki(project, filename, content)
    except Exception as e:
        return f"Error: {e}"
    lines = [f"[MEMORY WRITE: Saved to {filepath}]"]
    if related:
        lines.append(f"[AUTO-LINKED: {len(related)} related docs]")
        for link in related:
            lines.append(f"  {link}")
    else:
        lines.append("[AUTO-LINKED: 0 related docs]")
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
