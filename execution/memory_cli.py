import sys
import argparse
import time
import re
from pathlib import Path

# Add execution directory to sys.path to load memory_engine correctly
sys.path.insert(0, str(Path(__file__).parent.absolute()))

from memory_engine import MemoryEngine
import memory_engine as mem
from tui_renderer import TUIRenderer

def format_search(query: str, project: str = None, k: int = 3, hybrid: bool = True):
    engine = MemoryEngine()
    try:
        results = engine.search(query, k=k, project=project, hybrid=hybrid)
    except Exception as e:
        print(TUIRenderer.render_panel("Search Failure", [f"Error during search: {e}"], status="error"))
        sys.exit(1)

    if not results:
        print(TUIRenderer.render_panel("Search: 0 results", [f"No matching documents for: '{query}'"], status="search"))
        return

    lines = [f"Query: \"{query}\"", f"Candidates returned: {len(results)}", ""]
    for idx, res in enumerate(results):
        meta = res["metadata"]
        lines.append(f"{idx+1}. [{meta['rel_path']}] (Similarity: {res['score']:.4f})")
        lines.append(f"   Excerpt: {res['document'][:180].replace(chr(10), ' ')}...")
        lines.append("")
        
    print(TUIRenderer.render_panel("Semantic Search Results", lines, status="search"))

def format_write(project: str, filename: str, content: str):
    engine = MemoryEngine()
    try:
        filepath, related = engine.write_wiki(project, filename, content)
    except Exception as e:
        print(TUIRenderer.render_panel("Write Failure", [f"Error writing wiki entry: {e}"], status="error"))
        sys.exit(1)

    lines = [
        f"Saved to: {Path(filepath).name}",
        f"Auto-linked relations: {len(related)}"
    ]
    for r in related:
        lines.append(f"  {r}")
        
    print(TUIRenderer.render_panel("Direct Wiki Write", lines, status="write"))

def format_index(force: bool = False):
    start_time = time.time()
    engine = MemoryEngine()
    try:
        stats = engine.index_all(force=force)
    except Exception as e:
        print(TUIRenderer.render_panel("Indexing Failure", [f"Error during indexing: {e}"], status="error"))
        sys.exit(1)
        
    duration = time.time() - start_time
    lines = [
        f"Files Scanned: {stats['scanned']}",
        f"New Indexed:   {stats['new']}",
        f"Updated:       {stats['updated']}",
        f"Unchanged:     {stats['unchanged']}",
        f"Failed:        {stats['failed']}",
        f"Duration:      {duration:.2f}s"
    ]
    print(TUIRenderer.render_panel("Incremental Indexing", lines, status="index"))

def format_stats():
    engine = MemoryEngine()
    try:
        stats = engine.stats()
    except Exception as e:
        print(TUIRenderer.render_panel("Stats Failure", [f"Error retrieving stats: {e}"], status="error"))
        sys.exit(1)
        
    lines = [
        f"Total Files Indexed:  {stats['total_files']}",
        f"Total Vector Chunks:  {stats['total_chunks']}",
        f"Vector Database Size: {stats['db_size_mb']:.2f} MB",
        "",
        "Project Breakdown:"
    ]
    for proj, count in sorted(stats["projects"].items()):
        lines.append(f"  - {proj}: {count} files")
        
    print(TUIRenderer.render_panel("Memory Database Status", lines, status="stats"))

def format_init(project: str, variant: str = "wiki"):
    engine = MemoryEngine()
    try:
        res = engine.init_project(project, variant)
    except Exception as e:
        print(TUIRenderer.render_panel("Bootstrap Failure", [f"Error: {e}"], status="error"))
        sys.exit(1)
        
    lines = [
        res["message"],
        "",
        "Created Directories:"
    ]
    for d in res["created_directories"]:
        lines.append(f"  📁 {d}")
        
    lines.append("")
    lines.append("Created Baseline Documents:")
    for f in res["created_files"]:
        lines.append(f"  📄 {f}")
        
    print(TUIRenderer.render_panel("Harness Bootstrapping", lines, status="bootstrap"))

def format_consolidate(project: str):
    engine = MemoryEngine()
    try:
        res = engine.consolidate_wiki(project)
    except Exception as e:
        print(TUIRenderer.render_panel("Consolidation Failure", [f"Error: {e}"], status="error"))
        sys.exit(1)
        
    if res.get("status") == "error":
        print(TUIRenderer.render_panel("Consolidation Error", [res["message"]], status="error"))
        sys.exit(1)
        
    lines = [
        res["message"],
        "",
        "Consolidation Log:"
    ]
    if res.get("merged"):
        for m in res["merged"]:
            lines.append(f"  🧹 {m}")
    else:
        lines.append("  No duplicate files discovered.")
        
    print(TUIRenderer.render_panel("Corpus Consolidation", lines, status="organize"))

def format_session_start(project: str):
    engine = MemoryEngine()
    project_dir = mem.PROJECTS_DIR / project
    if not project_dir.exists():
        print(TUIRenderer.render_panel(
            f"Session Start: {project}",
            [f"Error: Project directory {project} does not exist."],
            status="error"
        ))
        sys.exit(1)
        
    directives = project_dir / "directives"
    progress = directives / "progress.md"
    handoff = directives / "session-handoff.md"
    
    content = ""
    read_sources = []
    if progress.exists():
        content += progress.read_text()
        read_sources.append("progress.md")
    if handoff.exists():
        content += "\n" + handoff.read_text()
        read_sources.append("session-handoff.md")
        
    if not content.strip():
        print(TUIRenderer.render_panel(
            f"Session Start: {project}",
            ["No recent progress or handoff files found.", "Skipping context pre-fetch."],
            status="info"
        ))
        return
        
    keywords = " ".join(re.findall(r"\w+", content.strip())[:15])
    
    try:
        results = engine.search(keywords, k=4, project=project)
    except Exception as e:
        results = []
        
    lines = [
        f"Read: {', '.join(read_sources)}",
        f"Query context: \"{keywords[:50]}...\"",
        "---",
        "Pre-fetched memory concepts loaded:"
    ]
    
    if results:
        for res in results:
            meta = res["metadata"]
            lines.append(f"- [{meta['rel_path']}] (Relevance: {res['score']:.2f})")
    else:
        lines.append("No highly relevant past concepts found.")
        
    print(TUIRenderer.render_panel(
        f"Session Init: {project}",
        lines,
        status="bootstrap"
    ))

def main():
    parser = argparse.ArgumentParser(description="Local Memory RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Search subparser
    search_parser = subparsers.add_parser("search", help="Semantic search in knowledge base")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--project", type=str, default=None, help="Filter results by project name")
    search_parser.add_argument("--k", type=int, default=3, help="Number of results to return")
    search_parser.add_argument("--dense-only", action="store_true", help="Disable sparse BM25 reranking")

    # Write subparser
    write_parser = subparsers.add_parser("write", help="Write new wiki entry to a project")
    write_parser.add_argument("project", type=str, help="Target project name")
    write_parser.add_argument("filename", type=str, help="Descriptive filename (e.g. buffer_api_quirks)")
    write_parser.add_argument("content", type=str, help="Markdown content of the entry")

    # Index subparser
    index_parser = subparsers.add_parser("index", help="Rebuild or update search index")
    index_parser.add_argument("--force", action="store_true", help="Force re-indexing of all documents")

    # Stats subparser
    subparsers.add_parser("stats", help="Show index and database statistics")

    # Init project subparser
    init_parser = subparsers.add_parser("init", help="Bootstrap a new Harness project directory")
    init_parser.add_argument("project", type=str, help="Project name to initialize")
    init_parser.add_argument("--variant", type=str, choices=["wiki", "design"], default="wiki", help="Naming variant (wiki or design)")

    # Consolidate subparser
    consolidate_parser = subparsers.add_parser("consolidate", help="Consolidate duplicate wiki markdown concepts")
    consolidate_parser.add_argument("project", type=str, help="Target project to clean up")

    # Session start subparser
    start_parser = subparsers.add_parser("session-start", help="Auto-retrieve memory based on session startup files")
    start_parser.add_argument("project", type=str, help="Project to inspect")

    args = parser.parse_args()

    if args.command == "search":
        format_search(args.query, project=args.project, k=args.k, hybrid=not args.dense_only)
    elif args.command == "write":
        format_write(args.project, args.filename, args.content)
    elif args.command == "index":
        format_index(force=args.force)
    elif args.command == "stats":
        format_stats()
    elif args.command == "init":
        format_init(args.project, variant=args.variant)
    elif args.command == "consolidate":
        format_consolidate(args.project)
    elif args.command == "session-start":
        format_session_start(args.project)

if __name__ == "__main__":
    main()
