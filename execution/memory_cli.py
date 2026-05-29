import sys
import argparse
import time
from pathlib import Path

# Add execution directory to sys.path to load memory_engine correctly
sys.path.insert(0, str(Path(__file__).parent.absolute()))

from memory_engine import MemoryEngine

def format_search(query: str, project: str = None, k: int = 3):
    engine = MemoryEngine()
    try:
        results = engine.search(query, k=k, project=project)
    except Exception as e:
        print(f"Error during search: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[MEMORY SEARCH: {len(results)} results for \"{query}\"]")
    for res in results:
        meta = res["metadata"]
        score = res["score"]
        doc = res["document"]
        print("---")
        print(f"[Source: {meta['rel_path']} | Project: {meta['project']} | Score: {score:.4f}]")
        print(doc)
    print("---")
    print("[NO MORE RESULTS]")

def format_write(project: str, filename: str, content: str):
    engine = MemoryEngine()
    try:
        filepath, related = engine.write_wiki(project, filename, content)
    except Exception as e:
        print(f"Error writing wiki entry: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[MEMORY WRITE: ✅ Saved to {filepath}]")
    if related:
        print(f"[AUTO-LINKED: {len(related)} related docs found]")
        for link in related:
            print(f"  {link}")
    else:
        print("[AUTO-LINKED: 0 related docs found]")

def format_index(force: bool = False):
    print("[MEMORY INDEX: Scanning ~/projects/...]")
    start_time = time.time()
    
    engine = MemoryEngine()
    try:
        stats = engine.index_all(force=force)
    except Exception as e:
        print(f"Error during indexing: {e}", file=sys.stderr)
        sys.exit(1)
        
    duration = time.time() - start_time
    
    print(f"[Found: {stats['scanned']} .md files across {len(stats.get('projects', {})) or len(engine.discover_wikis())} projects]")
    print(f"[New: {stats['new']} | Updated: {stats['updated']} | Unchanged: {stats['unchanged']} | Failed: {stats['failed']}]")
    print(f"[Done in {duration:.2f}s]")

def format_stats():
    engine = MemoryEngine()
    try:
        stats = engine.stats()
    except Exception as e:
        print(f"Error retrieving stats: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("[MEMORY STATS]")
    print(f"Total docs: {stats['total_files']}")
    print(f"Total chunks: {stats['total_chunks']}")
    print("Projects:")
    for proj, count in stats["projects"].items():
        print(f"  - {proj}: {count}")
    print(f"DB size: {stats['db_size_mb']:.2f} MB")

def main():
    parser = argparse.ArgumentParser(description="Local Memory RAG CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Search subparser
    search_parser = subparsers.add_parser("search", help="Semantic search in knowledge base")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--project", type=str, default=None, help="Filter results by project name")
    search_parser.add_argument("--k", type=int, default=3, help="Number of results to return")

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

    args = parser.parse_args()

    if args.command == "search":
        format_search(args.query, project=args.project, k=args.k)
    elif args.command == "write":
        format_write(args.project, args.filename, args.content)
    elif args.command == "index":
        format_index(force=args.force)
    elif args.command == "stats":
        format_stats()

if __name__ == "__main__":
    main()
