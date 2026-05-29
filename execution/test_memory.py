import unittest
import tempfile
import shutil
import os
import sys
from pathlib import Path

# Add execution directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.absolute()))

# Import memory_engine to allow path interception
import memory_engine
from memory_engine import MemoryEngine

class TestMemoryRAG(unittest.TestCase):
    def setUp(self):
        # Create a unique temp test directory for each test run to prevent SQLite lock collisions
        self.test_dir = Path(tempfile.mkdtemp())
        self.test_projects = self.test_dir / "projects"
        self.test_db = self.test_dir / "db"
        self.test_registry = self.test_dir / "registry.json"

        # Intercept paths in memory_engine
        memory_engine.PROJECTS_DIR = self.test_projects
        memory_engine.DB_DIR = self.test_db
        memory_engine.REGISTRY_FILE = self.test_registry

        self.test_projects.mkdir(parents=True, exist_ok=True)
        self.test_db.mkdir(parents=True, exist_ok=True)
        
        # Setup dummy projects
        self.p1 = self.test_projects / "youtube-shorts"
        self.p1_directives = self.p1 / "directives"
        self.p1_concepts = self.p1_directives / "wiki_concepts"
        self.p1_concepts.mkdir(parents=True, exist_ok=True)
        
        self.p2 = self.test_projects / "research-slide"
        self.p2_directives = self.p2 / "directives"
        self.p2_directives.mkdir(parents=True, exist_ok=True)

        # Write dummy wiki files
        self.f1 = self.p1_directives / "wiki_inbox.md"
        with open(self.f1, "w", encoding="utf-8") as f:
            f.write("# Youtube Hooks\n\nUse a visual pattern interrupt in the first 3 seconds.\n\n## Buffer API\n\nBuffer GraphQL API uses OIDC tokens.")

        self.f2 = self.p1_concepts / "voice_over.md"
        with open(self.f2, "w", encoding="utf-8") as f:
            f.write("# TTS Synthesizer\n\nPiper TTS works best at 22kHz sampling rate.")

        self.f3 = self.p2_directives / "design_wiki.md"
        with open(self.f3, "w", encoding="utf-8") as f:
            f.write("# Layout Rules\n\nUse HSL harmonized grids for premium look.\n\n## Typography\n\nInter or Roboto from Google Fonts.")

        self.engine = MemoryEngine()

    def tearDown(self):
        # 1. Reset singleton caches and close DB connections BEFORE deleting directory
        if self.engine._chroma_client:
            try:
                # Close SQLite connections if close method is available (ChromaDB 0.4+)
                self.engine._chroma_client.close()
            except Exception:
                pass
        self.engine._chroma_client = None
        self.engine._collection = None
        self.engine._model = None
        
        # 2. Delete the unique test directory safely
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_discovery(self):
        discovered = self.engine.discover_wikis()
        paths = [d["path"] for d in discovered]
        
        self.assertEqual(len(discovered), 3)
        self.assertIn(str(self.f1), paths)
        self.assertIn(str(self.f2), paths)
        self.assertIn(str(self.f3), paths)
        
        # Verify projects list mapping
        projects = [d["project"] for d in discovered]
        self.assertIn("youtube-shorts", projects)
        self.assertIn("research-slide", projects)

    def test_chunking(self):
        chunks = self.engine.chunk_markdown(self.f1, "youtube-shorts/directives/wiki_inbox.md")
        # Should have 2 chunks: Introduction/Youtube Hooks, and Section: Buffer API
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["title"], "Youtube Hooks")
        self.assertEqual(chunks[1]["title"], "Buffer API")
        self.assertIn("visual pattern interrupt", chunks[0]["text"])
        self.assertIn("OIDC tokens", chunks[1]["text"])

    def test_incremental_indexing(self):
        # First index
        stats1 = self.engine.index_all()
        self.assertEqual(stats1["new"], 3)
        self.assertEqual(stats1["updated"], 0)
        self.assertEqual(stats1["failed"], 0)

        # Run index again - should find no changes
        stats2 = self.engine.index_all()
        self.assertEqual(stats2["new"], 0)
        self.assertEqual(stats2["updated"], 0)
        self.assertEqual(stats2["unchanged"], 3)

        # Modify a file
        with open(self.f1, "a", encoding="utf-8") as f:
            f.write("\n## New Section\nSome fresh learning added.")

        # Re-index - should update modified file
        stats3 = self.engine.index_all()
        self.assertEqual(stats3["updated"], 1)
        self.assertEqual(stats3["unchanged"], 2)

    def test_search(self):
        stats = self.engine.index_all()
        self.assertEqual(stats["failed"], 0)
        
        # General search
        results = self.engine.search("Piper TTS")
        self.assertGreater(len(results), 0)
        self.assertIn("Piper TTS", results[0]["document"])
        
        res_youtube = self.engine.search("layout grids", project="youtube-shorts")
        # Should not find research-slide wiki content under youtube filter
        self.assertGreater(len(res_youtube), 0)
        for res in res_youtube:
            self.assertEqual(res["metadata"]["project"], "youtube-shorts")

        res_slide = self.engine.search("layout grids", project="research-slide")
        self.assertGreater(len(res_slide), 0)
        self.assertIn("HSL harmonized grids", res_slide[0]["document"])

    def test_write_and_auto_link(self):
        stats = self.engine.index_all()
        self.assertEqual(stats["failed"], 0)
        
        # Write new wiki entry that is semantically close to typography
        filepath, related = self.engine.write_wiki(
            project="youtube-shorts",
            filename="style_guides.md",
            content="# Style Guide\nWe use typography to match our layouts. Google Fonts like Roboto give a premium aesthetic."
        )
        
        # Should create the file
        self.assertTrue(Path(filepath).exists())
        
        # Should have found related link to research-slide layout design_wiki because of "Google Fonts like Roboto"
        self.assertGreater(len(related), 0)
        with open(filepath, "r", encoding="utf-8") as f:
            saved_content = f.read()
            self.assertIn("## Related Knowledge", saved_content)
            self.assertIn("design_wiki.md", saved_content)

if __name__ == "__main__":
    unittest.main()
