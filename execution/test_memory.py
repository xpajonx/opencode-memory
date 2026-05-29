import unittest
import tempfile
import shutil
import os
import sys
from pathlib import Path

# Add execution directory to sys.path
sys.path.insert(0, str(Path(__file__).parent.absolute()))

# Intercept paths in memory_engine BEFORE importing MemoryEngine to isolate tests
import memory_engine

TEST_DIR = Path(tempfile.mkdtemp())
TEST_PROJECTS = TEST_DIR / "projects"
TEST_DB = TEST_DIR / "db"
TEST_REGISTRY = TEST_DIR / "registry.json"

# Override globals in the module
memory_engine.PROJECTS_DIR = TEST_PROJECTS
memory_engine.DB_DIR = TEST_DB
memory_engine.REGISTRY_FILE = TEST_REGISTRY

from memory_engine import MemoryEngine

class TestMemoryRAG(unittest.TestCase):
    def setUp(self):
        # Create temp project directories
        TEST_PROJECTS.mkdir(parents=True, exist_ok=True)
        TEST_DB.mkdir(parents=True, exist_ok=True)
        
        # Setup dummy projects
        self.p1 = TEST_PROJECTS / "youtube-shorts"
        self.p1_directives = self.p1 / "directives"
        self.p1_concepts = self.p1_directives / "wiki_concepts"
        self.p1_concepts.mkdir(parents=True, exist_ok=True)
        
        self.p2 = TEST_PROJECTS / "research-slide"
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
        # Clean up temp test files
        shutil.rmtree(TEST_DIR, ignore_errors=True)
        # Clear singleton caches
        self.engine._chroma_client = None
        self.engine._collection = None
        self.engine._model = None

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
        self.assertEqual(chunks[0]["title"], "Introduction")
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
        self.engine.index_all()
        
        # General search
        results = self.engine.search("Piper TTS")
        self.assertGreater(len(results), 0)
        self.assertIn("Piper TTS", results[0]["document"])
        
        # Filtered search
        res_youtube = self.engine.search("layout grids", project="youtube-shorts")
        # Should not find research-slide wiki content under youtube filter
        self.assertEqual(len(res_youtube), 0)

        res_slide = self.engine.search("layout grids", project="research-slide")
        self.assertGreater(len(res_slide), 0)
        self.assertIn("HSL harmonized grids", res_slide[0]["document"])

    def test_write_and_auto_link(self):
        self.engine.index_all()
        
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
