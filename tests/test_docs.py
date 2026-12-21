"""Keep the documentation entry points and their local targets usable."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_navigation(self):
        for name in ("README.md", "bench/README.md", "DATASETS-AND-MODELS.md",
                     "docs/README.md", "docs/methods.md",
                     "docs/guides/report.md", "docs/guides/web.md", "docs/guides/comparisons.md"):
            page = ROOT / name
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text()):
                if "://" in link:
                    continue
                location, _, anchor = link.partition("#")
                target = page.parent / location if location else page
                with self.subTest(page=name, link=link):
                    if location.endswith("/") and not anchor:
                        self.assertTrue(target.is_dir())
                        continue
                    self.assertTrue(target.is_file())
                    if anchor:
                        body = target.read_text()
                        headings = re.findall(r"^#+ (.+)$", body, re.MULTILINE)
                        ids = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}
                        self.assertTrue(anchor in ids or f'id="{anchor}"' in body)
