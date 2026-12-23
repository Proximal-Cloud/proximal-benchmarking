"""Check links, figures and section anchors in the documentation and package guide."""
import re
import unittest
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


@lru_cache
def anchors(page):
    body = page.read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', body))
    if page.suffix == ".md":
        for title in re.findall(r"^#+ (.+)$", body, re.MULTILINE):
            ids.add(re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-"))
    return ids


def local_links(page):
    body = page.read_text(encoding="utf-8")
    for url in re.findall(r'(?:\]\(|(?:href|src)=")([^"\s)]+)', body):
        link = urlsplit(url)
        if not link.scheme and not link.netloc:
            yield url, unquote(link.path), unquote(link.fragment)


class DocumentationTests(unittest.TestCase):
    def test_navigation(self):
        pages = [DOCS / "README.md", ROOT / "bench/README.md"]
        seen = set()
        while pages:
            page = pages.pop()
            if page in seen:
                continue
            seen.add(page)
            for url, location, anchor in local_links(page):
                target = (page.parent / location).resolve() if location else page
                with self.subTest(page=str(page.relative_to(ROOT)), link=url):
                    self.assertTrue(target.is_relative_to(ROOT))
                    if location.endswith("/"):
                        self.assertTrue(target.is_dir())
                        continue
                    self.assertTrue(target.is_file())
                    if target.suffix in (".md", ".html"):
                        if anchor:
                            self.assertIn(anchor, anchors(target))
                        if target.is_relative_to(DOCS):
                            pages.append(target)
                    elif anchor and target.suffix == ".pdf":
                        self.assertRegex(anchor, r"^page=[1-9]\d*$")

        for suffix in ("*.md", "*.html"):
            for page in DOCS.rglob(suffix):
                if not page.is_relative_to(DOCS / "notes"):
                    self.assertIn(page, seen, f"No link to {page.relative_to(ROOT)}")
