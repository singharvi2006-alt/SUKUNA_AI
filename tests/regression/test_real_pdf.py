import unittest
import os
from src.pdf_processor import process_uploaded_pdf, PaperMetadata

class TestRealPDFMetadataExtraction(unittest.TestCase):
    def test_attention_is_all_you_need(self):
        pdf_path = "/Users/aryansingh/Downloads/1706.03762v7.pdf"
        if not os.path.exists(pdf_path):
            print(f"PDF not found at {pdf_path} — skipping regression test")
            return

        with open(pdf_path, "rb") as f:
            result = process_uploaded_pdf(f, "1706.03762v7.pdf")

        metadata = result.metadata
        self.assertEqual(metadata.title, "Attention Is All You Need")
        self.assertEqual(len(metadata.authors), 8)
        self.assertIn("Łukasz Kaiser", metadata.authors)
        self.assertGreater(len(metadata.abstract), 100)
        self.assertEqual(metadata.publication_year, "2017")
        self.assertIsNone(metadata.doi)
        self.assertEqual(metadata.issns, [])
        self.assertEqual(metadata.keywords, [])

if __name__ == "__main__":
    unittest.main()
