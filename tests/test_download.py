import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_code import extract_archive, inspect_archive


class DownloadArchiveChecks(unittest.TestCase):
    def test_valid_archive_extracts_and_summarizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.zip"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("COde/example.csv", "patient_id,image\n")
            summary = inspect_archive(source)
            self.assertEqual(summary["extensions"][".csv"], 1)
            extract_archive(source, root / "extracted")
            self.assertEqual((root / "extracted/COde/example.csv").read_text(), "patient_id,image\n")
            with self.assertRaises(FileExistsError):
                extract_archive(source, root / "extracted")

    def test_traversal_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.zip"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("safe/a.csv", "ok")
                archive.writestr("../escape.csv", "unsafe")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP entry"):
                extract_archive(source, root / "extracted")
            self.assertFalse((root / "extracted").exists())
            self.assertFalse((root / "escape.csv").exists())

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.zip"
            link = zipfile.ZipInfo("pointer")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr(link, "../outside")
            with self.assertRaisesRegex(ValueError, "Unsupported ZIP file type"):
                inspect_archive(source)


if __name__ == "__main__":
    unittest.main()
