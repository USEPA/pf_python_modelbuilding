import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location("patch_guava", Path(__file__).resolve().parents[1] / "scripts" / "patch_guava.py")
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)


def jar(entries):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    return data.getvalue()


class GuavaPatchTests(unittest.TestCase):
    def test_preserves_application_bytes_and_replaces_dependency(self):
        metadata = "META-INF/maven/com.google.guava/guava/pom.properties"
        original = {metadata: b"version=17.0\n", "com/google/common/Old.class": b"old", "vendor/App.class": b"unchanged", "META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\n", "META-INF/VENDOR.SF": b"old signature"}
        replacements = [jar({metadata: b"version=33.7.2-jre\n", "com/google/common/New.class": b"new"}), jar({"com/google/common/util/concurrent/internal/Failure.class": b"support"})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vendor.jar"
            path.write_bytes(jar(original))
            result = patcher.patch(path, replacements)
            self.assertEqual(result["preserved_entries"], 2)
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(archive.read("vendor/App.class"), b"unchanged")
                self.assertEqual(archive.read("META-INF/MANIFEST.MF"), original["META-INF/MANIFEST.MF"])
                self.assertNotIn("com/google/common/Old.class", archive.namelist())
                self.assertNotIn("META-INF/VENDOR.SF", archive.namelist())
                self.assertEqual(archive.read(metadata), b"version=33.7.2-jre\n")
            before = path.read_bytes()
            self.assertTrue(patcher.patch(path, replacements)["already_patched"])
            self.assertEqual(before, path.read_bytes())

    def test_unknown_version_fails_without_modifying_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unknown.jar"
            before = jar({"META-INF/maven/com.google.guava/guava/pom.properties": b"version=0.0\n"})
            path.write_bytes(before)
            with self.assertRaisesRegex(RuntimeError, "Unreviewed Guava"):
                patcher.patch(path, [])
            self.assertEqual(before, path.read_bytes())

    def test_standalone_jar_and_classpath_use_canonical_artifact(self):
        metadata = "META-INF/maven/com.google.guava/guava/pom.properties"
        replacement = jar({metadata: b"version=33.7.2-jre\n", "com/google/common/New.class": b"new"})
        support = jar({"com/google/common/util/concurrent/internal/Failure.class": b"support"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "guava-33.5.0-jre.jar"
            source.write_bytes(jar({metadata: b"version=33.5.0-jre\n"}))
            classpath = root / "classpath.txt"
            classpath.write_text(source.name + "\nother.jar\nfailureaccess-1.0.2.jar\n")
            patcher.update_classpath(classpath, source, [replacement, support])
            self.assertFalse(source.exists())
            self.assertEqual((root / "guava-33.7.2-jre.jar").read_bytes(), replacement)
            self.assertEqual(classpath.read_text().splitlines(), ["guava-33.7.2-jre.jar", "other.jar", "failureaccess-1.0.3.jar"])


if __name__ == "__main__":
    unittest.main()
