"""Replace bundled Guava with verified artifacts; preserve application entries."""
import copy
import hashlib
import io
import json
import pathlib
import re
import sys
import urllib.request
import zipfile

ARTIFACTS = {
    "guava": ("33.7.2-jre", "b530942257fb935f8b2cfaa5f8eb5bd59c555fd8e8d01b8ce98912e077ea606c"),
    "failureaccess": ("1.0.3", "cbfc3906b19b8f55dd7cfd6dfe0aa4532e834250d7f080bd8d211a3e246b59cb"),
}
PREFIXES = ("com/google/common/", "com/google/thirdparty/", "META-INF/maven/com.google.guava/")


def owned(name):
    return re.sub(r"^META-INF/versions/\d+/", "", name).startswith(PREFIXES)


def signature(name):
    return bool(re.fullmatch(r"META-INF/[^/]+\.(SF|RSA|DSA|EC)", name, re.I))


def download(artifact):
    version, checksum = ARTIFACTS[artifact]
    url = f"https://repo.maven.apache.org/maven2/com/google/guava/{artifact}/{version}/{artifact}-{version}.jar"
    with urllib.request.urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise RuntimeError(f"Checksum mismatch for {artifact}")
    return data


def patch(path, jars):
    before = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(before)) as original:
        names = original.namelist()
        metadata = "META-INF/maven/com.google.guava/guava/pom.properties"
        if metadata not in names:
            raise RuntimeError(f"No reviewed Guava metadata in {path}")
        version = re.search(r"^version=(.*)$", original.read(metadata).decode(), re.M).group(1).strip()
        if version == "33.7.2-jre":
            return {"path": str(path), "already_patched": True}
        if version not in {"17.0", "32.1.1-jre", "33.5.0-jre"}:
            raise RuntimeError(f"Unreviewed Guava version {version} in {path}")
        replacement = {}
        for data in jars:
            with zipfile.ZipFile(io.BytesIO(data)) as dependency:
                for name in dependency.namelist():
                    if not name.endswith("/") and owned(name):
                        replacement[name] = dependency.read(name)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as result:
            for entry in original.infolist():
                if owned(entry.filename) or signature(entry.filename):
                    continue
                result.writestr(copy.copy(entry), original.read(entry.filename))
            for name, data in sorted(replacement.items()):
                result.writestr(zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)), data)
            for artifact, data in zip(ARTIFACTS, jars):
                with zipfile.ZipFile(io.BytesIO(data)) as dependency:
                    for name in dependency.namelist():
                        if name.startswith(("META-INF/LICENSE", "META-INF/NOTICE")):
                            result.writestr(f"META-INF/guava-security/{artifact}/{pathlib.PurePosixPath(name).name}", dependency.read(name))
        after = output.getvalue()
        with zipfile.ZipFile(io.BytesIO(after)) as result:
            assert result.testzip() is None
            assert len(result.namelist()) == len(set(result.namelist()))
            preserved = 0
            for name in names:
                if not owned(name) and not signature(name):
                    assert original.read(name) == result.read(name), name
                    preserved += 1
    path.write_bytes(after)
    return {"path": str(path), "old_version": version, "new_version": "33.7.2-jre", "preserved_entries": preserved,
            "before_sha256": hashlib.sha256(before).hexdigest(), "after_sha256": hashlib.sha256(after).hexdigest()}


def update_classpath(classpath, source, jars):
    """Use the canonical Guava jar and update sklearn2pmml's explicit classpath."""
    lines = classpath.read_text().splitlines()
    if lines.count(source.name) != 1:
        raise RuntimeError("Expected exactly one reviewed Guava classpath entry")
    with zipfile.ZipFile(source) as original:
        if any(n.endswith(".class") and not owned(n) and not n.endswith("module-info.class") for n in original.namelist()):
            raise RuntimeError("Refusing to replace application classes as a standalone dependency")
    report = patch(source, jars)
    target = source.with_name("guava-33.7.2-jre.jar")
    target.write_bytes(jars[0])
    support = source.with_name("failureaccess-1.0.3.jar")
    support.write_bytes(jars[1])
    lines = [target.name if n == source.name else support.name if n.startswith("failureaccess-") else n for n in lines]
    if not any(n.startswith("failureaccess-") for n in lines):
        lines.append(support.name)
    classpath.write_text("\n".join(lines) + "\n")
    if target != source:
        source.unlink()
    return report


if __name__ == "__main__":
    jars = [download(name) for name in ARTIFACTS]
    if sys.argv[1] == "--classpath":
        print(json.dumps(update_classpath(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), jars), indent=2))
    else:
        print(json.dumps([patch(pathlib.Path(name), jars) for name in sys.argv[1:]], indent=2))
