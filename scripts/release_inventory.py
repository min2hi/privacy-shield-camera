"""Write the onedir package file manifest and bundled Python component inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import distribution, packages_distributions
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader


def file_sha256(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundled_python_components(executable: Path):
    archive = CArchiveReader(str(executable))
    pyz_name = next(name for name in archive.toc if name.endswith(".pyz"))
    pyz = archive.open_embedded_archive(pyz_name)
    package_map = packages_distributions()
    roots = {entry.partition(".")[0] for entry in pyz.toc}
    roots.update(path.name.partition(".")[0] for path in (executable.parent / "_internal").glob("*.pyd"))
    names = {name for root in roots for name in package_map.get(root, ())}
    components = []
    for name in sorted(names, key=str.casefold):
        item = distribution(name)
        license_text = item.metadata.get("License")
        license_hint = item.metadata.get("License-Expression") or (
            license_text.strip() if license_text and len(license_text) < 180 else None
        )
        components.append({
            "name": item.metadata["Name"], "version": item.version,
            "license_from_package_metadata": license_hint,
            "license_files": item.metadata.get_all("License-File", []),
        })
    return components


def build_inventory(bundle: Path, version: str, installer: Path | None = None):
    executable = bundle / "PrivacyShieldCamera.exe"
    if not executable.is_file() or not (bundle / "_internal").is_dir():
        raise ValueError("Expected the complete PrivacyShieldCamera onedir output")
    entries = []
    for file in sorted(bundle.rglob("*")):
        if file.is_symlink():
            raise ValueError("Bundle contains a symbolic link")
        if file.is_file():
            entries.append({
                "path": file.relative_to(bundle).as_posix(),
                "sha256": file_sha256(file),
                "bytes": file.stat().st_size,
            })
    report = {
        "schema": 1,
        "product": "Privacy Shield Camera",
        "version": version,
        "python": platform.python_version(),
        "scope": "Package files and Python distributions matched from the module archive and top-level native extensions",
        "bundled_python_components": bundled_python_components(executable),
        "files": entries,
        "models": [entry for entry in entries if entry["path"].endswith(".onnx")],
    }
    if installer is not None:
        report["installer"] = {
            "file": installer.name, "sha256": file_sha256(installer), "bytes": installer.stat().st_size,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--installer", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    destination = args.output_dir.resolve()
    if destination.is_relative_to(bundle):
        parser.error("Write evidence beside the bundle, outside its checksum boundary")
    report = build_inventory(bundle, args.version, args.installer)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "inventory.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    with (destination / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for file in report["files"]:
            stream.write(f"{file['sha256']}  {bundle.name}/{file['path']}\n")
        if "installer" in report:
            stream.write(f"{report['installer']['sha256']}  {report['installer']['file']}\n")
    print(f"{len(report['files'])} files and {len(report['models'])} models inventoried")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
