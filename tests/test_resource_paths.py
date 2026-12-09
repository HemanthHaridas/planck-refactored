"""Exercise build/install/relocation paths without needing a private license."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("executable", "build-dir", "runtime-dir", "source-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    env = dict(os.environ)
    env.pop("BASIS_PATH", None)

    def run(executable, *arguments, **kwargs):
        return subprocess.run([str(executable), *arguments], env=env, text=True,
                              capture_output=True, **kwargs)

    def paths(executable):
        result = run(executable, check=True)
        return [Path(line) for line in result.stdout.splitlines()]

    assert paths(args.executable) == [args.source_dir / "basis-sets",
                                    args.runtime_dir / "license.json",
                                    args.runtime_dir / "boys_cache"]
    with tempfile.TemporaryDirectory(prefix="planck-resources-") as directory:
        root = Path(directory).resolve()
        prefix = root / "installation with spaces"
        for component in ("RuntimeData", "BuildIsolationTests"):
            subprocess.run(["cmake", "--install", str(args.build_dir), "--prefix", str(prefix),
                            "--component", component, "--config", "Release"],
                           check=True, stdout=subprocess.DEVNULL)
        assert (prefix / "share/doc/planck/libecpint-LICENSE").is_file()
        assert (prefix / "share/basis-sets/sto-3g").is_file()
        assert not (prefix / "license.json").exists(), "licenses must never be installed"
        moved = root / "relocated"
        prefix.rename(moved)
        executable = moved / "bin" / args.executable.name
        assert paths(executable) == [moved / "share/basis-sets", moved / "license.json", moved / "boys_cache"]
        missing = run(executable, "--verify-license")
        assert missing.returncode != 0 and str(moved / "license.json") in missing.stderr, missing.stderr
        # No environment variable may redirect the license or encrypted cache.
        env["PLANCK_LICENSE_PATH"] = str(root / "elsewhere.json")
        env["PLANCK_BOYS_CACHE"] = str(root / "elsewhere-cache")
        env["BASIS_PATH"] = str(root / "custom-basis")
        assert paths(executable) == [root / "custom-basis", moved / "license.json", moved / "boys_cache"]
        # A syntactically valid but unsigned file must still fail production verification.
        (moved / "license.json").write_text(
            '{"version":1,"library_version":"1.2.1","issued_to":"test",'
            '"issued_at":0,"expires_at":0,"decryption_key":"' + 'A' * 43 + '=",'
            '"signature":"' + 'A' * 86 + '=="}')
        invalid = run(executable, "--verify-license")
        assert invalid.returncode != 0 and "signature" in invalid.stderr.lower(), invalid.stderr
        # Resolve the real executable, not the symlink's location or working directory.
        if os.name != "nt":
            link = root / "alias"
            link.symlink_to(executable)
            assert paths(link) == paths(executable)
        env.pop("BASIS_PATH")
        outside = root / args.executable.name
        shutil.copy2(executable, outside)
        unavailable = run(outside)
        assert unavailable.returncode != 0 and "bin directory" in unavailable.stderr
    print("Build resources, relocated installation, missing/invalid license, and overrides passed")


if __name__ == "__main__":
    main()
