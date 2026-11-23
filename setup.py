"""Include the declared protocol configs and manifests in installed wheels."""
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        source = Path(__file__).resolve().parent
        destination = Path(self.build_lib) / "evomoskill" / "release"
        self.run_command("egg_info")
        manifest = self.get_finalized_command("egg_info").filelist
        for filename in manifest.files:
            path = Path(filename)
            if path.parts[0] in {"configs", "data"}:
                target = destination / path
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(source / path, target)


setup(cmdclass={"build_py": BuildPy})
