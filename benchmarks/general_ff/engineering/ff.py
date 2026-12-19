"""Directory entry point. Run python -IB ff.py --help from a copied release."""

from __future__ import annotations

import sys
from importlib.machinery import PathFinder
from pathlib import Path


class PackageRoots:
    """Resolve only these two packages here, even under an editable installation."""

    def __init__(self, src, runtime):
        self.roots = {"molzoo": src, "molpy": runtime}
        for name in self.roots:
            if name in sys.modules:
                raise RuntimeError(f"{name} already imported. Start a fresh Python process")

    def find_spec(self, fullname, path=None, target=None):
        parts = fullname.split(".")
        root = self.roots.get(parts[0])
        if root is None:
            return None
        spec = PathFinder.find_spec(fullname, [str(root.joinpath(*parts[:-1]))])
        if spec is None:
            raise ModuleNotFoundError(f"Missing {fullname} in {root}", name=fullname)
        return spec


def activate():
    """Use the directory distribution in this interpreter before importing its modules."""
    root = Path(__file__).resolve().parent
    if not (root / "src/molzoo/general_ff/cli.py").is_file():
        raise RuntimeError("Use ff.py from the standalone deployment directory")
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, PackageRoots(root / "src", root / "molpy-runtime"))
    return root


def main():
    root = activate()
    from molzoo.general_ff import cli

    if not Path(cli.__file__).resolve().is_relative_to(root / "src"):
        raise SystemExit("A different MolNex package was already loaded")
    cli.main(["--kit", str(root), *sys.argv[1:]])


if __name__ == "__main__":
    main()
