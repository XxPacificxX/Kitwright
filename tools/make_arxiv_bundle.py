"""Package a LaTeX paper as an arXiv-ready tarball.

    python tools/make_arxiv_bundle.py paper/latex/main.tex dist/arxiv.tar.gz

Copies main.tex (with \\input files inlined) and every figure it includes into a flat bundle, points
\\graphicspath at the bundle's figures/ folder, compiles it twice with pdflatex
to check that it builds on its own, and writes the tarball. arXiv compiles the
source itself, so the PDF is not included.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def main(tex_path: str, out_path: str) -> None:
    tex = Path(tex_path).resolve()
    src = tex.read_text(encoding="utf-8")
    # inline \input{...} files so the bundle is a single main.tex
    def inline(match: re.Match) -> str:
        name = match.group(1) if match.group(1).endswith(".tex") else match.group(1) + ".tex"
        return (tex.parent / name).read_text(encoding="utf-8")

    src = re.sub(r"\\input\{([^}]+)\}", inline, src)
    m = re.search(r"\\graphicspath\{((?:\{[^}]*\})+)\}", src)
    search = [tex.parent / d for d in re.findall(r"\{([^}]*)\}", m.group(1))] if m else [tex.parent]
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "figures").mkdir()
        for name in names:
            hit = next((d / name for d in search if (d / name).is_file()), None)
            if hit is None:
                sys.exit(f"figure not found: {name}")
            shutil.copy2(hit, work / "figures" / Path(name).name)
        if m:
            src = src.replace(m.group(0), r"\graphicspath{{figures/}}")
        elif names:
            path_cmd = "\\graphicspath{{figures/}}\n"
            src = src.replace(r"\begin{document}", path_cmd + r"\begin{document}", 1)
        (work / "main.tex").write_text(src, encoding="utf-8")
        for _ in range(2):
            cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
            r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=False)
            if r.returncode:
                sys.exit("pdflatex failed:\n" + r.stdout[-3000:])
        out = Path(out_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as tar:
            tar.add(work / "main.tex", arcname="main.tex")
            for f in sorted((work / "figures").iterdir()):
                tar.add(f, arcname=f"figures/{f.name}")
        print(f"wrote {out} ({len(names)} figures); test build OK")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
