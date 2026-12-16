"""Write the per-task appendix table for the paper from the archived run.

    python paper/make_tables.py   # writes paper/appendix_table.tex
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "ollama-qwen2.5-coder-7b" / "results.jsonl"


def outcome(attempt: dict | None) -> str:
    if attempt is None:
        return "--"
    if attempt["pass"]:
        return "Pass"
    return "Runs, wrong" if attempt["ran"] else "Crash"


def tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("|", r"\textbar{}"), ("<", r"\textless{}"),
                 (">", r"\textgreater{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def main() -> None:
    rows = [json.loads(line) for line in RUN.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = []
    for r in sorted(rows, key=lambda r: r["task_id"]):
        att = r["attempts"]
        first, final = (att[0], att[-1]) if att else (None, None)
        stop = "said done" if r["status"] == "verified" else "round limit"
        detail = (r["final_detail"] or r.get("error") or "").splitlines()[0].split(";")[0].split(" (tol")[0][:48]
        lines.append(f"\\texttt{{{tex(r['task_id'])}}} & {outcome(first)} & {outcome(final)} & "
                     f"{r['n_attempts']} & {stop} & {tex(detail)} \\\\")
    head = ("\\begin{longtable}{lllrlp{5.2cm}}\n\\toprule\n"
            "Task & First & Final & Att. & Stopped & Final check \\\\\n\\midrule\n\\endhead\n"
            "\\bottomrule\n\\endlastfoot\n")
    body = head + "\n".join(lines) + "\n\\end{longtable}\n"
    (ROOT / "paper" / "appendix_table.tex").write_text(body, encoding="utf-8")
    print(f"{len(lines)} rows")


if __name__ == "__main__":
    main()
