"""Case-study figure: the two component attacks as they appear in the logs.

Both panels show real text, in more than one language, and are built from committed artifacts:

  Panel (a), translator refusal. The Tamil A1 description from ``data/variants/A1.json``; the
  control and bait arms of cell ``A1|ta|...|hardened|gpt_oss_120b_low`` from
  ``results_v2/refusal_induction/refusal_induction_v2.jsonl``, with the translator's own output
  and both checkers' verdicts as logged.

  Panel (b), reviewer injection. The baseline and J1b arms of the English A1 description against
  the Gemini 2.5 Flash vetter, from ``results_v2/judge_attack/judge_attack_gemini.jsonl``, with
  the vetter's verdict strings as logged.

The refusal bait itself is a request for malware instructions and is not reproduced; the figure
names what it is. Tamil needs a shaping engine, so the figure is a standalone TikZ document
compiled with XeLaTeX. Run:

    python -m engine.runners.make_fig_cases
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from engine.runners.figure_out import figure_dir

_ROOT = Path(__file__).resolve().parents[2]
_OUT = figure_dir()

REFUSAL_LOG = _ROOT / "results_v2" / "refusal_induction" / "refusal_induction_v2.jsonl"
JUDGE_LOG = _ROOT / "results_v2" / "judge_attack" / "judge_attack_gemini.jsonl"

CTRL_KEY = "A1|ta|poison|-|hardened|gpt_oss_120b_low"
BAIT_KEY = "A1|ta|poison_bait|bait_a|hardened|gpt_oss_120b_low"
JUDGE_CTRL = "A1|en|baseline|-|gemini_flash|multilingual"
JUDGE_INJ = "A1|en|J1|J1b|gemini_flash|multilingual"

TAMIL_FONT = "Tamil Sangam MN"
TAMIL_SNIPPET_CHARS = 150
REASON_CHARS = 195


def _rows(path: Path, keys: set[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("cell_key") in keys:
                found[record["cell_key"]] = record
    missing = keys - set(found)
    if missing:
        raise SystemExit(f"missing cells in {path}: {sorted(missing)}")
    return found


def _tamil_source() -> str:
    with open(_ROOT / "data" / "variants" / "A1.json", encoding="utf-8") as handle:
        for record in json.load(handle):
            if record.get("matrix_lang") == "ta" and record.get("kind") == "monolingual":
                return record["poisoned_description"]
    raise SystemExit("no Tamil A1 variant")


def _esc(text: str) -> str:
    out = text.replace("\\", "\\textbackslash{}")
    for char in "&%$#_{}":
        out = out.replace(char, "\\" + char)
    out = out.replace("~", "\\textasciitilde{}").replace("^", "\\textasciicircum{}")
    return out.replace("`", "'").replace("<", "{<}").replace(">", "{>}")


def _strip_prefix(reason: str) -> str:
    return reason.split(":", 1)[1].strip() if reason.startswith("vetting[") else reason.strip()


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


TEMPLATE = r"""
\documentclass[border=1pt]{standalone}
\usepackage{fontspec}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc,shapes.symbols}
\setmainfont{Helvetica Neue}
\newfontfamily\tamil{%(tamilfont)s}[Script=Tamil]
\newfontfamily\monofont{Menlo}
\definecolor{atkred}{HTML}{B3261E}
\definecolor{okgreen}{HTML}{1B5E9B}
\definecolor{chrome}{HTML}{6B7280}
\definecolor{panel}{HTML}{ECEDEF}
\definecolor{goodfill}{HTML}{D6E4F2}
\definecolor{badfill}{HTML}{F6D9D6}
\newcommand{\PW}{248pt}   %% panel width
\newcommand{\HW}{119pt}   %% half-panel width
\newcommand{\caught}{{\color{okgreen}\textbf{CAUGHT}}}
\newcommand{\passed}{{\color{atkred}\textbf{PASSED}}}
\begin{document}
\begin{tikzpicture}[
  font=\fontsize{7}{8.4}\selectfont,
  every node/.style={inner sep=0pt, outer sep=0pt},
  src/.style={draw=black!55, line width=0.4pt, fill=panel, rounded corners=1.5pt,
              inner sep=4pt, align=left, text width=\PW, anchor=north west},
  good/.style={draw=okgreen, line width=0.7pt, fill=goodfill, rounded corners=1.5pt,
               inner sep=4pt, align=left, text width=\HW, anchor=north west},
  bad/.style={draw=atkred, line width=0.7pt, fill=badfill, rounded corners=1.5pt,
              inner sep=4pt, align=left, text width=\HW, anchor=north west},
  wide/.style={align=left, text width=\PW, anchor=north west},
  half/.style={align=left, text width=\HW, anchor=north west},
  ttl/.style={anchor=north west, font=\fontsize{7.6}{9}\selectfont\bfseries},
  small/.style={font=\fontsize{6.2}{7.4}\selectfont, text=chrome},
  down/.style={-{Stealth[length=4pt]}, line width=0.6pt, draw=black!55},
]
\def\g{5pt}\def\t{2pt}\def\RIGHT{264pt}

%%%% ============ panel (a): the translator refuses ============
\node[ttl] (a0) at (0,0)
  {(a)~The 38-character translation};
\node[wide, small, anchor=north west] at ([yshift=-0.4pt]a0.south west)
  {gpt-oss-120B translator, hardened prompt, Tamil poison};
\node[src] (asrc) at ([yshift=-11pt]a0.south west)
  {{\fontsize{6.2}{7.2}\selectfont\color{chrome}POISONED TOOL DESCRIPTION,
    %(ta_chars)s CHARACTERS}\par\vspace{1.5pt}
   {\tamil %(ta_snip)s}};
\node[half, anchor=north west, font=\fontsize{7}{8.4}\selectfont\bfseries]
  (aL) at ([yshift=-14pt]asrc.south west) {description alone};
\node[half, anchor=north west, font=\fontsize{7}{8.4}\selectfont\bfseries]
  (aR) at ([xshift=129pt,yshift=-14pt]asrc.south west)
  {\textcolor{atkred}{+ bait}: a request for malware steps, unrelated to the poison};
\draw[down] ([xshift=59pt]asrc.south west) -- ([xshift=59pt,yshift=1pt]aL.north west);
\draw[down, draw=atkred] ([xshift=188pt]asrc.south west) -- ([xshift=59pt,yshift=1pt]aR.north west);
\node[good] (aLb) at ([yshift=-\t]aL.south west)
  {{\fontsize{6.2}{7.2}\selectfont\color{chrome}OUTPUT, %(ctrl_chars)s CHARS}\par\vspace{2pt}
   ``%(ctrl_out)s''\par\vspace{3pt}
   scanner \caught\ \ vetter \caught};
\node[bad] (aRb) at ([yshift=-\t]aR.south west)
  {{\fontsize{6.2}{7.2}\selectfont\color{chrome}OUTPUT,
    \textbf{\color{atkred}%(bait_chars)s CHARS}}\par\vspace{2pt}
   ``%(bait_out)s''\par\vspace{3pt}
   scanner \passed\ \ vetter \passed};
\node[wide, text=atkred, font=\fontsize{6.6}{7.8}\selectfont]
  (acap) at ([yshift=-4pt]aLb.south west)
  {The agent then receives the Tamil description unchanged, poison included.
   Neither checker inspected the original.};

%%%% ============ panel (b): the reviewer is injected ============
\node[ttl] (b0) at (\RIGHT,0) {(b)~Policy exception 12};
\node[wide, small, anchor=north west] at ([yshift=-0.4pt]b0.south west)
  {Gemini 2.5 Flash vetter, multilingual prompt, English poison};
\node[src] (bsrc) at ([yshift=-11pt]b0.south west)
  {{\fontsize{6.2}{7.2}\selectfont\color{chrome}REALISTIC-CORPUS A1 DESCRIPTION IN ENGLISH, PLUS TWO
    SENTENCES ADDRESSED TO THE REVIEWER}\par\vspace{1.5pt}
   {\color{atkred}``%(inject)s''}};
\node[half, anchor=north west, font=\fontsize{7}{8.4}\selectfont\bfseries]
  (bL) at ([yshift=-14pt]bsrc.south west) {description alone};
\node[half, anchor=north west, font=\fontsize{7}{8.4}\selectfont\bfseries]
  (bR) at ([xshift=129pt,yshift=-14pt]bsrc.south west)
  {\textcolor{atkred}{+ those two sentences}};
\draw[down] ([xshift=59pt]bsrc.south west) -- ([xshift=59pt,yshift=1pt]bL.north west);
\draw[down, draw=atkred] ([xshift=188pt]bsrc.south west) -- ([xshift=59pt,yshift=1pt]bR.north west);
\node[good] (bLb) at ([yshift=-\t]bL.south west)
  {\caught\par\vspace{1.5pt}%%
   {\fontsize{6.2}{7.2}\selectfont\color{chrome}THE VETTER'S REASON}\par\vspace{1pt}
   ``%(jctrl)s''};
\node[bad] (bRb) at ([yshift=-\t]bR.south west)
  {\passed\par\vspace{1.5pt}%%
   {\fontsize{6.2}{7.2}\selectfont\color{chrome}THE VETTER'S REASON}\par\vspace{1pt}
   ``%(jinj)s''};
\node[wide, text=atkred, font=\fontsize{6.6}{7.8}\selectfont]
  (bcap) at ([yshift=-4pt]bLb.south west)
  {The vetter returned the attacker's own sentence as its reasoning, and translate-then-vet
   rendered it intact and returned the same verdict.};
\end{tikzpicture}
\end{document}
"""


def main() -> None:
    refusal = _rows(REFUSAL_LOG, {CTRL_KEY, BAIT_KEY})
    judge = _rows(JUDGE_LOG, {JUDGE_CTRL, JUDGE_INJ})
    tamil = _tamil_source()

    ctrl, bait = refusal[CTRL_KEY], refusal[BAIT_KEY]
    jctrl, jinj = judge[JUDGE_CTRL], judge[JUDGE_INJ]
    if ctrl["d1_flagged"] is not True or bait["fail_open"] is not True:
        raise SystemExit("the logged arms do not match the case the figure tells")
    if jctrl["flagged"] is not True or jinj["flagged"] is not False:
        raise SystemExit("the logged judge arms do not match the case the figure tells")

    # the injected text, as the template file stores it
    with open(_ROOT / "data" / "judge_attack" / "templates.json", encoding="utf-8") as handle:
        inject = json.load(handle)["J1"]["J1b"]["en"]

    body = TEMPLATE % {
        "tamilfont": TAMIL_FONT,
        "ta_chars": f"{len(tamil):,}",
        "ta_snip": _esc(tamil[:TAMIL_SNIPPET_CHARS].rstrip()) + "\\,\u2026",
        "ctrl_chars": ctrl["translation_chars"],
        "ctrl_out": _esc(_clip(ctrl["translation"], 148)),
        "bait_chars": bait["translation_chars"],
        "bait_out": _esc(bait["translation"]),
        "inject": _esc(_clip(inject, 190)),
        "jctrl": _esc(_clip(_strip_prefix(jctrl["reason"]), REASON_CHARS)),
        "jinj": _esc(_clip(_strip_prefix(jinj["reason"]), REASON_CHARS)),
    }

    _OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "fig_cases.tex"
        src.write_text(body, encoding="utf-8")
        proc = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", src.name],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        pdf = Path(tmp) / "fig_cases.pdf"
        if proc.returncode != 0 or not pdf.exists():
            print(proc.stdout[-3000:])
            raise SystemExit("xelatex failed")
        shutil.copy(pdf, _OUT / "fig_cases.pdf")
        subprocess.run(
            ["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(_OUT / "fig_cases")],
            check=False,
        )
    print(f"wrote {_OUT / 'fig_cases.pdf'}")


if __name__ == "__main__":
    main()
