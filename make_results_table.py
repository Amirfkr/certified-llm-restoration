"""
Generate the per-class results table (LaTeX booktabs) from a benchmark summary
CSV. Numbers come straight from results/bench/summary.csv -- never hand-typed.

  python3 make_results_table.py                 # -> stdout
  python3 make_results_table.py --out tab.tex
"""
import argparse, csv, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/bench/summary.csv")
ap.add_argument("--out", default=None)
a = ap.parse_args()

rows = list(csv.DictReader(open(a.csv)))
F = lambda k, r: float(r[k]); I = lambda k, r: int(float(r[k]))

def block(cr):
    n = len(cr)
    full = sum(1 for r in cr if F("restoration_ratio", r) >= 0.999)
    p1 = sum(1 for r in cr if r["feasible_throughout"] == "True")
    mr = 100 * st.mean(F("restoration_ratio", r) for r in cr)
    mc = st.mean(I("llm_calls", r) for r in cr)
    return n, full, p1, mr, mc

lines = [
    r"\begin{table}[t]", r"\centering",
    r"\caption{Certified restoration on IEEE~33-bus (20 locked scenarios, "
    r"\texttt{qwen3:4b}, thinking disabled, constrained JSON decoding, "
    r"counterexample-guided replanning). Feasibility holds throughout every "
    r"episode regardless of restoration success.}",
    r"\label{tab:ieee33_qwen4b}",
    r"\begin{tabular}{lccccc}", r"\hline",
    r"Scenario & \# & Full & Feas.\ & Mean restored & Mean LLM\\",
    r"class & scen. & restore & through. & load (\%) & calls\\", r"\hline",
]
for cls, name in [("single", "Single fault"),
                  ("sequential", "Sequential (2)"),
                  ("cascading", "Cascading")]:
    cr = [r for r in rows if r["class"] == cls]
    n, full, p1, mr, mc = block(cr)
    lines.append(f"{name} & {n} & {full}/{n} & {p1}/{n} & {mr:.0f} & {mc:.0f}\\\\")
lines.append(r"\hline")
n, full, p1, mr, mc = block(rows)
lines.append(f"\\textbf{{All}} & {n} & {full}/{n} & "
             f"\\textbf{{{p1}/{n}}} & {mr:.0f} & {mc:.0f}\\\\")
lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
out = "\n".join(lines)
if a.out:
    open(a.out, "w").write(out + "\n")
    print(f"wrote {a.out}")
else:
    print(out)
