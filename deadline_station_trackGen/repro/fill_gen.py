"""Replace every '% GEN:<name>' ... '% GEN:end' block of Report.tex with the generated LaTeX of the benchmark folder B."""
import os, re, sys
import os as _os
R = _os.environ.get("ELECT_RESULTS", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "results"))
B = os.environ.get("BENCH", R + "/bench4")
T = open(B + "_tables.tex").read(); X = open(B + "_extra.tex").read()
main = T.split("% ---- MAIN TABLE ----\n")[1].split("\n% ---- PER-METHOD TABLES ----")[0]
per = T.split("% ---- PER-METHOD TABLES ----\n")[1]
part = lambda s, k: s.split(f"% ---- {k} ROWS ----\n")[1].split("\n% ----")[0].strip()
G = {"main": main.strip(), "permethod": per.strip(), "shieldact": part(X, "SHIELD ACT"), "energyonoff": part(X, "ENERGY ON/OFF"), "weights": part(X, "WEIGHTS")}
p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "docs", "Report.tex"); s = open(p).read()
for k, v in G.items():
    pat = re.compile(r"(% GEN:" + k + r"\n).*?(% GEN:end)", re.S)
    assert len(pat.findall(s)) == 1, k
    s = pat.sub(lambda m: m.group(1) + v + "\n" + m.group(2), s)
open(p, "w").write(s); print("filled", list(G), "from", B)
