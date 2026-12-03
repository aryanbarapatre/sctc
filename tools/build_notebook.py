"""Build and execute notebooks/SCTC_analysis.ipynb from the hash-verified result bundles.

The notebook transcribes no number by hand: every table and figure is computed from results/evaluation/*.json
(verified against results/evaluation/MANIFEST.json) and results/design/*.json (verified against
results/design/MANIFEST.json, written by this tool when absent).  Figures are also saved to paper/figures/.

Usage: python tools/build_notebook.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "SCTC_analysis.ipynb"


def design_manifest() -> None:
    folder = ROOT / "results" / "design"
    path = folder / "MANIFEST.json"
    if path.exists():
        return
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.json"))
                if p.name != "MANIFEST.json"}
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True))


CELLS = []


def md(text):
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md("""
# SCTC — reproducible analysis

Repeatable key release from three enrollment impressions. Every number below is computed from hash-verified result
bundles produced by `experiments/fvc_evaluation.py` (evaluation) and `experiments/design_diagnostics.py`
(design study); nothing is transcribed by hand. Figures are written to `paper/figures/`.

**Data.** FVC2000, FVC2002 and FVC2004 Set B (12 databases, 10 fingers × 8 impressions each). These are
FVC-aligned proxy evaluations, not official FVC-onGoing results. The hypotheses are evaluated on FVC2004; all twelve
databases are reported. See `PREREGISTRATION.md` for the protocol and the data-use statement.
""")

code("""
import hashlib, json, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
EVAL, DESIGN, FIGURES = ROOT / "results" / "evaluation", ROOT / "results" / "design", ROOT / "paper" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

def verified(folder):
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    for name, digest in manifest.items():
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        assert actual == digest, f"{folder.name}/{name} does not match its manifest digest"
    return {name: json.loads((folder / name).read_text()) for name in manifest}

E, D = verified(EVAL), verified(DESIGN)
prereg = hashlib.sha256((ROOT / "PREREGISTRATION.md").read_bytes()).hexdigest()
assert prereg == (ROOT / "PREREGISTRATION.sha256").read_text().strip(), "preregistration differs from its frozen digest"
S = E["summary.json"]
print("bundles verified:", len(E), "evaluation,", len(D), "design; preregistration", prereg[:16])
print("package source digest", S["identity"]["source_manifest_digest"][:16], "| MINDTCT", S["identity"]["mindtct_sha256"][:16],
      "| BOZORTH3", S["bozorth3_sha256"][:16])

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLOR = {"SCTC": "#2a78d6", "B0": "#eb6834", "B2": "#1baf7a", "B1": "#eda100", "genuine": "#2a78d6",
         "impostor": "#eb6834", "BOZORTH3": "#eb6834"}
LABEL = {"SCTC": "SCTC", "B0": "B0 matcher only", "B2": "B2 reliable bits, RS(48,16)", "B1": "B1 fuzzy commitment"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
                     "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})
DBS = list(S["per_database"])
def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png"); fig.savefig(FIGURES / f"{name}.pdf"); plt.show()
""")

md("## 1. Architecture")
code("""
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
def box(x, y, w, text, tone):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08", fc=tone, ec=INK2, lw=0.8))
    ax.text(x + w / 2, y + 0.31, text, ha="center", va="center", fontsize=7.6, color=INK)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
E1, R1 = "#e6effb", "#fde9e0"
ax.text(0.05, 4.35, "Enrollment (three impressions)", fontsize=9.5, weight="bold")
steps = ["MINDTCT\\nminutiae", "48-D RCH\\ndescriptor", "17-view\\nenvelope", "pairwise match\\n+ alignment",
         "union\\nreference", "keyed bits\\n+ survival", "RS(n,16)\\ncode offset", "sealed record\\nAES-256-GCM"]
for i, s in enumerate(steps):
    box(0.05 + i * 1.24, 3.45, 1.12, s, E1)
    if i: arrow(0.05 + i * 1.24 - 0.12, 3.76, 0.05 + i * 1.24, 3.76)
ax.text(0.05, 2.55, "Recovery (one probe)", fontsize=9.5, weight="bold")
steps = ["MINDTCT\\nminutiae", "48-D RCH\\n+ envelope", "open record", "match +\\ngate (0.47)", "read symbols\\nat pairs",
         "byte-error\\nretention", "GMD + keyed\\nverifier", "HKDF\\nreleased key"]
for i, s in enumerate(steps):
    box(0.05 + i * 1.24, 1.65, 1.12, s, R1)
    if i: arrow(0.05 + i * 1.24 - 0.12, 1.96, 0.05 + i * 1.24, 1.96)
arrow(9.35, 3.45, 2.95, 2.27)
ax.text(6.15, 2.93, "stored record", fontsize=8, color=INK2, ha="center", va="bottom", rotation=10.4,
        rotation_mode="anchor")
ax.text(0.05, 0.75, "Release iff the gate passes and S = (#correct − #wrong retained symbols) reaches k = 16 in some GMD attempt;\\n"
        "the code length n (48–255) follows the reference, so every reproducible entry adds evidence.", fontsize=8, color=INK2)
save(fig, "architecture")
""")

md("## 2. Preregistered hypotheses (FVC2004) and safety gates")
code("""
P, A = S["primary_FVC2004"], S["all_databases"]
def hyp_rows(block):
    h = block
    return [("H1  SCTC − B2 ≥ +10 pp, lower > 0", f"{100*h['H1']['difference']:+.2f} pp", f"[{100*h['H1']['low']:+.2f}, {100*h['H1']['high']:+.2f}]", h["H1"]["pass"]),
            ("H2  SCTC − B0 lower > −10 pp", f"{100*h['H2']['difference']:+.2f} pp", f"[{100*h['H2']['low']:+.2f}, {100*h['H2']['high']:+.2f}]", h["H2"]["pass"]),
            ("H3  gate-on impostor upper ≤ 0.1%", f"{h['H3']['impostor_releases']}/{h['H3']['attempts']}", f"upper {100*h['H3']['upper_one_sided_95']:.3f}%", h["H3"]["pass"]),
            ("H4  EER(SCTC) − EER(BOZORTH3) upper ≤ +1 pp", f"{100*h['H4']['difference']:+.2f} pp", f"[{100*h['H4']['low']:+.2f}, {100*h['H4']['high']:+.2f}]", h["H4"]["pass"])]
for name, block in (("FVC2004 (hypotheses)", P), ("All twelve databases (secondary)", A)):
    print(name)
    for row in hyp_rows(block):
        print(f"  {row[0]:<46} {row[1]:>14}  {row[2]:<26} {'supported' if row[3] else 'not supported'}")
print("\\nSafety gates:", {k: v["pass"] for k, v in S["safety"].items()}, "| record lengths", S["safety"]["S2"]["record_lengths"])
""")

md("## 3. Repeatability: genuine key release by configuration")
code("""
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
for ax, (title, block) in zip(axes, (("FVC2004", P), ("All twelve databases", A))):
    names = ["SCTC", "B0", "B2", "B1"]
    rate = [block["release"][n][0] / block["release"][n][1] for n in names]
    ci = [block["release_interval"][n] for n in names]
    x = np.arange(len(names))
    ax.bar(x, rate, width=0.62, color=[COLOR[n] for n in names], edgecolor=SURFACE, linewidth=2)
    ax.errorbar(x, rate, yerr=[[r - c[0] for r, c in zip(rate, ci)], [c[1] - r for r, c in zip(rate, ci)]],
                fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for xi, r, n in zip(x, rate, names):
        ax.text(xi, r + 0.04, f"{100*r:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x, ["SCTC", "B0\\nmatcher only", "B2\\nreliable bits", "B1\\nfuzzy commitment"], fontsize=7.5)
    ax.set_title(title)
    ax.set_ylim(0, 1.08); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("genuine attempts releasing the key")
fig.suptitle("Genuine release with 95% exact intervals (enrollment failures count as non-release)", fontsize=10, y=1.02)
save(fig, "release_by_configuration")
""")

md("## 4. Database-level repeatability, accuracy, error and confidence bounds")
code("""
from scipy.stats import beta as beta_dist
rows = E["protected_primary.json"]["rows"]
fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True)
x = np.arange(len(DBS)); w = 0.2
for k, n in enumerate(["SCTC", "B0", "B2", "B1"]):
    r = [S["per_database"][d]["release"][n] for d in DBS]
    rate = np.array([a / b for a, b in r])
    lo = np.array([beta_dist.ppf(0.025, a, b - a + 1) if a else 0 for a, b in r])
    hi = np.array([beta_dist.ppf(0.975, a + 1, b - a) if a < b else 1 for a, b in r])
    axes[0].bar(x + (k - 1.5) * w, rate, w, color=COLOR[n], edgecolor=SURFACE, linewidth=1, label=LABEL[n])
    axes[0].errorbar(x + (k - 1.5) * w, rate, yerr=[rate - lo, hi - rate], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.5)
axes[0].set_ylabel("genuine release"); axes[0].set_ylim(0, 1.05)
axes[0].legend(ncol=4, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.02))
axes[1].plot(x, [100 * S["per_database"][d]["sctc_eer"] for d in DBS], "o-", color=COLOR["SCTC"], lw=2, ms=6, label="SCTC matcher")
axes[1].plot(x, [100 * S["per_database"][d]["bozorth3_eer"] for d in DBS], "s-", color=COLOR["BOZORTH3"], lw=2, ms=6, label="BOZORTH3")
axes[1].set_ylabel("dense EER (%)"); axes[1].legend(fontsize=7.5)
on, by, ub = [], [], []
for d in DBS:
    imp = [r for r in rows if r["db"] == d and not r["genuine"] and r["reference"]]
    xs, n = sum(r["SCTC"] for r in imp), len(imp)
    on.append(xs / n); by.append(sum(r["SCTC_code_only"] for r in imp) / n)
    ub.append(beta_dist.ppf(0.95, xs + 1, n - xs))
axes[2].plot(x, 100 * np.array(by), "o-", color=COLOR["impostor"], lw=2, ms=6, label="impostor release, gate bypassed")
axes[2].plot(x, 100 * np.array(ub), "v--", color=INK2, lw=1.2, ms=6, label="gate on: exact 95% upper bound (0 observed)" if not any(on) else "gate on: exact 95% upper bound")
axes[2].set_ylabel("impostor release (%)"); axes[2].legend(fontsize=7.5)
axes[2].set_xticks(x, [d.replace("_B", "").replace("_", " ") for d in DBS], rotation=35, ha="right")
save(fig, "database_level")
""")

md("## 5. Outcome heatmaps (enrolled finger × probe finger, SCTC)")
code("""
def heat(gated):
    fig, axes = plt.subplots(3, 4, figsize=(10, 8.2), gridspec_kw={"hspace": 0.45, "wspace": 0.15})
    for ax, d in zip(axes.ravel(), DBS):
        m = np.zeros((10, 10))
        for r in rows:
            if r["db"] == d:
                m[r["finger"] - 101, int(r["probe"].split("_")[0]) - 101] += r["SCTC" if gated else "SCTC_code_only"]
        image = ax.imshow(m / 20.0, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(d.replace("_B", "").replace("_", " "), fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        off = m.sum() - np.trace(m)
        n_off = sum(1 for r in rows if r["db"] == d and not r["genuine"] and r["reference"])
        ax.set_xlabel(f"diag {int(np.trace(m))}/200, off-diag {int(off)}/{n_off}", fontsize=7)
    fig.suptitle(("Gate on" if gated else "Gate bypassed") + ": rows = enrolled finger, columns = probe finger; "
                 "share of the 20 attempts per cell that release (4 splits × 5 probes)", fontsize=9.5)
    fig.colorbar(image, ax=axes, shrink=0.6, label="release share")
    return fig
save(heat(True), "heatmap_gate_on"); save(heat(False), "heatmap_gate_bypassed")
""")

md("## 6. Release statistic and the release–security frontier")
code("""
sym = [r for r in rows if r.get("symbols")]
g = np.array([r["symbols"]["S"] for r in sym if r["genuine"]]); i = np.array([r["symbols"]["S"] for r in sym if not r["genuine"]])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
bins = np.arange(min(g.min(), i.min()) - 2, max(g.max(), i.max()) + 4, 4)
axes[0].hist(i, bins=bins, color=COLOR["impostor"], alpha=0.75, label=f"impostor (n={len(i)})", density=True)
axes[0].hist(g, bins=bins, color=COLOR["genuine"], alpha=0.75, label=f"genuine (n={len(g)})", density=True)
axes[0].axvline(16, color=INK, lw=1, ls="--"); axes[0].text(17, axes[0].get_ylim()[1] * 0.9, "k = 16", fontsize=8)
axes[0].set_xlabel("S = correct − wrong retained symbols (attempt 0, gate bypassed)"); axes[0].set_ylabel("density"); axes[0].legend(fontsize=7.5)
K = [16, 24, 32, 40, 48]
gen_gate = [np.mean([r["gate"] and r["symbols"]["frontier"][j] for r in sym if r["genuine"]]) for j in range(5)]
imp_by = [np.mean([r["symbols"]["frontier"][j] for r in sym if not r["genuine"]]) for j in range(5)]
axes[1].plot(K, 100 * np.array(gen_gate), "o-", color=COLOR["genuine"], lw=2, ms=6, label="genuine release, gate on")
axes[1].plot(K, 100 * np.array(imp_by), "s-", color=COLOR["impostor"], lw=2, ms=6, label="impostor release, gate bypassed")
axes[1].set_xlabel("message length k (code symbols needed)"); axes[1].set_ylabel("release (%)"); axes[1].set_yscale("symlog", linthresh=1)
axes[1].legend(fontsize=7.5); axes[1].set_title("Raising k removes gate-bypassed impostor releases but costs genuine release", fontsize=8.5)
save(fig, "release_statistic_and_frontier")
print("gate-bypassed impostor releases by k:", dict(zip(K, [int(round(v * len(i))) for v in imp_by])))
""")

md("## 7. Failure anatomy and calibration of the predicted release probability")
code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"wspace": 0.55})
eds = ["FVC2000", "FVC2002", "FVC2004"]; stages = ["accepted", "decoder", "gate", "enrollment"]
tone = {"accepted": COLOR["SCTC"], "decoder": COLOR["B1"], "gate": COLOR["impostor"], "enrollment": INK2}
bottom = np.zeros(3)
for st in stages:
    v = np.array([np.mean([r["stage"] == st for r in rows if r["genuine"] and r["db"].startswith(e)]) for e in eds])
    axes[0].bar(eds, v, bottom=bottom, color=tone[st], edgecolor=SURFACE, linewidth=2, label=st, width=0.6); bottom += v
axes[0].set_ylabel("share of genuine attempts"); axes[0].grid(axis="x", visible=False)
axes[0].legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
axes[0].set_title("Outcome stage of genuine attempts", fontsize=9)
recs = {(x["db"], x["triplet"], x["finger"]): x for x in E["protected_primary.json"]["records"]}
pred, obs = [], []
for r in rows:
    rec = recs.get((r["db"], r["triplet"], r["finger"]))
    if r["genuine"] and r["gate"] and rec and rec.get("predicted") is not None:
        pred.append(rec["predicted"]); obs.append(float(r["SCTC"]))
pred, obs = np.array(pred), np.array(obs)
order = np.argsort(pred); parts = np.array_split(order, 8)
axes[1].plot([0.8, 1], [0.8, 1], color=GRID, lw=1.2); axes[1].set_xlim(0.8, 1.005); axes[1].set_ylim(0.8, 1.005)
axes[1].plot([pred[p].mean() for p in parts], [obs[p].mean() for p in parts], "o-", color=COLOR["SCTC"], lw=2, ms=6)
ece = sum(len(p) / len(pred) * abs(pred[p].mean() - obs[p].mean()) for p in parts)
axes[1].set_xlabel("predicted release probability (Eq. R2)"); axes[1].set_ylabel("observed release")
axes[1].set_title(f"Predicted vs observed release (gate passed): ECE {ece:.3f}, over-confident", fontsize=9)
save(fig, "failure_and_calibration")
""")

md("## 8. Verification accuracy: DET curves and score distributions")
code("""
V = E["verification.json"]
def det(gen, imp):
    t = np.unique(np.concatenate([gen, imp]))
    fmr = np.array([(imp >= x).mean() for x in t]); fnmr = np.array([(gen < x).mean() for x in t])
    return fmr, fnmr
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
ticks = np.array([0.001, 0.01, 0.05, 0.2, 0.5])
for ax, e in zip(axes, ["FVC2000", "FVC2002", "FVC2004"]):
    for name, key, marker in (("SCTC matcher", "sctc", "-"), ("BOZORTH3", "bozorth3", "--")):
        gen = np.concatenate([[r[3] for r in V[key][d] if r[2]] for d in DBS if d.startswith(e)])
        imp = np.concatenate([[r[3] for r in V[key][d] if not r[2]] for d in DBS if d.startswith(e)])
        fmr, fnmr = det(np.array(gen, float), np.array(imp, float))
        ax.plot(norm.ppf(np.clip(fmr, 1e-4, 0.999)), norm.ppf(np.clip(fnmr, 1e-4, 0.999)), marker, lw=2,
                color=COLOR["SCTC"] if key == "sctc" else COLOR["BOZORTH3"], label=name)
    ax.set_xticks(norm.ppf(ticks), [f"{100*t:g}" for t in ticks]); ax.set_yticks(norm.ppf(ticks), [f"{100*t:g}" for t in ticks])
    ax.set_xlim(norm.ppf(5e-4), norm.ppf(0.6)); ax.set_ylim(norm.ppf(5e-4), norm.ppf(0.6)); ax.set_title(e + " (pooled databases)")
    ax.set_xlabel("FMR (%)")
axes[0].set_ylabel("FNMR (%)"); axes[0].legend(fontsize=7.5)
save(fig, "det_curves")
fig, ax = plt.subplots(figsize=(6, 3))
gen = np.concatenate([[r[3] for r in V["sctc"][d] if r[2]] for d in DBS]); imp = np.concatenate([[r[3] for r in V["sctc"][d] if not r[2]] for d in DBS])
b = np.linspace(0, 1, 51)
ax.hist(imp, b, color=COLOR["impostor"], alpha=0.75, density=True, label="impostor"); ax.hist(gen, b, color=COLOR["genuine"], alpha=0.75, density=True, label="genuine")
ax.axvline(0.47, color=INK, ls="--", lw=1); ax.text(0.48, ax.get_ylim()[1] * 0.85, "gate 0.47", fontsize=8)
ax.set_xlabel("SCTC similarity score (dense protocol, all databases)"); ax.set_ylabel("density"); ax.legend(fontsize=7.5)
save(fig, "score_distributions")
print(f"{'database':<16}{'EER SCTC':>10}{'EER B3':>9}{'FMR100':>9}{'ZeroFMR':>9}")
for d in DBS:
    x = S["per_database"][d]; op = x["sctc_operating_points"]
    f100 = "n/e" if op["FMR100"] is None else f"{100*op['FMR100']:.1f}"
    print(f"{d:<16}{100*x['sctc_eer']:>9.2f}%{100*x['bozorth3_eer']:>8.2f}%{f100:>9}{100*op['ZeroFMR']:>8.1f}%")
""")

md("## 9. Ablations (one component changed; differences in genuine release with 95% finger-cluster intervals)")
code("""
items = [("fixed 48 symbols", P["ablations"]["fixed48"]), ("single hard decoding", P["ablations"]["single_hard"]),
         ("B1 instead of SCTC", P["ablations"]["B1_vs_SCTC"])]
items_all = [("hard descriptor (s = 0), split 123", S["ablations_123"]["hard"]), ("tracks only, split 123", S["ablations_123"]["tracks"]),
             ("fixed 48 symbols", A["ablations"]["fixed48"]), ("single hard decoding", A["ablations"]["single_hard"])]
fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True, gridspec_kw={"hspace": 0.45})
for ax, (title, it) in zip(axes, (("FVC2004", items), ("All twelve databases", items_all))):
    y = np.arange(len(it))[::-1]
    for yi, (name, d) in zip(y, it):
        ax.plot([100 * d["low"], 100 * d["high"]], [yi, yi], color=INK2, lw=1.5)
        ax.plot(100 * d["difference"], yi, "o", color=COLOR["SCTC"], ms=7)
    ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(y, [n for n, _ in it], fontsize=7.5); ax.set_title(title)
    ax.set_xlabel("ablation − SCTC (pp)")
save(fig, "ablations")
""")

md("## 10. Design study (FVC2000 and FVC2002 only): selection-induced agreement and the collision floor")
code("""
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
b9 = D["D9.json"]["bins"]
axes[0].plot([0.3, 0.9], [0.3, 0.9], color=GRID, lw=1.2)
axes[0].plot([b["predicted"] for b in b9], [b["measured"] for b in b9], "o", color=COLOR["SCTC"], ms=6)
axes[0].set_xlabel("predicted impostor bit agreement (tilted law)"); axes[0].set_ylabel("measured")
axes[0].set_title(f"slope {D['D9.json']['slope']:.2f}, Spearman {D['D9.json']['spearman_bins']:.2f}", fontsize=9)
q = D["D12.json"]["variants"]
for name, key, m in (("rank-transformed bits", "pit", "o-"), ("plain bits", "context_pflip", "s--")):
    axes[1].plot(range(1, 6), q[key]["confidence_quintiles"]["impostor"]["agreement_by_quintile"], m, lw=2, ms=6,
                 color=COLOR["impostor"] if key == "pit" else INK2, label=name)
axes[1].set_xlabel("probe-confidence quintile"); axes[1].set_ylabel("impostor symbol agreement"); axes[1].legend(fontsize=7.5)
axes[1].set_title("Confident reads agree more often", fontsize=9)
r0 = D["D10.json"]["R0"]["impostor_read_agreement"]; bp = D["D10.json"]["D10a_blind_pairs"]["summary"]["impostor_read_agreement"]
an = D["D1.json"]["grid"]["12"]["summary"]["impostor_read_agreement"]; pit = q["pit"]["summary"]["impostor_read_agreement"]
labels = ["matcher\\npairs", "blind\\npairs", "anchors", "anchors +\\nrank bits"]
axes[2].bar(range(4), [r0, bp, an, pit], color=COLOR["impostor"], edgecolor=SURFACE, linewidth=2, width=0.6)
axes[2].axhline(1 / 256, color=INK, ls="--", lw=1); axes[2].text(3.3, 0.02, "2⁻⁸", fontsize=8)
axes[2].set_xticks(range(4), labels, fontsize=7.5); axes[2].set_ylabel("impostor symbol agreement"); axes[2].grid(axis="x", visible=False)
axes[2].set_title("Collision floor at aligned locations", fontsize=9)
save(fig, "design_selection_and_collision")
""")

md("## 11. Runtime and record size")
code("""
dec = np.array([r["seconds_decoding"] for r in rows if "seconds_decoding" in r])
cod = np.array([x["seconds_coding"] for x in E["protected_primary.json"]["records"] if "seconds_coding" in x])
mt = np.concatenate([[r[4] for r in V["sctc"][d]] for d in DBS])
print(f"symbol reading + decoding: median {1000*np.median(dec):.1f} ms, 95th percentile {1000*np.quantile(dec, 0.95):.1f} ms")
print(f"enrollment coding (bits, code offset, sealing): median {1000*np.median(cod):.0f} ms")
print(f"one comparison (matcher): median {1000*np.median(mt):.1f} ms, 95th percentile {1000*np.quantile(mt, 0.95):.1f} ms")
print("sealed record length (bytes):", S["safety"]["S2"]["record_lengths"])
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.hist(1000 * dec, bins=40, color=COLOR["SCTC"]); ax.set_xlabel("symbol reading and decoding per attempt (ms)"); ax.set_ylabel("attempts")
save(fig, "runtime")
""")


def main():
    design_manifest()
    nb = nbformat.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.write(nb, NOTEBOOK)
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
