"""Write osaudit.toml for paper/SCTC_paper.tex.

Most printed numbers match a value of results/paper/*.json directly. A number that would also match by chance
(many shares lie in [0, 1]) is pinned to the value it reports by a [[numbers.derive]] entry scoped to its line;
the line is found from a snippet of its context, so the file can be regenerated after the paper changes.
Numbers that are not results (a postal code, a standard number, digest fragments) are [[numbers.allow]] entries.

Usage: python scripts/make_osaudit_toml.py > osaudit.toml
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper/SCTC_paper.tex"
SCHEMA = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/audit-v1.json"

# (context snippet on the line, printed value, occurrence of that value on the line or None for all, expression)
DERIVE = [
    ("released keys for 2.2\\%", "2.2%", None, "discussion.bypassed_share_k16"),
    ("{\\varsigma} = 0.18", "0.18", None, "method.descriptor.radial_sigma"),
    ("c_{ij}=0.45", "0.45", None, "method.matcher.position_cost_weight"),
    ("c_{ij}=0.45", "0.25", None, "method.matcher.orientation_cost_weight"),
    ("c_{ij}=0.45", "0.30", None, "method.matcher.descriptor_cost_weight"),
    ("c_{ij}=0.45", "0.10", None, "method.matcher.quality_cost_weight"),
    ("c_{ij}=0.45", "0.12", None, "method.matcher.type_cost_weight"),
    ("0.65\\,n_H+0.35\\,e_H", "0.65", None, "method.matcher.node_score_weight"),
    ("0.65\\,n_H+0.35\\,e_H", "0.35", None, "method.matcher.edge_score_weight"),
    ("s\\ge 0.47", "0.47", None, "method.code.gate"),
    ("{accepted} if {s}", "0.30", None, "method.enrollment.pair_floor"),
    ("of at least 0.30 are merged", "0.30", None, "method.enrollment.edge_floor"),
    ("with probability 0.04 + 0.28", "0.04", 1, "method.views.deletion_probability_floor"),
    ("with probability 0.04 + 0.28", "0.04", 2, "method.views.strain_magnitude"),
    ("with probability 0.04 + 0.28", "0.04", 3, "method.views.strain_magnitude"),
    ("with probability 0.04 + 0.28", "0.28", None, "method.views.deletion_probability_quality_weight"),
    ("with probability 0.04 + 0.28", "4%", None, "method.views.strain_magnitude"),
    ("release rate is at most 0.1\\%", "0.1%", None, "protocol.margins.H3_share"),
    ("are S1, at most 2\\%", "2%", None, "protocol.safety.S1_share"),
    ("upper bound is 1", "0.05", None, "protocol.alpha"),
    ("FMR100 and FMR1000 are the lowest FNMR", "0.1%", None, "protocol.operating_points_share[1]"),
    ("FMR100 and FMR1000 are the lowest FNMR", "1%", None, "protocol.operating_points_share[0]"),
    ("against 495 (61.9\\%) for B2", "6.0%", None, "table_III.FVC2004.release.B1.share"),
    ("H3: gate-on impostor upper bound", "0.1%", None, "protocol.margins.H3_share"),
    ("H3: gate-on impostor upper bound", "0.042%", 1, "table_II.FVC2004.H3.upper_share"),
    ("H3: gate-on impostor upper bound", "0.014%", None, "table_II.all.H3.upper_share"),
    ("H3: gate-on impostor upper bound", "0.042%", 2, "table_II.FVC2000.H3.upper_share"),
    ("H3: gate-on impostor upper bound", "0.042%", 3, "table_II.FVC2002.H3.upper_share"),
    ("H4: EER(SCTC)", "0.69", None, "table_II.FVC2004.H4.high_pp"),
    ("H4: EER(SCTC)", "0.25", None, "table_II.all.H4.high_pp_abs"),
    ("H4: EER(SCTC)", "0.74", None, "table_II.FVC2002.H4.high_pp_abs"),
    ("B1, fuzzy commitment, RS(48, 16) & 118", "6.0%", None, "table_III.FVC2004.release.B1.share"),
    ("FVC2000 DB1 & 177", "11.8%", None, "table_IV.FVC2000_DB1_B.FMR100"),
    ("FVC2000 DB2 & 164", "10.4%", None, "table_IV.FVC2000_DB2_B.FMR100"),
    ("FVC2000 DB4 & 156", "11.8%", None, "table_IV.FVC2000_DB4_B.FMR100"),
    ("FVC2002 DB1 & 185", "3.9%", None, "table_IV.FVC2002_DB1_B.FMR100"),
    ("FVC2002 DB1 & 185", "8.6%", None, "table_IV.FVC2002_DB1_B.ZeroFMR"),
    ("FVC2002 DB2 & 195", "1.4%", None, "table_IV.FVC2002_DB2_B.FMR100"),
    ("FVC2002 DB2 & 195", "5.0%", None, "table_IV.FVC2002_DB2_B.ZeroFMR"),
    ("FVC2002 DB3 & 148", "7.5%", None, "table_IV.FVC2002_DB3_B.FMR100"),
    ("FVC2002 DB4 & 185", "8.2%", None, "table_IV.FVC2002_DB4_B.FMR100"),
    ("FVC2004 DB1 & 160", "8.9%", None, "table_IV.FVC2004_DB1_B.FMR100"),
    ("FVC2004 DB3 & 184", "2.5%", None, "table_IV.FVC2004_DB3_B.FMR100"),
    ("FVC2004 DB3 & 184", "3.9%", None, "table_IV.FVC2004_DB3_B.ZeroFMR"),
    ("FVC2004 DB4 & 170", "11.8%", None, "table_IV.FVC2004_DB4_B.FMR100"),
    ("probe-finger pairs, and 62\\%", "5%", None, "results.database_level.heatmap.top_fraction"),
    ("probe-finger pairs, and 62\\%", "62%", None, "results.database_level.heatmap.top_share"),
    ("reach the gate threshold of 0.47", "0.47", None, "method.code.gate"),
    ("reach the gate threshold of 0.47", "1.4%", None, "results.verification_accuracy.fmr100_min"),
    ("reach the gate threshold of 0.47", "1%", None, "protocol.operating_points_share[0]"),
    ("for independent uniform bytes", "0.4%", None, "results.code_layer.uniform_byte_share"),
    ("& slope 0.73, Spearman 1.00", "0.73", None, "table_V.selection_law.slope"),
    ("Persistence block & 48 instead of 80", "0.75", None, "table_V.persistence_block.difference_pp_abs"),
    ("Persistence block & 48 instead of 80", "0.12", None, "table_V.persistence_block.eer_difference_pp"),
    ("it underpredicts by about 0.05", "0.05", None, "table_V.selection_law.underprediction"),
    ("it underpredicts by about 0.05", "0.32", None, "table_V.selection_law.spearman_bits"),
    ("it underpredicts by about 0.05", "0.75", None, "table_V.selection_law.q_weights[0]"),
    ("it underpredicts by about 0.05", "0.25", None, "table_V.selection_law.q_weights[1]"),
    ("impostor agreement of 0.20--0.24", "0.20", None, "table_V.anchors.agreement_range[1]"),
    ("impostor agreement of 0.20--0.24", "0.24", None, "table_V.anchors.agreement_range[0]"),
    ("(S1: 0.42\\%)", "0.42%", None, "results.runtime.failed_share"),
    ("the FNMR is 5.9\\% at FMR", "5.9%", None, "table_VI.accuracy_share.FMR100"),
    ("the FNMR is 5.9\\% at FMR", "7.8%", None, "table_VI.accuracy_share.FMR1000"),
    ("the FNMR is 5.9\\% at FMR", "10.0%", None, "table_VI.accuracy_share.FMR10000"),
    ("the FNMR is 5.9\\% at FMR", "10.9%", None, "table_VI.accuracy_share.ZeroFMR"),
    ("the FNMR is 5.9\\% at FMR", "1%", 1, "protocol.operating_points_share[0]"),
    ("the FNMR is 5.9\\% at FMR", "1%", 2, "protocol.operating_points_share[0]"),
    ("the FNMR is 5.9\\% at FMR", "0.1%", None, "protocol.operating_points_share[1]"),
    ("the FNMR is 5.9\\% at FMR", "0.01%", 1, "protocol.operating_points_share[2]"),
    ("the FNMR is 5.9\\% at FMR", "0.01%", 2, "protocol.operating_points_share[2]"),
    ("REJ\\_ENROLL / REJ\\_NGRA / REJ\\_NIRA &", "0%", 1, "table_VI.failures_share.REJ_ENROLL"),
    ("REJ\\_ENROLL / REJ\\_NGRA / REJ\\_NIRA &", "0%", 2, "table_VI.failures_share.REJ_NGRA"),
    ("REJ\\_ENROLL / REJ\\_NGRA / REJ\\_NIRA &", "0%", 3, "table_VI.failures_share.REJ_NIRA"),
    ("(22.7\\% against 0.4\\%)", "0.4%", None, "results.code_layer.uniform_byte_share"),
    ("bound the gated impostor rate only to 0.014", "0.014%", None, "table_II.all.H3.upper_share"),
]
ALLOW = [
    ("Pune 411081", "411081", "postal code in the author's affiliation, not a result"),
    ("ISO/IEC 24745", "24745", "number of the cited standard ISO/IEC 24745, not a result"),
    ("3fb6447c", "6213", "last four hex digits of the SHA-256 digest of the MINDTCT binary, not a quantity"),
    ("238d06ea", "7220", "last four hex digits of the SHA-256 digest of the BOZORTH3 binary, not a quantity"),
]


def line_of(lines: list[str], snippet: str) -> int:
    def plain(line: str) -> str:            # snippets are written without the formatting commands
        for command in ("\\ensuremath", "\\textit", "\\textbf"):
            line = line.replace(command, "")
        return line
    hits = [i + 1 for i, line in enumerate(lines) if snippet in plain(line)]
    if len(hits) != 1:
        raise SystemExit(f"context {snippet!r} found on {len(hits)} lines of {PAPER}")
    return hits[0]


def toml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> int:
    lines = (ROOT / PAPER).read_text(encoding="ascii").split("\n")
    out = [f'schema = "{SCHEMA}"', "",
           "# Audit of the paper with osaudit (https://github.com/ASSERT-KTH/osaudit).",
           "# Generated by scripts/make_osaudit_toml.py; regenerate it after changing the paper.", "",
           "[paper]", f'tex = ["{PAPER}"]', "",
           "[results]", 'files = ["results/paper/*.json"]', 'instruments = ["scripts/paper_values.py"]', "",
           "[[results.depends]]", 'file = "results/paper/method.json"',
           'instruments = ["scripts/paper_values.py", "sctc/config.py", "sctc/coding/bits.py", "sctc/record.py"]', "",
           "[[results.depends]]", 'file = "results/paper/table_I.json"',
           'instruments = ["scripts/paper_values.py", "sctc/config.py"]', ""]
    for snippet, value, occurrence, expr in DERIVE:
        out += ["[[numbers.derive]]", f"value = {toml_str(value)}", f"expr = {toml_str(expr)}",
                f'file = "{PAPER}"', f"line = {line_of(lines, snippet)}"]
        if occurrence is not None:
            out.append(f"occurrence = {occurrence}")
        out.append("")
    for snippet, value, reason in ALLOW:
        out += ["[[numbers.allow]]", f"value = {toml_str(value)}", f"reason = {toml_str(reason)}",
                f'file = "{PAPER}"', f"line = {line_of(lines, snippet)}", ""]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
