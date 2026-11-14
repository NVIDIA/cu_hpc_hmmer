#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
compare_jackhmmer.py -- compare two jackhmmer (-o) outputs with numeric tolerance.

jackhmmer is iterative, so its main output contains one "Scores for complete
sequences" table per query per round. This script parses those tables and
compares the two files query-by-query and round-by-round, tolerating the small
floating-point differences expected between the CPU and GPU pipelines.

Everything cosmetic is ignored: headers, timings, option lines, domain
annotation, and alignments -- so outputs produced with or without --noali
compare equally. By default only a summary is printed; use --details to also
list every individual mismatch. Run with --help for the full option list.
"""

import argparse
import gzip
import math
import re
import sys
from collections import Counter, OrderedDict

DASHES = re.compile(r'^\s*-{4,}')                 # column-separator rule, not the "--- foo ---" headers
QUERY_RE = re.compile(r'^Query:\s+(\S+)')
ROUND_RE = re.compile(r'^@@\s*Round:\s*(\d+)')
CONV_RE = re.compile(r'^@@\s*CONVERGED', re.IGNORECASE)

# Difference categories, in the order they are reported in the summary.
CATEGORY_LABELS = OrderedDict([
    ('query_only_a', 'queries only in A'),
    ('query_only_b', 'queries only in B'),
    ('convergence',  'convergence status mismatches'),
    ('round_count',  'round-count mismatches'),
    ('round_only',   'rounds present in only one file'),
    ('hit_only_a',   'hits only in A'),
    ('hit_only_b',   'hits only in B'),
    ('inclusion',    'inclusion-threshold changes'),
    ('score',        'bit-score diffs beyond tolerance'),
    ('evalue',       'E-value diffs beyond tolerance'),
])


class Hit:
    __slots__ = ('name', 'evalue', 'score', 'included')

    def __init__(self, name, evalue, score, included):
        self.name = name
        self.evalue = evalue
        self.score = score
        self.included = included


def _open(path):
    return gzip.open(path, 'rt') if path.endswith('.gz') else open(path)


def parse_row(line, included):
    """Parse a 'Scores for complete sequences' data row, or return None."""
    t = line.split()
    if len(t) < 9:
        return None
    try:
        evalue = float(t[0])
        score = float(t[1])
        # columns 2..7 must also be numeric (bias, best-dom E/score/bias, exp, N)
        for j in (2, 3, 4, 5, 6):
            float(t[j])
        int(t[7])
    except ValueError:
        return None
    return Hit(t[8], evalue, score, included)


def parse_file(path):
    """query -> {'rounds': {n: {name: Hit}}, 'converged': bool, 'nrounds': int}"""
    queries = OrderedDict()
    q = None
    rnd = None
    table = None          # None | 'wait_dash' | 'rows'
    included = True

    def new_round(n):
        queries[q]['rounds'].setdefault(n, {})
        queries[q]['nrounds'] = max(queries[q]['nrounds'], n)

    with _open(path) as fh:
        for line in fh:
            m = QUERY_RE.match(line)
            if m:
                q = m.group(1)
                queries.setdefault(q, {'rounds': OrderedDict(),
                                       'converged': False, 'nrounds': 0})
                rnd, table = None, None
                continue
            if q is None:
                continue

            m = ROUND_RE.match(line)
            if m:
                rnd = int(m.group(1))
                new_round(rnd)
                table = None
                continue

            if CONV_RE.match(line):
                queries[q]['converged'] = True
                continue

            if line.startswith('Scores for complete sequences'):
                if rnd is None:                    # non-iterative output (phmmer/hmmsearch)
                    rnd = 1
                    new_round(rnd)
                table, included = 'wait_dash', True
                continue

            if table == 'wait_dash':
                if 'No hits detected' in line or 'No targets detected' in line:
                    table = None
                elif DASHES.match(line):
                    table = 'rows'
                continue

            if table == 'rows':
                if not line.strip():
                    table = None
                elif 'inclusion threshold' in line:
                    included = False
                else:
                    hit = parse_row(line, included)
                    if hit is None:                # e.g. "Domain annotation..." -> table ended
                        table = None
                    else:
                        queries[q]['rounds'][rnd][hit.name] = hit
    return queries


def log10c(x, floor=1e-300):
    return math.log10(max(x, floor))


def percentile(sorted_vals, pct):
    """Linear-interpolation percentile of an already-sorted list."""
    if not sorted_vals:
        return float('nan')
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def compare(A, B, args):
    """Return (diffs, stats).

    diffs is a list of (query, round_or_None, category, message) tuples.
    stats holds top-line counts used by the summary.
    """
    diffs = []
    hits_ok = 0
    score_deltas, eval_deltas = [], []      # per common-hit deltas, for --stats

    def add(cat, query, rnd, msg):
        diffs.append((query, rnd, cat, msg))

    for q in A:
        if q not in B:
            add('query_only_a', q, None, "query only in A: %s" % q)
    for q in B:
        if q not in A:
            add('query_only_b', q, None, "query only in B: %s" % q)

    common_q = [q for q in A if q in B]
    for q in common_q:
        da, db = A[q], B[q]

        if da['converged'] != db['converged']:
            add('convergence', q, None,
                "convergence differs: A=%s B=%s" % (da['converged'], db['converged']))
        if da['nrounds'] != db['nrounds']:
            add('round_count', q, None,
                "round count differs: A=%d B=%d" % (da['nrounds'], db['nrounds']))

        ra, rb = set(da['rounds']), set(db['rounds'])
        for r in sorted(ra ^ rb):
            add('round_only', q, r,
                "round %d present only in %s" % (r, 'A' if r in ra else 'B'))

        common = sorted(ra & rb)
        if not args.all_rounds and common:
            common = [common[-1]]                  # default: final common round only

        for r in common:
            ha, hb = da['rounds'][r], db['rounds'][r]
            na = {n for n, h in ha.items() if h.included or not args.included_only}
            nb = {n for n, h in hb.items() if h.included or not args.included_only}

            for n in sorted(na - nb):
                h = ha[n]
                add('hit_only_a', q, r,
                    "round %d: hit only in A: %s (score %.2f, E %.2g)" % (r, n, h.score, h.evalue))
            for n in sorted(nb - na):
                h = hb[n]
                add('hit_only_b', q, r,
                    "round %d: hit only in B: %s (score %.2f, E %.2g)" % (r, n, h.score, h.evalue))

            for n in sorted(na & nb):
                a, b = ha[n], hb[n]
                score_d = abs(a.score - b.score)
                dlog = abs(log10c(a.evalue) - log10c(b.evalue))
                if args.stats:
                    score_deltas.append(score_d)
                    eval_deltas.append(dlog)
                bad = False
                if a.included != b.included:
                    add('inclusion', q, r,
                        "round %d: inclusion differs for %s: A=%s B=%s" % (r, n, a.included, b.included))
                    bad = True
                if score_d > args.score_tol:
                    add('score', q, r,
                        "round %d: score diff %s: A=%.2f B=%.2f (|d|=%.3f > %.3f)"
                        % (r, n, a.score, b.score, score_d, args.score_tol))
                    bad = True
                if dlog > args.eval_tol:
                    add('evalue', q, r,
                        "round %d: E-value diff %s: A=%.2g B=%.2g (dlog10=%.2f > %.2f)"
                        % (r, n, a.evalue, b.evalue, dlog, args.eval_tol))
                    bad = True
                if not bad:
                    hits_ok += 1

    stats = {
        'queries_a': len(A),
        'queries_b': len(B),
        'queries_common': len(common_q),
        'hits_ok': hits_ok,
        'score_deltas': score_deltas,
        'eval_deltas': eval_deltas,
    }
    return diffs, stats


def print_summary(diffs, stats, out=sys.stdout):
    counts = Counter(cat for (_, _, cat, _) in diffs)
    affected = {q for (q, _, _, _) in diffs}
    p = lambda s='': print(s, file=out)

    p("Summary")
    p("  queries:                       A=%d  B=%d  common=%d"
      % (stats['queries_a'], stats['queries_b'], stats['queries_common']))
    p("  hits matched within tolerance: %d" % stats['hits_ok'])
    p("  queries with differences:      %d" % len(affected))
    if diffs:
        p("  differences by category:")
        for cat, label in CATEGORY_LABELS.items():
            if counts.get(cat):
                p("      %-34s %d" % (label + ':', counts[cat]))
    p()
    if not diffs:
        p("MATCH: outputs are equivalent within tolerance.")
    else:
        p("DIFFER: %d difference(s) across %d quer%s. "
          "Re-run with --details for the full list."
          % (len(diffs), len(affected), 'y' if len(affected) == 1 else 'ies'))


def print_stats(stats, out=sys.stdout):
    p = lambda s='': print(s, file=out)
    sd = sorted(stats['score_deltas'])
    ed = sorted(stats['eval_deltas'])
    p()
    p("Numeric deltas across %d common hit(s) (use to pick tolerances):" % len(sd))
    if not sd:
        p("  (no common hits in the compared rounds)")
        return

    def row(label, vals):
        return "  %-16s %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f" % (
            label, max(vals), sum(vals) / len(vals),
            percentile(vals, 50), percentile(vals, 90),
            percentile(vals, 95), percentile(vals, 99))

    p("  %-16s %9s %9s %9s %9s %9s %9s"
      % ('', 'max', 'mean', 'p50', 'p90', 'p95', 'p99'))
    p(row('|d score| (bits)', sd))
    p(row('d log10(Eval)', ed))


def print_details(diffs, out=sys.stdout):
    p = lambda s='': print(s, file=out)
    p()
    p("Differences (full list)")
    order = []
    seen = set()
    for (q, _, _, _) in diffs:
        if q not in seen:
            seen.add(q)
            order.append(q)
    for q in order:
        p("  [%s]" % q)
        for (qq, _, _, msg) in diffs:
            if qq == q:
                p("      " + msg)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="compare_jackhmmer.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Compare two jackhmmer (-o) main outputs with numeric tolerance.\n\n"
            "jackhmmer is iterative: its output has one 'Scores for complete\n"
            "sequences' table per query per round. This tool parses those tables\n"
            "and compares the two files query-by-query and round-by-round,\n"
            "tolerating the small floating-point differences expected between the\n"
            "CPU and GPU pipelines. Headers, timings, option lines, domain\n"
            "annotation, and alignments are ignored, so outputs produced with or\n"
            "without --noali compare equally.\n\n"
            "By default only a summary is printed; use --details to also list\n"
            "every individual mismatch."),
        epilog=(
            "differences detected (each counts toward the totals):\n"
            "  * queries present in only one file\n"
            "  * convergence-status or round-count mismatches\n"
            "  * a round present in only one file\n"
            "  * a hit present in only one file\n"
            "  * a hit that crosses the inclusion threshold\n"
            "  * a bit score differing by more than --score-tol\n"
            "  * an E-value differing by more than --eval-tol orders of magnitude\n\n"
            "exit status:\n"
            "  0   outputs are equivalent within tolerance\n"
            "  1   one or more differences were found\n\n"
            "examples:\n"
            "  compare_jackhmmer.py ref.out gpu.out\n"
            "  compare_jackhmmer.py --details --all-rounds ref.out gpu.out\n"
            "  compare_jackhmmer.py --included-only --score-tol 0.05 ref.out gpu.out\n"))

    ap.add_argument("file_a", metavar="FILE_A",
                    help="first jackhmmer -o output (reference); may be .gz")
    ap.add_argument("file_b", metavar="FILE_B",
                    help="second jackhmmer -o output (e.g. GPU run); may be .gz")

    ap.add_argument("-d", "--details", action="store_true",
                    help="in addition to the summary, print the full list of "
                         "individual mismatches grouped by query")
    ap.add_argument("--stats", action="store_true",
                    help="print max/mean/percentiles of the per-hit |delta score| "
                         "and |delta log10(E-value)| across all common hits, to "
                         "help choose --score-tol / --eval-tol")
    ap.add_argument("--score-tol", type=float, default=0.1, metavar="BITS",
                    help="max allowed |delta bit score| before a hit is flagged "
                         "(default: 0.1)")
    ap.add_argument("--eval-tol", type=float, default=1.0, metavar="ORDERS",
                    help="max allowed |delta log10(E-value)|, i.e. orders of "
                         "magnitude, before a hit is flagged (default: 1.0)")
    ap.add_argument("--included-only", action="store_true",
                    help="compare only hits above the inclusion threshold "
                         "(ignore reported-but-not-included hits)")
    ap.add_argument("--all-rounds", action="store_true",
                    help="compare every round of each query (default: only the "
                         "final round the two files have in common)")
    return ap


def main():
    args = build_parser().parse_args()

    A = parse_file(args.file_a)
    B = parse_file(args.file_b)

    print("file A: %s" % args.file_a)
    print("file B: %s" % args.file_b)
    print()

    diffs, stats = compare(A, B, args)
    print_summary(diffs, stats)
    if args.stats:
        print_stats(stats)
    if diffs and args.details:
        print_details(diffs)

    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
