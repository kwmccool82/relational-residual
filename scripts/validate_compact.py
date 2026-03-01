#!/usr/bin/env python3
"""
Compare compact-mode results against verbose-mode results to validate
that compact output format preserves classification accuracy.

Usage:
  python3 research/paper/validate_compact.py
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

VERBOSE_DIR = Path(__file__).resolve().parent.parent.parent / "research" / "paper" / "results" / "primock57"
COMPACT_DIR = Path(__file__).resolve().parent.parent.parent / "research" / "paper" / "results" / "compact-validation" / "primock57"


def load_alignments(path: Path) -> dict:
    """Load alignment results, handling both verbose and compact formats."""
    with open(path) as f:
        data = json.load(f)
    # Build idx → alignment lookup
    alignments = data.get("alignments", [])
    # Also check for split responses (the bug we're fixing)
    alignments += data.get("alignments_continued", [])
    return {a["idx"]: a for a in alignments}


def compare_pair(verbose_path: Path, compact_path: Path) -> dict:
    """Compare one transcript's verbose vs compact classifications."""
    verbose = load_alignments(verbose_path)
    compact = load_alignments(compact_path)

    name = verbose_path.stem

    # Load metadata
    with open(verbose_path) as f:
        v_data = json.load(f)
    with open(compact_path) as f:
        c_data = json.load(f)

    v_meta = v_data.get("_meta", {})
    c_meta = c_data.get("_meta", {})
    v_usage = v_meta.get("usage", {})
    c_usage = c_meta.get("usage", {})

    expected = v_data.get("_source", {}).get("utterance_count", len(verbose))
    v_count = len(verbose)
    c_count = len(compact)

    stats = {
        "name": name,
        "expected_utterances": expected,
        "verbose_returned": v_count,
        "compact_returned": c_count,
        "verbose_output_tokens": v_usage.get("output_tokens", 0),
        "compact_output_tokens": c_usage.get("output_tokens", 0),
        "verbose_duration_ms": v_meta.get("duration_ms", 0),
        "compact_duration_ms": c_meta.get("duration_ms", 0),
        "parse_errors": len(c_data.get("_parse_errors", [])),
    }

    # Compare only indices present in both
    common_indices = sorted(set(verbose.keys()) & set(compact.keys()))
    stats["common_count"] = len(common_indices)

    # Classification agreement
    cls_match = 0
    cls_disagree = []
    for idx in common_indices:
        v_cls = verbose[idx]["classification"]
        c_cls = compact[idx]["classification"]
        if v_cls == c_cls:
            cls_match += 1
        else:
            cls_disagree.append({
                "idx": idx,
                "verbose": v_cls,
                "compact": c_cls,
                "text": verbose[idx].get("text", "")[:80],
            })
    stats["classification_match"] = cls_match
    stats["classification_agree_pct"] = (
        round(100 * cls_match / len(common_indices), 1)
        if common_indices else 0
    )

    # Taxonomy agreement
    tax_match = 0
    tax_disagree = []
    for idx in common_indices:
        v_cat = verbose[idx]["taxonomy_category"]
        c_cat = compact[idx]["taxonomy_category"]
        if v_cat == c_cat:
            tax_match += 1
        else:
            tax_disagree.append({
                "idx": idx,
                "verbose": v_cat,
                "compact": c_cat,
                "text": verbose[idx].get("text", "")[:80],
            })
    stats["taxonomy_match"] = tax_match
    stats["taxonomy_agree_pct"] = (
        round(100 * tax_match / len(common_indices), 1)
        if common_indices else 0
    )

    # Both agree (exact match on both fields)
    both_match = sum(
        1 for idx in common_indices
        if verbose[idx]["classification"] == compact[idx]["classification"]
        and verbose[idx]["taxonomy_category"] == compact[idx]["taxonomy_category"]
    )
    stats["both_match"] = both_match
    stats["both_agree_pct"] = (
        round(100 * both_match / len(common_indices), 1)
        if common_indices else 0
    )

    # Binary agreement: RETAINED vs discarded (RESIDUAL+PARTIAL)
    binary_match = 0
    for idx in common_indices:
        v_bin = "RETAINED" if verbose[idx]["classification"] == "RETAINED" else "DISCARDED"
        c_bin = "RETAINED" if compact[idx]["classification"] == "RETAINED" else "DISCARDED"
        if v_bin == c_bin:
            binary_match += 1
    stats["binary_match"] = binary_match
    stats["binary_agree_pct"] = (
        round(100 * binary_match / len(common_indices), 1)
        if common_indices else 0
    )

    # Disagreement details
    stats["classification_disagreements"] = cls_disagree[:10]
    stats["taxonomy_disagreements"] = tax_disagree[:10]

    return stats


def main():
    if not COMPACT_DIR.exists():
        print(f"No compact results found at {COMPACT_DIR}")
        print("Run: python3 research/paper/residual_alignment.py primock57 "
              "--compact --output-dir results/compact-validation "
              "--limit 10 --reprocess")
        sys.exit(1)

    compact_files = sorted(COMPACT_DIR.glob("*.json"))
    if not compact_files:
        print("No compact result files found.")
        sys.exit(1)

    print("=" * 70)
    print("COMPACT vs VERBOSE VALIDATION")
    print("=" * 70)

    all_stats = []
    for compact_path in compact_files:
        verbose_path = VERBOSE_DIR / compact_path.name
        if not verbose_path.exists():
            print(f"\n  ⚠ No verbose result for {compact_path.name}, skipping")
            continue
        stats = compare_pair(verbose_path, compact_path)
        all_stats.append(stats)

    # Per-transcript summary
    print(f"\n{'File':<30s} {'Utts':>5s} {'V→':>4s} {'C→':>4s}"
          f" {'Cls%':>6s} {'Tax%':>6s} {'Both%':>6s} {'Bin%':>6s}"
          f" {'VTok':>7s} {'CTok':>7s} {'Ratio':>6s}"
          f" {'VTime':>7s} {'CTime':>7s}")
    print("-" * 130)

    for s in all_stats:
        v_tok = s["verbose_output_tokens"]
        c_tok = s["compact_output_tokens"]
        ratio = f"{v_tok/c_tok:.0f}x" if c_tok > 0 else "n/a"
        v_time = f"{s['verbose_duration_ms']/1000:.0f}s" if s['verbose_duration_ms'] else "?"
        c_time = f"{s['compact_duration_ms']/1000:.0f}s" if s['compact_duration_ms'] else "?"
        print(
            f"{s['name']:<30s} {s['expected_utterances']:>5d}"
            f" {s['verbose_returned']:>4d} {s['compact_returned']:>4d}"
            f" {s['classification_agree_pct']:>5.1f}%"
            f" {s['taxonomy_agree_pct']:>5.1f}%"
            f" {s['both_agree_pct']:>5.1f}%"
            f" {s['binary_agree_pct']:>5.1f}%"
            f" {v_tok:>7d} {c_tok:>7d} {ratio:>6s}"
            f" {v_time:>7s} {c_time:>7s}"
        )

    # Aggregate
    if all_stats:
        n = len(all_stats)
        total_common = sum(s["common_count"] for s in all_stats)
        total_cls = sum(s["classification_match"] for s in all_stats)
        total_tax = sum(s["taxonomy_match"] for s in all_stats)
        total_both = sum(s["both_match"] for s in all_stats)
        total_bin = sum(s["binary_match"] for s in all_stats)
        total_v_tok = sum(s["verbose_output_tokens"] for s in all_stats)
        total_c_tok = sum(s["compact_output_tokens"] for s in all_stats)
        total_v_time = sum(s["verbose_duration_ms"] for s in all_stats)
        total_c_time = sum(s["compact_duration_ms"] for s in all_stats)
        total_parse_err = sum(s["parse_errors"] for s in all_stats)
        total_expected = sum(s["expected_utterances"] for s in all_stats)

        print("-" * 130)
        print(f"\n  AGGREGATE ({n} transcripts, {total_common} utterances compared)")
        print(f"    Classification agreement:  {100*total_cls/total_common:.1f}%")
        print(f"    Taxonomy agreement:        {100*total_tax/total_common:.1f}%")
        print(f"    Both (exact match):        {100*total_both/total_common:.1f}%")
        print(f"    Binary (RET vs DISC):      {100*total_bin/total_common:.1f}%")
        print(f"    Compact completeness:      "
              f"{sum(s['compact_returned'] for s in all_stats)}"
              f"/{total_expected} utterances returned"
              f" ({100*sum(s['compact_returned'] for s in all_stats)/total_expected:.1f}%)")
        if total_parse_err:
            print(f"    Parse errors:              {total_parse_err}")
        print()
        print(f"    Output tokens:  verbose={total_v_tok:,d}  compact={total_c_tok:,d}"
              f"  reduction={100*(1-total_c_tok/total_v_tok):.0f}%"
              f"  ratio={total_v_tok/max(total_c_tok,1):.0f}x")
        print(f"    Wall time:      verbose={total_v_time/1000:.0f}s"
              f"  compact={total_c_time/1000:.0f}s"
              f"  speedup={total_v_time/max(total_c_time,1):.1f}x")

        # Show classification disagreement patterns
        all_cls_disagree = []
        for s in all_stats:
            all_cls_disagree.extend(s["classification_disagreements"])

        if all_cls_disagree:
            # Count disagreement patterns
            patterns = defaultdict(int)
            for d in all_cls_disagree:
                patterns[f"{d['verbose']} → {d['compact']}"] += 1

            print(f"\n  CLASSIFICATION DISAGREEMENT PATTERNS:")
            for pattern, count in sorted(patterns.items(), key=lambda x: -x[1]):
                print(f"    {pattern:<30s} {count:>4d}")

            print(f"\n  SAMPLE DISAGREEMENTS (first 10):")
            for d in all_cls_disagree[:10]:
                print(f"    [{d['idx']:>3d}] {d['verbose']:<10s} → {d['compact']:<10s}"
                      f"  {d['text']}")

    # Save full results
    out_path = COMPACT_DIR.parent / "validation_results.json"
    with open(out_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n  Full results: {out_path}")


if __name__ == "__main__":
    main()
