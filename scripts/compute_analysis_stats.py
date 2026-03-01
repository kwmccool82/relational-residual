#!/usr/bin/env python3
"""Compute all Phase 1 analysis statistics from individual result files."""

import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

RESULTS_DIR = Path("results")
DATASETS = ["aci-bench", "mts-dialog", "primock57"]
SKIP_DIRS = {"compact-validation", "primock57-verbose-backup", "summary"}

DEEP_RELATIONAL = {
    "emotional_expression", "coping_communication", "identity_life_context",
    "life_disruption", "people_relationships", "unresolved_concerns"
}
SURFACE_RELATIONAL = {"interaction_dynamics", "social_rapport"}
NON_RELATIONAL = {"not_applicable", "logistical_administrative"}


def load_results(dataset):
    """Load all result files for a dataset."""
    results = []
    d = RESULTS_DIR / dataset
    for f in sorted(d.glob("*.json")):
        with open(f) as fh:
            data = json.load(fh)
        data["_filename"] = f.stem
        results.append(data)
    return results


def classify_taxonomy(cat):
    if cat in DEEP_RELATIONAL:
        return "deep"
    elif cat in SURFACE_RELATIONAL:
        return "surface"
    else:
        return "non_relational"


def analyze_dataset(dataset, results):
    """Compute all statistics for a dataset."""
    stats = {
        "dataset": dataset,
        "transcripts": len(results),
        "per_transcript": [],
    }

    total_utts = 0
    total_retained = 0
    total_residual = 0
    total_partial = 0
    taxonomy_all = Counter()
    taxonomy_discarded = Counter()
    deep_per_transcript = []

    for r in results:
        aligns = r.get("alignments", [])
        n = len(aligns)
        total_utts += n

        retained = sum(1 for a in aligns if a["classification"] == "RETAINED")
        residual = sum(1 for a in aligns if a["classification"] == "RESIDUAL")
        partial = sum(1 for a in aligns if a["classification"] == "PARTIAL")
        discarded = residual + partial

        total_retained += retained
        total_residual += residual
        total_partial += partial

        # Per-transcript stats
        discard_pct = (discarded / n * 100) if n > 0 else 0
        t_stats = {
            "name": r["_filename"],
            "utterances": n,
            "retained": retained,
            "residual": residual,
            "partial": partial,
            "discard_pct": discard_pct,
        }

        # Taxonomy
        deep_count = 0
        for a in aligns:
            cat = a.get("taxonomy_category", "not_applicable")
            taxonomy_all[cat] += 1
            if a["classification"] in ("RESIDUAL", "PARTIAL"):
                taxonomy_discarded[cat] += 1
            tier = classify_taxonomy(cat)
            if tier == "deep":
                deep_count += 1

        t_stats["deep_relational"] = deep_count
        deep_per_transcript.append(deep_count)

        # Deep relational in discarded only
        deep_in_discarded = sum(
            1 for a in aligns
            if a["classification"] in ("RESIDUAL", "PARTIAL")
            and classify_taxonomy(a.get("taxonomy_category", "not_applicable")) == "deep"
        )
        t_stats["deep_in_discarded"] = deep_in_discarded

        stats["per_transcript"].append(t_stats)

    discard_pcts = [t["discard_pct"] for t in stats["per_transcript"] if t["utterances"] > 0]
    utt_counts = [t["utterances"] for t in stats["per_transcript"]]

    stats["total_utterances"] = total_utts
    stats["total_retained"] = total_retained
    stats["total_residual"] = total_residual
    stats["total_partial"] = total_partial
    stats["total_discarded"] = total_residual + total_partial
    stats["retained_pct"] = total_retained / total_utts * 100 if total_utts else 0
    stats["residual_pct"] = total_residual / total_utts * 100 if total_utts else 0
    stats["partial_pct"] = total_partial / total_utts * 100 if total_utts else 0
    stats["discarded_pct"] = stats["total_discarded"] / total_utts * 100 if total_utts else 0

    stats["discard_mean"] = statistics.mean(discard_pcts) if discard_pcts else 0
    stats["discard_median"] = statistics.median(discard_pcts) if discard_pcts else 0
    stats["discard_min"] = min(discard_pcts) if discard_pcts else 0
    stats["discard_max"] = max(discard_pcts) if discard_pcts else 0
    stats["discard_sd"] = statistics.stdev(discard_pcts) if len(discard_pcts) > 1 else 0
    stats["utt_mean"] = statistics.mean(utt_counts) if utt_counts else 0
    stats["utt_median"] = statistics.median(utt_counts) if utt_counts else 0

    stats["taxonomy_all"] = dict(taxonomy_all.most_common())
    stats["taxonomy_discarded"] = dict(taxonomy_discarded.most_common())

    # Relational signal in discarded
    disc_relational = sum(
        v for k, v in taxonomy_discarded.items()
        if k not in NON_RELATIONAL
    )
    disc_noise = taxonomy_discarded.get("logistical_administrative", 0)
    disc_na = taxonomy_discarded.get("not_applicable", 0)
    stats["discarded_relational"] = disc_relational
    stats["discarded_noise"] = disc_noise
    stats["discarded_na"] = disc_na
    stats["relational_pct_of_discarded"] = (
        disc_relational / stats["total_discarded"] * 100
        if stats["total_discarded"] else 0
    )

    # Deep relational in discarded
    deep_in_discarded_total = sum(
        v for k, v in taxonomy_discarded.items()
        if k in DEEP_RELATIONAL
    )
    stats["deep_in_discarded"] = deep_in_discarded_total
    stats["deep_pct_of_discarded"] = (
        deep_in_discarded_total / stats["total_discarded"] * 100
        if stats["total_discarded"] else 0
    )

    # Deep relational per-transcript
    stats["deep_per_transcript_mean"] = statistics.mean(deep_per_transcript)
    stats["deep_per_transcript_median"] = statistics.median(deep_per_transcript)
    stats["transcripts_zero_deep"] = sum(1 for d in deep_per_transcript if d == 0)
    stats["transcripts_5plus_deep"] = sum(1 for d in deep_per_transcript if d >= 5)

    # Three-tier grouping
    deep_all = sum(v for k, v in taxonomy_all.items() if k in DEEP_RELATIONAL)
    surface_all = sum(v for k, v in taxonomy_all.items() if k in SURFACE_RELATIONAL)
    nonrel_all = sum(v for k, v in taxonomy_all.items() if k in NON_RELATIONAL)
    stats["tier_deep"] = deep_all
    stats["tier_surface"] = surface_all
    stats["tier_nonrel"] = nonrel_all

    return stats


def analyze_encounter_types(results):
    """ACI-BENCH encounter type analysis."""
    by_type = defaultdict(list)
    for r in results:
        name = r["_filename"]
        # Extract from filename: D2N001-virtassist -> virtassist
        parts = name.split("-")
        if len(parts) >= 2:
            etype = parts[-1].upper()
        else:
            etype = "UNKNOWN"
        by_type[etype].append(r)

    results_by_type = {}
    for etype, rs in sorted(by_type.items()):
        stats = analyze_dataset(f"aci-bench-{etype}", rs)
        stats["encounter_type"] = etype
        results_by_type[etype] = stats
    return results_by_type


def analyze_note_sections(results):
    """MTS-Dialog note section analysis."""
    by_section = defaultdict(list)
    for r in results:
        # Extract section from filename: e.g., "0588_GENHX" -> "GENHX"
        # Handle compound sections like "0008_FAM-SOCHX"
        name = r["_filename"]
        parts = name.split("_", 1)
        section = parts[1] if len(parts) == 2 else "UNKNOWN"
        # Normalize FAM-SOCHX -> FAM/SOCHX for display
        section = section.replace("-", "/")
        by_section[section].append(r)

    results_by_section = {}
    for section, rs in sorted(by_section.items()):
        stats = analyze_dataset(f"mts-dialog-{section}", rs)
        stats["section"] = section
        results_by_section[section] = stats
    return results_by_section


def print_section(title, content):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(content)


def main():
    all_stats = {}
    all_results = {}

    for dataset in DATASETS:
        results = load_results(dataset)
        stats = analyze_dataset(dataset, results)
        all_stats[dataset] = stats
        all_results[dataset] = results
        print(f"Loaded {dataset}: {stats['transcripts']} transcripts, {stats['total_utterances']} utterances")

    # Overall
    overall_utts = sum(s["total_utterances"] for s in all_stats.values())
    overall_retained = sum(s["total_retained"] for s in all_stats.values())
    overall_residual = sum(s["total_residual"] for s in all_stats.values())
    overall_partial = sum(s["total_partial"] for s in all_stats.values())
    overall_discarded = overall_residual + overall_partial
    overall_transcripts = sum(s["transcripts"] for s in all_stats.values())

    # === SECTION 1: EMPIRICAL RESIDUAL VOLUME ===
    out = ""
    out += f"\nOverall: {overall_transcripts} transcripts, {overall_utts:,} utterances\n"
    out += f"  Retained: {overall_retained:,} ({overall_retained/overall_utts*100:.1f}%)\n"
    out += f"  Residual: {overall_residual:,} ({overall_residual/overall_utts*100:.1f}%)\n"
    out += f"  Partial:  {overall_partial:,} ({overall_partial/overall_utts*100:.1f}%)\n"
    out += f"  Discarded:{overall_discarded:,} ({overall_discarded/overall_utts*100:.1f}%)\n"
    out += f"\nPer-dataset:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        out += f"  {ds}: {s['transcripts']} transcripts, {s['total_utterances']:,} utts, "
        out += f"retained={s['retained_pct']:.1f}%, residual={s['residual_pct']:.1f}%, "
        out += f"partial={s['partial_pct']:.1f}%, discarded={s['discarded_pct']:.1f}%\n"

    out += f"\nPer-transcript distribution:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        out += f"  {ds}: mean={s['discard_mean']:.1f}%, median={s['discard_median']:.1f}%, "
        out += f"min={s['discard_min']:.1f}%, max={s['discard_max']:.1f}%, "
        out += f"SD={s['discard_sd']:.1f}%, mean_utts={s['utt_mean']:.1f}\n"

    # Overall per-transcript
    all_discard_pcts = []
    for ds in DATASETS:
        for t in all_stats[ds]["per_transcript"]:
            if t["utterances"] > 0:
                all_discard_pcts.append(t["discard_pct"])
    out += f"\n  Overall per-transcript: mean={statistics.mean(all_discard_pcts):.1f}%, "
    out += f"median={statistics.median(all_discard_pcts):.1f}%, "
    out += f"SD={statistics.stdev(all_discard_pcts):.1f}%\n"
    print_section("SECTION 1: EMPIRICAL RESIDUAL VOLUME", out)

    # === SECTION 2: TAXONOMY DISTRIBUTION ===
    out = ""
    overall_taxonomy = Counter()
    for s in all_stats.values():
        overall_taxonomy.update(s["taxonomy_all"])

    out += f"\nOverall taxonomy ({sum(overall_taxonomy.values()):,} classified):\n"
    for cat, count in overall_taxonomy.most_common():
        tier = classify_taxonomy(cat)
        out += f"  {cat:30s} {count:6d}  ({count/overall_utts*100:.1f}%)  [{tier}]\n"

    # Three-tier
    deep = sum(v for k, v in overall_taxonomy.items() if k in DEEP_RELATIONAL)
    surface = sum(v for k, v in overall_taxonomy.items() if k in SURFACE_RELATIONAL)
    nonrel = sum(v for k, v in overall_taxonomy.items() if k in NON_RELATIONAL)
    out += f"\nThree-tier grouping:\n"
    out += f"  Deep relational:    {deep:6d} ({deep/overall_utts*100:.1f}%)\n"
    out += f"  Surface relational: {surface:6d} ({surface/overall_utts*100:.1f}%)\n"
    out += f"  Non-relational:     {nonrel:6d} ({nonrel/overall_utts*100:.1f}%)\n"

    # Per-dataset taxonomy top category
    out += f"\nPer-dataset interaction_dynamics %:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        id_count = s["taxonomy_all"].get("interaction_dynamics", 0)
        out += f"  {ds}: {id_count/s['total_utterances']*100:.1f}%\n"
    print_section("SECTION 2: TAXONOMY DISTRIBUTION", out)

    # === SECTION 3: RELATIONAL SIGNAL ===
    out = ""
    overall_disc_relational = sum(s["discarded_relational"] for s in all_stats.values())
    overall_disc_noise = sum(s["discarded_noise"] for s in all_stats.values())

    out += f"\nRelational signal in discarded:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        out += f"  {ds}: discarded={s['total_discarded']:,}, relational={s['discarded_relational']:,}, "
        out += f"noise={s['discarded_noise']}, relational%={s['relational_pct_of_discarded']:.1f}%\n"
    out += f"  Overall: discarded={overall_discarded:,}, relational={overall_disc_relational:,}, "
    out += f"noise={overall_disc_noise}, relational%={overall_disc_relational/overall_discarded*100:.1f}%\n"

    out += f"\nDeep relational in discarded:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        out += f"  {ds}: deep_in_discarded={s['deep_in_discarded']}, "
        out += f"deep%={s['deep_pct_of_discarded']:.1f}%\n"

    out += f"\nDeep relational per-transcript:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        out += f"  {ds}: zero={s['transcripts_zero_deep']}/{s['transcripts']}, "
        out += f"≥5={s['transcripts_5plus_deep']}/{s['transcripts']}, "
        out += f"mean={s['deep_per_transcript_mean']:.1f}, median={s['deep_per_transcript_median']:.0f}\n"
    print_section("SECTION 3: RELATIONAL SIGNAL", out)

    # === SECTION 4: ENCOUNTER TYPES (ACI-BENCH) ===
    enc_stats = analyze_encounter_types(all_results["aci-bench"])
    out = ""
    for etype, s in sorted(enc_stats.items()):
        out += f"\n  {etype}: n={s['transcripts']}, discard={s['discarded_pct']:.1f}%, "
        out += f"deep_in_disc={s['deep_pct_of_discarded']:.1f}%\n"
        # Top deep category
        deep_cats = {k: v for k, v in s["taxonomy_all"].items() if k in DEEP_RELATIONAL}
        if deep_cats:
            top = max(deep_cats, key=deep_cats.get)
            out += f"    Top deep: {top} ({deep_cats[top]})\n"
        sr = s["taxonomy_all"].get("social_rapport", 0)
        out += f"    Social rapport: {sr}\n"
    print_section("SECTION 4: ENCOUNTER TYPES", out)

    # === SECTION 5: NOTE SECTIONS (MTS-Dialog) ===
    sec_stats = analyze_note_sections(all_results["mts-dialog"])
    out = ""
    out += f"\n{'Section':20s} {'n':>4s} {'Disc%':>6s} {'DeepDisc%':>10s} {'TotalUtts':>10s}\n"
    out += "-" * 55 + "\n"
    for section, s in sorted(sec_stats.items(), key=lambda x: -x[1]["discarded_pct"]):
        out += f"  {section:18s} {s['transcripts']:4d} {s['discarded_pct']:6.1f}% {s['deep_pct_of_discarded']:9.1f}%  {s['total_utterances']:8d}\n"

    # Deep relational detail for key sections
    out += f"\nKey sections (n≥50) deep relational detail:\n"
    for section in ["CC", "FAM/SOCHX", "FAMHX", "SOCHX", "PASTMEDICALHX", "GENHX", "ROS"]:
        # Try exact and variants
        for key in [section, section.replace("/", ""), section.replace("/SOCHX", "SOCHX")]:
            if key in sec_stats:
                s = sec_stats[key]
                if s["transcripts"] >= 10:
                    deep_disc = {k: v for k, v in s["taxonomy_discarded"].items() if k in DEEP_RELATIONAL}
                    top_deep = max(deep_disc, key=deep_disc.get) if deep_disc else "N/A"
                    top_count = deep_disc.get(top_deep, 0)
                    out += f"  {key:18s} n={s['transcripts']:4d}, utts={s['total_utterances']:5d}, "
                    out += f"deep_disc={s['deep_in_discarded']:4d} ({s['deep_pct_of_discarded']:.1f}%), "
                    out += f"top_deep={top_deep} ({top_count})\n"
                break

    # Also check FAMSOCHX
    for key in sec_stats:
        if "FAM" in key or "SOC" in key:
            s = sec_stats[key]
            out += f"  Found section: {key} (n={s['transcripts']})\n"

    print_section("SECTION 5: NOTE SECTIONS", out)

    # === SECTION 6: CROSS-DATASET ===
    out = ""
    out += f"\nPer-dataset interaction_dynamics %:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        id_pct = s["taxonomy_all"].get("interaction_dynamics", 0) / s["total_utterances"] * 100
        out += f"  {ds}: {id_pct:.1f}%\n"

    out += f"\nPer-dataset social_rapport %:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        sr = s["taxonomy_all"].get("social_rapport", 0)
        out += f"  {ds}: {sr} ({sr/s['total_utterances']*100:.1f}%)\n"

    out += f"\nPer-dataset logistical %:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        lg = s["taxonomy_all"].get("logistical_administrative", 0)
        out += f"  {ds}: {lg} ({lg/s['total_utterances']*100:.1f}%)\n"

    out += f"\nDeep relational per transcript:\n"
    for ds in DATASETS:
        s = all_stats[ds]
        out += f"  {ds}: mean={s['deep_per_transcript_mean']:.1f}\n"
    print_section("SECTION 6: CROSS-DATASET", out)

    # Save full stats as JSON for reference
    output = {
        "datasets": {},
        "overall": {
            "transcripts": overall_transcripts,
            "utterances": overall_utts,
            "retained": overall_retained,
            "residual": overall_residual,
            "partial": overall_partial,
            "discarded": overall_discarded,
            "retained_pct": round(overall_retained/overall_utts*100, 1),
            "residual_pct": round(overall_residual/overall_utts*100, 1),
            "partial_pct": round(overall_partial/overall_utts*100, 1),
            "discarded_pct": round(overall_discarded/overall_utts*100, 1),
            "per_transcript_discard_mean": round(statistics.mean(all_discard_pcts), 1),
            "per_transcript_discard_median": round(statistics.median(all_discard_pcts), 1),
            "per_transcript_discard_sd": round(statistics.stdev(all_discard_pcts), 1),
            "relational_pct_of_discarded": round(overall_disc_relational/overall_discarded*100, 1),
        },
        "taxonomy": dict(overall_taxonomy.most_common()),
    }
    for ds in DATASETS:
        s = all_stats[ds]
        output["datasets"][ds] = {
            "transcripts": s["transcripts"],
            "utterances": s["total_utterances"],
            "retained_pct": round(s["retained_pct"], 1),
            "residual_pct": round(s["residual_pct"], 1),
            "partial_pct": round(s["partial_pct"], 1),
            "discarded_pct": round(s["discarded_pct"], 1),
            "discard_mean": round(s["discard_mean"], 1),
            "discard_median": round(s["discard_median"], 1),
            "discard_min": round(s["discard_min"], 1),
            "discard_max": round(s["discard_max"], 1),
            "discard_sd": round(s["discard_sd"], 1),
            "utt_mean": round(s["utt_mean"], 1),
            "relational_pct_of_discarded": round(s["relational_pct_of_discarded"], 1),
            "deep_pct_of_discarded": round(s["deep_pct_of_discarded"], 1),
            "deep_per_transcript_mean": round(s["deep_per_transcript_mean"], 1),
            "transcripts_zero_deep": s["transcripts_zero_deep"],
            "transcripts_5plus_deep": s["transcripts_5plus_deep"],
            "taxonomy_all": s["taxonomy_all"],
            "taxonomy_discarded": s["taxonomy_discarded"],
        }

    with open("results/summary/full_analysis_stats.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n\nFull stats saved to results/summary/full_analysis_stats.json")


if __name__ == "__main__":
    main()
