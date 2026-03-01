# The Relational Residual

**Characterizing What Clinical Note Generation Discards from Doctor-Patient Conversations**

This repository contains the code, data, and results for the paper:

> *The Relational Residual: Characterizing What Clinical Note Generation
> Discards from Doctor-Patient Conversations*

## Key Finding

Clinical note generation discards **73.4%** of conversation content.
**94.2%** of that discarded content is relational — emotional
expression, coping patterns, identity context, relationship information,
and conversational dynamics. Deep relational content appears in **100%**
of full-length transcripts across two independent datasets.

## Repository Structure

```
├── paper/
│   └── draft.md                        # Paper manuscript
│
├── scripts/
│   ├── residual_alignment.py           # Classification pipeline
│   ├── compute_analysis_stats.py       # Analysis computation from results
│   └── validate_compact.py             # Compact vs verbose format validation
│
├── results/
│   ├── aci-bench/                      # 187 ACI-BENCH classification results
│   ├── mts-dialog/                     # 1,200 MTS-Dialog classification results
│   ├── primock57/                      # 57 PriMock57 classification results
│   ├── compact-validation/             # 10 format validation results
│   └── summary/
│       ├── alignment_summary.json      # Aggregate classification counts
│       └── full_analysis_stats.json    # All computed statistics
│
├── annotation/
│   ├── annotation_instrument.csv       # 215 utterances for IAR study
│   ├── annotation_instructions.md      # Annotator guidelines
│   └── taxonomy.md                     # Full taxonomy definitions
│
└── data/
    └── README.md                       # How to obtain source datasets
```

## Reproducing Results

### Prerequisites

- Python 3.10+
- Access to Claude Sonnet 4 via the `claude` CLI (Anthropic Claude Code
  or Claude Max subscription)
- Source datasets (see `data/README.md`)

### Step 1: Obtain Source Datasets

The source clinical dialogue datasets are publicly available but must
be downloaded separately:

- **ACI-BENCH**: https://doi.org/10.6084/m9.figshare.22494601
- **MTS-Dialog**: https://github.com/abachaa/MTS-Dialog
- **PriMock57**: https://github.com/babylonhealth/primock57

See `data/README.md` for expected directory structure.

### Step 2: Run Classification (optional — results included)

All 1,444 classification results are included in `results/`. To re-run:

```bash
# Classify all ACI-BENCH transcripts
python scripts/residual_alignment.py aci-bench

# Classify all MTS-Dialog transcripts
python scripts/residual_alignment.py mts-dialog

# Classify PriMock57 (uses compact mode for long transcripts)
python scripts/residual_alignment.py primock57 --compact

# Generate summary statistics
python scripts/residual_alignment.py summary
```

Classification uses `claude -p` (Claude CLI). Each transcript requires
one LLM call. Full corpus: ~2.5 hours, ~$50 in API costs (or included
with Claude Max subscription).

### Step 3: Compute Analysis Statistics

```bash
python scripts/compute_analysis_stats.py
```

Reads all individual result files and computes per-dataset, per-
transcript, and aggregate statistics. Output is written to
`results/summary/full_analysis_stats.json`.

### Step 4: Validate Format Consistency (optional)

```bash
python scripts/validate_compact.py
```

Compares compact vs. verbose classifications on 10 PriMock57 transcripts
processed in both modes. Results in `results/compact-validation/`.

## Result File Format

Each result file is a JSON object:

```json
{
  "alignments": [
    {
      "idx": 1,
      "speaker": "Doctor",
      "text": "Hello, how can I help you today?",
      "classification": "RESIDUAL",
      "taxonomy_category": "social_rapport",
      "note_match": "",
      "residual_note": "Opening greeting not documented"
    }
  ],
  "summary": { "total": 56, "retained": 12, "residual": 31, "partial": 13 },
  "_meta": { "model": ["claude-sonnet-4-6"], "duration_ms": 99596 },
  "_source": { "id": "D2N001-virtassist", "dataset": "aci-bench" }
}
```

**Note:** The `summary` counts are LLM self-reported and may not match
actual alignment labels (see Appendix A of the paper). All analyses use
actual alignment labels as ground truth.

## Taxonomy

| Category | Tier | Description |
|---|---|---|
| emotional_expression | Deep | Feelings expressed directly or through tone/framing |
| coping_communication | Deep | How the patient manages difficulty or communicates under stress |
| identity_life_context | Deep | Who the patient is beyond the medical presentation |
| life_disruption | Deep | Impact of health on daily life in personal terms |
| people_relationships | Deep | Family, caregivers, and relationships |
| unresolved_concerns | Deep | Questions not answered, doorknob moments |
| interaction_dynamics | Surface | Turn-taking, acknowledgments, topic shifts |
| social_rapport | Surface | Pleasantries, small talk, humor |
| logistical_administrative | Non-relational | Scheduling, technical issues |
| not_applicable | Non-relational | Clinical content without relational signal |

## Citation

```bibtex
@article{relational-residual-2026,
  title={The Relational Residual: Characterizing What Clinical Note 
         Generation Discards from Doctor-Patient Conversations},
  year={2026}
}
```

## License

Code: MIT License
Results data: CC BY 4.0
