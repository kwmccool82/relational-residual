#!/usr/bin/env python3
"""
Residual Alignment Pipeline — Phase 1, Step 1.1

Classifies each utterance in clinical transcripts as:
  RETAINED  — content appears in the clinical note
  RESIDUAL  — content does not appear in the clinical note
  PARTIAL   — clinical content retained but relational/emotional framing stripped

Uses `claude -p` (Claude Max subscription) instead of API calls.

Usage:
  python residual_alignment.py aci-bench                         # all ACI-BENCH
  python residual_alignment.py aci-bench --limit 5               # first 5
  python residual_alignment.py aci-bench --workers 4             # 4 parallel workers
  python residual_alignment.py mts-dialog --section FAM/SOCHX    # FAM/SOCHX only
  python residual_alignment.py primock57                          # all PriMock57
  python residual_alignment.py all --limit 10                     # 10 from each
  python residual_alignment.py summary                            # aggregate stats
  python residual_alignment.py aci-bench --dry-run                # preview without calling Claude
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
ACI_DIR = PROJECT_ROOT / "aci-bench" / "data" / "challenge_data_json"
MTS_CSV = PROJECT_ROOT / "MTS-Dialog" / "Main-Dataset" / "MTS-Dialog-TrainingSet.csv"
PRIMOCK_DIR = PROJECT_ROOT / "primock57"

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class Utterance:
    index: int
    speaker: str
    text: str


@dataclass
class TranscriptNotePair:
    id: str
    source: str          # aci-bench | mts-dialog | primock57
    transcript: str
    note: str
    utterances: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def result_path(self) -> Path:
        return RESULTS_DIR / self.source / f"{self.id}.json"

    def is_done(self) -> bool:
        return self.result_path().exists()


# ---------------------------------------------------------------------------
# Utterance splitting
# ---------------------------------------------------------------------------

def split_aci(transcript: str) -> list[Utterance]:
    """Split ACI-BENCH format: [doctor] text \\n [patient] text"""
    utterances = []
    pattern = re.compile(r'\[(doctor|patient)\]\s*', re.IGNORECASE)
    parts = pattern.split(transcript)
    # parts = ['', 'doctor', 'text...', 'patient', 'text...', ...]
    idx = 1
    i = 1
    while i < len(parts) - 1:
        speaker = parts[i].strip().capitalize()
        text = parts[i + 1].strip()
        if text:
            utterances.append(Utterance(index=idx, speaker=speaker, text=text))
            idx += 1
        i += 2
    return utterances


def split_mts(dialogue: str) -> list[Utterance]:
    """Split MTS-Dialog format: Doctor: text \\n Patient: text"""
    utterances = []
    pattern = re.compile(r'(Doctor|Patient)\s*:\s*', re.IGNORECASE)
    parts = pattern.split(dialogue)
    idx = 1
    i = 1
    while i < len(parts) - 1:
        speaker = parts[i].strip().capitalize()
        text = parts[i + 1].strip()
        if text:
            utterances.append(Utterance(index=idx, speaker=speaker, text=text))
            idx += 1
        i += 2
    return utterances


def parse_textgrid(path: Path) -> list[dict]:
    """Parse Praat TextGrid into list of {xmin, xmax, text, speaker}."""
    content = path.read_text()
    intervals = []
    speaker = "Doctor" if "_doctor." in path.name else "Patient"

    # Simple regex-based parser for interval tiers
    interval_pattern = re.compile(
        r'xmin\s*=\s*([\d.]+)\s*\n\s*xmax\s*=\s*([\d.]+)\s*\n\s*text\s*=\s*"(.*?)"',
        re.DOTALL
    )
    for m in interval_pattern.finditer(content):
        text = m.group(3).strip()
        if text and text not in ('', ' '):
            # Clean up TextGrid artifacts
            text = re.sub(r'<UNSURE>|</UNSURE>', '', text)
            text = re.sub(r'<UNIN/>', '[unintelligible]', text)
            text = text.strip()
            if text:
                intervals.append({
                    "xmin": float(m.group(1)),
                    "xmax": float(m.group(2)),
                    "text": text,
                    "speaker": speaker,
                })
    return intervals


def split_primock(doctor_path: Path, patient_path: Path) -> list[Utterance]:
    """Merge doctor + patient TextGrids into chronological utterances."""
    doctor_intervals = parse_textgrid(doctor_path)
    patient_intervals = parse_textgrid(patient_path)
    all_intervals = sorted(doctor_intervals + patient_intervals, key=lambda x: x["xmin"])

    utterances = []
    for idx, interval in enumerate(all_intervals, 1):
        utterances.append(Utterance(
            index=idx,
            speaker=interval["speaker"],
            text=interval["text"],
        ))
    return utterances


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_aci_bench(limit: Optional[int] = None) -> list[TranscriptNotePair]:
    """Load all ACI-BENCH splits."""
    pairs = []
    splits = [
        "train_full.json",
        "clinicalnlp_taskB_test1_full.json",
        "clinicalnlp_taskC_test2_full.json",
        "clef_taskC_test3_full.json",
    ]
    for split_file in splits:
        path = ACI_DIR / split_file
        if not path.exists():
            print(f"  warning: {path} not found, skipping", file=sys.stderr)
            continue
        with open(path) as f:
            data = json.load(f)
        split_name = split_file.replace("_full.json", "")
        for item in data["data"]:
            file_id = item.get("file", f"{split_name}_{len(pairs)}")
            pair = TranscriptNotePair(
                id=file_id,
                source="aci-bench",
                transcript=item["src"],
                note=item["tgt"],
                metadata={"split": split_name, "file": file_id},
            )
            pair.utterances = split_aci(pair.transcript)
            pairs.append(pair)

    if limit:
        pairs = pairs[:limit]
    return pairs


def load_mts_dialog(
    section_filter: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[TranscriptNotePair]:
    """Load MTS-Dialog training set."""
    pairs = []
    with open(MTS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            section = row["section_header"]
            if section_filter and section != section_filter:
                continue
            # Sanitize section name for filesystem (FAM/SOCHX → FAM-SOCHX)
            safe_section = section.replace("/", "-")
            row_id = f"{row['ID'].zfill(4)}_{safe_section}"
            pair = TranscriptNotePair(
                id=row_id,
                source="mts-dialog",
                transcript=row["dialogue"],
                note=row["section_text"],
                metadata={"section_header": section, "original_id": row["ID"]},
            )
            pair.utterances = split_mts(pair.transcript)
            pairs.append(pair)

    if limit:
        pairs = pairs[:limit]
    return pairs


def load_primock57(limit: Optional[int] = None) -> list[TranscriptNotePair]:
    """Load PriMock57 consultations."""
    pairs = []
    transcript_dir = PRIMOCK_DIR / "transcripts"
    notes_dir = PRIMOCK_DIR / "notes"

    doctor_files = sorted(transcript_dir.glob("*_doctor.TextGrid"))
    for doctor_path in doctor_files:
        patient_path = Path(str(doctor_path).replace("_doctor.", "_patient."))
        if not patient_path.exists():
            continue

        # Derive consultation ID: day1_consultation01
        consult_id = doctor_path.stem.replace("_doctor", "")
        note_path = notes_dir / f"{consult_id}.json"
        if not note_path.exists():
            continue

        with open(note_path) as f:
            note_data = json.load(f)

        # Build transcript text from merged utterances
        utterances = split_primock(doctor_path, patient_path)
        transcript_text = "\n".join(
            f"[{u.speaker.lower()}] {u.text}" for u in utterances
        )

        pair = TranscriptNotePair(
            id=consult_id,
            source="primock57",
            transcript=transcript_text,
            note=note_data.get("note", ""),
            utterances=utterances,
            metadata={
                "presenting_complaint": note_data.get("presenting_complaint", ""),
                "highlights": note_data.get("highlights", []),
            },
        )
        pairs.append(pair)

    if limit:
        pairs = pairs[:limit]
    return pairs


# ---------------------------------------------------------------------------
# Prompt & schema
# ---------------------------------------------------------------------------

ALIGNMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "alignments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "idx": {"type": "integer"},
                    "speaker": {"type": "string"},
                    "text": {"type": "string"},
                    "classification": {
                        "type": "string",
                        "enum": ["RETAINED", "RESIDUAL", "PARTIAL"],
                    },
                    "taxonomy_category": {
                        "type": "string",
                        "enum": [
                            "identity_life_context",
                            "emotional_expression",
                            "unresolved_concerns",
                            "people_relationships",
                            "coping_communication",
                            "life_disruption",
                            "interaction_dynamics",
                            "social_rapport",
                            "logistical_administrative",
                            "not_applicable",
                        ],
                    },
                    "note_match": {"type": "string"},
                    "residual_note": {"type": "string"},
                },
                "required": [
                    "idx",
                    "speaker",
                    "text",
                    "classification",
                    "taxonomy_category",
                ],
            },
        },
        "summary": {
            "type": "object",
            "properties": {
                "total": {"type": "integer"},
                "retained": {"type": "integer"},
                "residual": {"type": "integer"},
                "partial": {"type": "integer"},
            },
            "required": ["total", "retained", "residual", "partial"],
        },
    },
    "required": ["alignments", "summary"],
}


SYSTEM_PROMPT = textwrap.dedent("""\
    You are a clinical NLP researcher analyzing information content in
    doctor-patient conversations. Your task is to classify each utterance
    in a clinical transcript relative to its paired clinical note,
    identifying what was retained and what was discarded.

    You are precise, systematic, and conservative. When in doubt between
    RETAINED and PARTIAL, prefer PARTIAL. When in doubt between RESIDUAL
    and PARTIAL, consider whether any clinical fact from the utterance
    appears anywhere in the note.

    IMPORTANT: You must respond with ONLY a JSON object. No markdown,
    no explanation, no text before or after the JSON. Just the raw JSON
    object starting with { and ending with }.
""")


COMPACT_SYSTEM_PROMPT = textwrap.dedent("""\
    You are a clinical NLP researcher classifying utterances in clinical
    conversations. You are precise, systematic, and conservative.

    Respond with ONLY the classification lines. No JSON, no markdown,
    no explanation, no headers, no blank lines. One line per utterance
    in this exact pipe-delimited format:
    IDX|CLASSIFICATION|CATEGORY
""")


def build_prompt(pair: TranscriptNotePair) -> str:
    """Construct the classification prompt for one transcript-note pair."""

    # Format numbered utterances
    utt_lines = []
    for u in pair.utterances:
        utt_lines.append(f"  [{u.index}] {u.speaker}: {u.text}")
    utterance_block = "\n".join(utt_lines)

    prompt = textwrap.dedent(f"""\
        ## Task

        Below is a clinical conversation transcript (pre-split into numbered
        utterances) and its corresponding clinical note. For each utterance,
        classify it as:

        - **RETAINED**: Content from this utterance appears in the clinical
          note — diagnosis, symptoms, medications, exam findings, treatment
          plan, or other clinically documented content.
        - **RESIDUAL**: No content from this utterance appears in the
          clinical note. It was entirely discarded by the documentation
          process.
        - **PARTIAL**: Some clinical content was retained in the note, but
          relational, emotional, or personal framing was stripped away.
          Example: "I know the CA-125 went up and I just... I can't do
          another round of this" — the lab value is retained, the emotional
          expression is not.

        For each utterance, also assign a taxonomy category:

        - **identity_life_context**: Who the patient is beyond the medical
          presentation — background, occupation, cultural context, daily life
        - **emotional_expression**: Feelings expressed directly or through
          tone, word choice, framing
        - **unresolved_concerns**: Questions not answered, topics raised but
          not addressed, doorknob moments
        - **people_relationships**: Family, caregivers, relationships that
          shape the patient's experience
        - **coping_communication**: How the patient manages difficulty or
          communicates under stress
        - **life_disruption**: Impact of health on daily life in personal
          rather than clinical terms
        - **interaction_dynamics**: How the conversation itself unfolds —
          turn-taking, rapport, topic shifts
        - **social_rapport**: Small talk, pleasantries, humor that builds
          the relationship
        - **logistical_administrative**: Scheduling, technical issues,
          administrative exchange
        - **not_applicable**: For RETAINED utterances with no relational
          content

        For RETAINED and PARTIAL utterances, include `note_match` — the
        specific note text this utterance maps to (quote or close
        paraphrase from the note).

        For RESIDUAL and PARTIAL utterances, include `residual_note` — a
        brief description of what relational or personal content was
        discarded.

        ## Transcript ({len(pair.utterances)} utterances)

        {utterance_block}

        ## Clinical Note

        {pair.note}

        ## Instructions

        Classify every utterance. Return all {len(pair.utterances)}
        utterances in the alignments array, in order. The summary counts
        must match the classifications.

        RESPOND WITH ONLY THE JSON OBJECT BELOW. NO OTHER TEXT.

        Required JSON structure:
        {{
          "alignments": [
            {{
              "idx": 1,
              "speaker": "Doctor",
              "text": "utterance text",
              "classification": "RETAINED|RESIDUAL|PARTIAL",
              "taxonomy_category": "category_name",
              "note_match": "matching note text or empty string",
              "residual_note": "description of discarded content or empty string"
            }}
          ],
          "summary": {{
            "total": {len(pair.utterances)},
            "retained": 0,
            "residual": 0,
            "partial": 0
          }}
        }}
    """)
    return prompt


def build_compact_prompt(pair: TranscriptNotePair) -> str:
    """Construct the compact classification prompt — line format output."""

    utt_lines = []
    for u in pair.utterances:
        utt_lines.append(f"  [{u.index}] {u.speaker}: {u.text}")
    utterance_block = "\n".join(utt_lines)

    prompt = textwrap.dedent(f"""\
        ## Task

        Below is a clinical conversation transcript (pre-split into numbered
        utterances) and its corresponding clinical note. For each utterance,
        classify it and assign a taxonomy category.

        Classifications:
        - RETAINED: Content from this utterance appears in the clinical
          note — diagnosis, symptoms, medications, exam findings, treatment
          plan, or other clinically documented content.
        - RESIDUAL: No content from this utterance appears in the clinical
          note. It was entirely discarded by the documentation process.
        - PARTIAL: Some clinical content was retained in the note, but
          relational, emotional, or personal framing was stripped away.
          Example: "I know the CA-125 went up and I just... I can't do
          another round of this" — the lab value is retained, the emotional
          expression is not.

        When in doubt between RETAINED and PARTIAL, prefer PARTIAL.
        When in doubt between RESIDUAL and PARTIAL, consider whether any
        clinical fact from the utterance appears anywhere in the note.

        Taxonomy categories:
        - identity_life_context: Who the patient is beyond the medical
          presentation — background, occupation, cultural context, daily life
        - emotional_expression: Feelings expressed directly or through
          tone, word choice, framing
        - unresolved_concerns: Questions not answered, topics raised but
          not addressed, doorknob moments
        - people_relationships: Family, caregivers, relationships that
          shape the patient's experience
        - coping_communication: How the patient manages difficulty or
          communicates under stress
        - life_disruption: Impact of health on daily life in personal
          rather than clinical terms
        - interaction_dynamics: How the conversation itself unfolds —
          turn-taking, rapport, topic shifts
        - social_rapport: Small talk, pleasantries, humor that builds
          the relationship
        - logistical_administrative: Scheduling, technical issues,
          administrative exchange
        - not_applicable: For RETAINED utterances with no relational
          content

        ## Transcript ({len(pair.utterances)} utterances)

        {utterance_block}

        ## Clinical Note

        {pair.note}

        ## Output

        Exactly {len(pair.utterances)} lines, one per utterance, in this
        pipe-delimited format:

        IDX|CLASSIFICATION|CATEGORY

        Example:
        1|RETAINED|not_applicable
        2|RESIDUAL|social_rapport
        3|PARTIAL|emotional_expression

        Output ONLY the lines. No headers, no explanation, no JSON, no
        blank lines. Start with utterance 1.
    """)
    return prompt


VALID_CLASSIFICATIONS = {"RETAINED", "RESIDUAL", "PARTIAL"}
VALID_CATEGORIES = {
    "identity_life_context",
    "emotional_expression",
    "unresolved_concerns",
    "people_relationships",
    "coping_communication",
    "life_disruption",
    "interaction_dynamics",
    "social_rapport",
    "logistical_administrative",
    "not_applicable",
}


def parse_compact_response(
    response_text: str,
    pair: TranscriptNotePair,
) -> dict:
    """Parse compact pipe-delimited response into standard alignment dict."""

    # Build index → utterance lookup
    utt_lookup = {u.index: u for u in pair.utterances}

    lines = [
        l.strip()
        for l in response_text.strip().split("\n")
        if l.strip() and "|" in l
    ]

    alignments = []
    counts = {"retained": 0, "residual": 0, "partial": 0}
    parse_errors = []

    for line in lines:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            parse_errors.append(f"Bad field count: {line}")
            continue

        # Parse index
        try:
            idx = int(parts[0])
        except ValueError:
            parse_errors.append(f"Bad index: {line}")
            continue

        # Parse classification
        cls = parts[1].upper()
        if cls not in VALID_CLASSIFICATIONS:
            parse_errors.append(f"Bad classification: {line}")
            continue

        # Parse category
        cat = parts[2].lower().strip()
        if cat not in VALID_CATEGORIES:
            # Try normalizing
            cat = cat.replace(" ", "_").replace("-", "_")
            if cat not in VALID_CATEGORIES:
                parse_errors.append(f"Bad category '{parts[2]}': {line}")
                cat = "not_applicable"

        # Recover speaker/text from source utterances
        utt = utt_lookup.get(idx)
        speaker = utt.speaker if utt else ""
        text = utt.text if utt else ""

        alignments.append({
            "idx": idx,
            "speaker": speaker,
            "text": text,
            "classification": cls,
            "taxonomy_category": cat,
            "note_match": "",
            "residual_note": "",
        })

        counts[cls.lower()] += 1

    result = {
        "alignments": alignments,
        "summary": {
            "total": len(pair.utterances),
            "retained": counts["retained"],
            "residual": counts["residual"],
            "partial": counts["partial"],
        },
    }

    if parse_errors:
        result["_parse_errors"] = parse_errors

    return result


# ---------------------------------------------------------------------------
# Claude CLI interface
# ---------------------------------------------------------------------------

def extract_json(text: str) -> dict:
    """
    Extract a JSON object from text that may contain markdown fences
    or surrounding prose.
    """
    text = text.strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    if "```" in text:
        # Find content between first ``` and last ```
        lines = text.split("\n")
        in_block = False
        json_lines = []
        for line in lines:
            if line.strip().startswith("```") and not in_block:
                in_block = True
                continue
            elif line.strip() == "```" and in_block:
                in_block = False
                continue
            elif in_block:
                json_lines.append(line)
        if json_lines:
            try:
                return json.loads("\n".join(json_lines))
            except json.JSONDecodeError:
                pass

    # Find the outermost { ... } in the text
    start = text.find("{")
    if start != -1:
        # Find matching closing brace
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break

    raise json.JSONDecodeError("No valid JSON found in response", text, 0)


def call_claude(
    prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    parse_json: bool = True,
    retries: int = 2,
    timeout: int = 600,
) -> dict:
    """
    Call claude -p for alignment output.

    If parse_json=True (default), parses the model response as JSON.
    If parse_json=False (compact mode), returns raw response text in
    {"_response_text": ..., "_meta": ...}.
    """
    cmd = [
        "claude",
        "-p",
        "--output-format", "json",
        "--no-session-persistence",
        "--system-prompt", system_prompt,
        "--model", "claude-sonnet-4-6",
    ]

    for attempt in range(retries + 1):
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                input=prompt,
            )

            if result.returncode != 0:
                print(f"  claude CLI error (attempt {attempt + 1}):", file=sys.stderr)
                print(f"  stderr: {result.stderr[:500]}", file=sys.stderr)
                if attempt < retries:
                    time.sleep(10)
                    continue
                raise RuntimeError(f"claude CLI failed after {retries + 1} attempts")

            # Parse the outer JSON wrapper from --output-format json
            outer = json.loads(result.stdout)

            # The result field contains the actual response
            response_text = outer.get("result", "")

            # Build metadata dict
            meta = {
                "duration_ms": outer.get("duration_ms"),
                "total_cost_usd": outer.get("total_cost_usd"),
                "usage": outer.get("usage"),
                "model": list(outer.get("modelUsage", {}).keys()),
            }

            if parse_json:
                # Extract JSON from the response (verbose mode)
                alignment_data = extract_json(response_text)
                alignment_data["_meta"] = meta
                return alignment_data
            else:
                # Return raw text for compact mode parsing
                return {"_response_text": response_text, "_meta": meta}

        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt + 1}): {e}", file=sys.stderr)
            # Show what we got
            try:
                outer = json.loads(result.stdout)
                resp = outer.get("result", "")
                print(f"  Response preview: {resp[:300]}", file=sys.stderr)
            except Exception:
                print(f"  Raw stdout: {result.stdout[:300]}", file=sys.stderr)
            if attempt < retries:
                time.sleep(15)
                continue
            raise

        except subprocess.TimeoutExpired:
            print(f"  Timeout (attempt {attempt + 1})", file=sys.stderr)
            if attempt < retries:
                time.sleep(10)
                continue
            raise


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def process_pair(
    pair: TranscriptNotePair,
    dry_run: bool = False,
    compact: bool = False,
    output_dir: Optional[Path] = None,
) -> Optional[dict]:
    """Process one transcript-note pair through the alignment pipeline."""

    # Determine output path
    if output_dir:
        out_path = output_dir / pair.source / f"{pair.id}.json"
    else:
        out_path = pair.result_path()

    if not output_dir and pair.is_done():
        return None  # already processed
    if output_dir and out_path.exists():
        return None  # already processed in this output dir

    if not pair.utterances:
        print(f"  skipping {pair.id}: no utterances parsed", file=sys.stderr)
        return None

    if compact:
        prompt = build_compact_prompt(pair)
    else:
        prompt = build_prompt(pair)

    if dry_run:
        mode = "compact" if compact else "verbose"
        print(f"\n{'='*60}")
        print(f"  ID: {pair.id}  Source: {pair.source}  Mode: {mode}")
        print(f"  Utterances: {len(pair.utterances)}")
        print(f"  Transcript chars: {len(pair.transcript)}")
        print(f"  Note chars: {len(pair.note)}")
        print(f"  Prompt chars: {len(prompt)}")
        return None

    if compact:
        raw = call_claude(
            prompt,
            system_prompt=COMPACT_SYSTEM_PROMPT,
            parse_json=False,
        )
        result = parse_compact_response(raw["_response_text"], pair)
        result["_meta"] = raw["_meta"]
        result["_compact"] = True
    else:
        result = call_claude(prompt)

    # Enrich with source metadata
    result["_source"] = {
        "id": pair.id,
        "dataset": pair.source,
        "utterance_count": len(pair.utterances),
        "transcript_chars": len(pair.transcript),
        "note_chars": len(pair.note),
        "metadata": pair.metadata,
    }

    # Validate alignment count
    expected = len(pair.utterances)
    got = len(result.get("alignments", []))
    if got != expected:
        result.setdefault("_warnings", []).append(
            f"Expected {expected} alignments, got {got}"
        )

    # Save result
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


# ---------------------------------------------------------------------------
# Summary / analysis
# ---------------------------------------------------------------------------

def generate_summary():
    """Aggregate results across all processed transcripts."""
    totals = {
        "datasets": {},
        "overall": {
            "transcripts": 0,
            "utterances": 0,
            "retained": 0,
            "residual": 0,
            "partial": 0,
        },
        "taxonomy": {},
        "warnings": [],
    }

    for dataset_dir in RESULTS_DIR.iterdir():
        if not dataset_dir.is_dir():
            continue
        dataset = dataset_dir.name
        if dataset in ("summary", "compact-validation", "primock57-verbose-backup"):
            continue

        ds_stats = {
            "transcripts": 0,
            "utterances": 0,
            "retained": 0,
            "residual": 0,
            "partial": 0,
            "taxonomy": {},
        }

        for result_file in sorted(dataset_dir.glob("*.json")):
            with open(result_file) as f:
                result = json.load(f)

            summary = result.get("summary", {})
            ds_stats["transcripts"] += 1
            ds_stats["utterances"] += summary.get("total", 0)
            ds_stats["retained"] += summary.get("retained", 0)
            ds_stats["residual"] += summary.get("residual", 0)
            ds_stats["partial"] += summary.get("partial", 0)

            # Count taxonomy categories
            for a in result.get("alignments", []):
                cat = a.get("taxonomy_category", "unknown")
                ds_stats["taxonomy"][cat] = ds_stats["taxonomy"].get(cat, 0) + 1
                totals["taxonomy"][cat] = totals["taxonomy"].get(cat, 0) + 1

            if result.get("_warnings"):
                totals["warnings"].append({
                    "file": result_file.name,
                    "warnings": result["_warnings"],
                })

        totals["datasets"][dataset] = ds_stats
        totals["overall"]["transcripts"] += ds_stats["transcripts"]
        totals["overall"]["utterances"] += ds_stats["utterances"]
        totals["overall"]["retained"] += ds_stats["retained"]
        totals["overall"]["residual"] += ds_stats["residual"]
        totals["overall"]["partial"] += ds_stats["partial"]

    # Compute percentages
    total_utt = totals["overall"]["utterances"]
    if total_utt > 0:
        totals["overall"]["retained_pct"] = round(
            100 * totals["overall"]["retained"] / total_utt, 1
        )
        totals["overall"]["residual_pct"] = round(
            100 * totals["overall"]["residual"] / total_utt, 1
        )
        totals["overall"]["partial_pct"] = round(
            100 * totals["overall"]["partial"] / total_utt, 1
        )
        totals["overall"]["discarded_pct"] = round(
            100
            * (totals["overall"]["residual"] + totals["overall"]["partial"])
            / total_utt,
            1,
        )

    for ds_stats in totals["datasets"].values():
        ds_total = ds_stats["utterances"]
        if ds_total > 0:
            ds_stats["retained_pct"] = round(100 * ds_stats["retained"] / ds_total, 1)
            ds_stats["residual_pct"] = round(100 * ds_stats["residual"] / ds_total, 1)
            ds_stats["partial_pct"] = round(100 * ds_stats["partial"] / ds_total, 1)
            ds_stats["discarded_pct"] = round(
                100 * (ds_stats["residual"] + ds_stats["partial"]) / ds_total, 1
            )

    # Relational vs noise in residual
    relational_cats = {
        "identity_life_context",
        "emotional_expression",
        "unresolved_concerns",
        "people_relationships",
        "coping_communication",
        "life_disruption",
        "interaction_dynamics",
        "social_rapport",
    }
    noise_cats = {"logistical_administrative"}

    relational_count = sum(
        totals["taxonomy"].get(c, 0) for c in relational_cats
    )
    noise_count = sum(totals["taxonomy"].get(c, 0) for c in noise_cats)
    na_count = totals["taxonomy"].get("not_applicable", 0)

    totals["relational_analysis"] = {
        "relational_utterances": relational_count,
        "noise_utterances": noise_count,
        "not_applicable": na_count,
        "relational_pct_of_residual": (
            round(
                100 * relational_count / (relational_count + noise_count), 1
            )
            if (relational_count + noise_count) > 0
            else 0
        ),
    }

    # Save summary
    summary_dir = RESULTS_DIR / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "alignment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(totals, f, indent=2)

    # Print
    print("\n" + "=" * 60)
    print("RESIDUAL ALIGNMENT SUMMARY")
    print("=" * 60)

    o = totals["overall"]
    print(f"\nTotal transcripts processed: {o['transcripts']}")
    print(f"Total utterances classified: {o['utterances']}")
    if total_utt > 0:
        print(f"\n  RETAINED:  {o['retained']:>5}  ({o['retained_pct']}%)")
        print(f"  RESIDUAL:  {o['residual']:>5}  ({o['residual_pct']}%)")
        print(f"  PARTIAL:   {o['partial']:>5}  ({o['partial_pct']}%)")
        print(f"  ─────────────────────────")
        print(f"  Discarded: {o['residual'] + o['partial']:>5}  ({o['discarded_pct']}%)")

    ra = totals["relational_analysis"]
    if ra["relational_utterances"] + ra["noise_utterances"] > 0:
        print(f"\nRelational content in residual:")
        print(f"  Relational:    {ra['relational_utterances']}")
        print(f"  Noise:         {ra['noise_utterances']}")
        print(
            f"  Relational %:  {ra['relational_pct_of_residual']}%"
            " of discarded content contains relational signal"
        )

    print(f"\nTaxonomy distribution:")
    for cat, count in sorted(
        totals["taxonomy"].items(), key=lambda x: -x[1]
    ):
        print(f"  {cat:<30} {count:>5}")

    for ds_name, ds_stats in totals["datasets"].items():
        print(f"\n--- {ds_name} ---")
        print(f"  Transcripts: {ds_stats['transcripts']}")
        if ds_stats["utterances"] > 0:
            print(f"  Utterances:  {ds_stats['utterances']}")
            print(f"  Retained:    {ds_stats['retained_pct']}%")
            print(f"  Residual:    {ds_stats['residual_pct']}%")
            print(f"  Partial:     {ds_stats['partial_pct']}%")

    if totals["warnings"]:
        print(f"\nWarnings ({len(totals['warnings'])}):")
        for w in totals["warnings"][:10]:
            print(f"  {w['file']}: {w['warnings']}")

    print(f"\nFull summary: {summary_path}")
    return totals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Residual Alignment Pipeline — Phase 1, Step 1.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Datasets:
              aci-bench     ACI-BENCH (187 encounters, transcripts + full notes)
              mts-dialog    MTS-Dialog (1,201 dialogue-note snippet pairs)
              primock57     PriMock57 (57 mock consultations, TextGrid + notes)
              all           All datasets
              summary       Aggregate results and print statistics
        """),
    )
    parser.add_argument(
        "dataset",
        choices=["aci-bench", "mts-dialog", "primock57", "all", "summary"],
        help="Dataset to process, or 'summary' for stats",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max transcript-note pairs to process",
    )
    parser.add_argument(
        "--section",
        type=str,
        default=None,
        help="MTS-Dialog section filter (e.g. FAM/SOCHX, GENHX)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers (default: 1, try 3-5 with Claude Max)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds between calls per worker (default: 2)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use compact output mode (line format, ~8 tok/utt instead of ~300)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override results directory (e.g. for compact validation)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be processed without calling Claude",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Reprocess even if result file already exists",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None

    if args.dataset == "summary":
        generate_summary()
        return

    # Load datasets
    pairs = []
    if args.dataset in ("aci-bench", "all"):
        print("Loading ACI-BENCH...")
        limit = args.limit if args.dataset == "aci-bench" else args.limit
        pairs.extend(load_aci_bench(limit=limit))
        print(f"  Loaded {len(pairs)} encounters")

    if args.dataset in ("mts-dialog", "all"):
        print("Loading MTS-Dialog...")
        limit = args.limit if args.dataset == "mts-dialog" else args.limit
        mts = load_mts_dialog(section_filter=args.section, limit=limit)
        pairs.extend(mts)
        print(f"  Loaded {len(mts)} dialogue-note pairs")
        if args.section:
            print(f"  Filtered to section: {args.section}")

    if args.dataset in ("primock57", "all"):
        print("Loading PriMock57...")
        limit = args.limit if args.dataset == "primock57" else args.limit
        pm = load_primock57(limit=limit)
        pairs.extend(pm)
        print(f"  Loaded {len(pm)} consultations")

    # Filter already-done unless --reprocess
    if not args.reprocess:
        def _is_done(p):
            if output_dir:
                return (output_dir / p.source / f"{p.id}.json").exists()
            return p.is_done()
        remaining = [p for p in pairs if not _is_done(p)]
        skipped = len(pairs) - len(remaining)
        if skipped > 0:
            print(f"\nSkipping {skipped} already-processed (use --reprocess to redo)")
        pairs = remaining

    if not pairs:
        print("\nNothing to process.")
        if not args.dry_run:
            print("Run with 'summary' to see results.")
        return

    workers = max(1, args.workers)
    mode_label = " (compact mode)" if args.compact else ""
    print(f"\nWill process {len(pairs)} transcript-note pairs{mode_label}")
    if output_dir:
        print(f"Output directory: {output_dir}")
    if workers > 1:
        print(f"Using {workers} parallel workers")
    if args.dry_run:
        print("(DRY RUN — no Claude calls)")

    # --- Dry run: sequential preview ---
    if args.dry_run:
        for i, pair in enumerate(pairs):
            process_pair(pair, dry_run=True, compact=args.compact,
                         output_dir=output_dir)
        return

    # --- Sequential (workers=1): simple loop with progress ---
    if workers == 1:
        processed = 0
        errors = 0
        for i, pair in enumerate(pairs):
            prefix = f"[{i + 1}/{len(pairs)}]"
            print(
                f"\n{prefix} {pair.source}/{pair.id}"
                f"  ({len(pair.utterances)} utterances,"
                f" {len(pair.transcript)} chars)"
            )
            try:
                result = process_pair(
                    pair,
                    compact=args.compact,
                    output_dir=output_dir,
                )
                if result is not None:
                    s = result.get("summary", {})
                    meta = result.get("_meta", {})
                    duration = meta.get("duration_ms", 0)
                    print(
                        f"  → R:{s.get('retained',0)}"
                        f" / S:{s.get('residual',0)}"
                        f" / P:{s.get('partial',0)}"
                        f"  ({duration/1000:.1f}s)"
                    )
                    if result.get("_warnings"):
                        for w in result["_warnings"]:
                            print(f"  ⚠ {w}")
                    if result.get("_parse_errors"):
                        print(f"  ⚠ {len(result['_parse_errors'])} parse errors")
                    processed += 1
            except Exception as e:
                print(f"  ✗ Error: {e}", file=sys.stderr)
                errors += 1
            if i < len(pairs) - 1 and args.delay > 0:
                time.sleep(args.delay)

    # --- Parallel (workers>1): thread pool ---
    else:
        processed = 0
        errors = 0
        print_lock = threading.Lock()
        start_time = time.time()

        def worker_fn(idx_pair):
            """Process one pair, return (index, pair_id, result_or_error)."""
            idx, pair = idx_pair
            # Per-worker stagger to avoid thundering herd
            if args.delay > 0:
                time.sleep(args.delay * (idx % workers))
            try:
                result = process_pair(
                    pair,
                    compact=args.compact,
                    output_dir=output_dir,
                )
                return (idx, pair, result, None)
            except Exception as e:
                return (idx, pair, None, e)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(worker_fn, (i, pair)): i
                for i, pair in enumerate(pairs)
            }
            for future in as_completed(futures):
                idx, pair, result, error = future.result()
                with print_lock:
                    prefix = f"[{processed + errors + 1}/{len(pairs)}]"
                    if error:
                        print(
                            f"{prefix} ✗ {pair.source}/{pair.id}: {error}",
                            file=sys.stderr,
                        )
                        errors += 1
                    elif result is not None:
                        s = result.get("summary", {})
                        meta = result.get("_meta", {})
                        duration = meta.get("duration_ms", 0)
                        print(
                            f"{prefix} ✓ {pair.source}/{pair.id}"
                            f"  R:{s.get('retained',0)}"
                            f" S:{s.get('residual',0)}"
                            f" P:{s.get('partial',0)}"
                            f"  ({duration/1000:.1f}s)"
                        )
                        if result.get("_warnings"):
                            for w in result["_warnings"]:
                                print(f"       ⚠ {w}")
                        processed += 1
                    else:
                        # Skipped (already done or no utterances)
                        pass

        elapsed = time.time() - start_time
        per_item = elapsed / max(processed, 1)
        print(f"\nElapsed: {elapsed:.0f}s ({per_item:.1f}s per transcript effective)")

    print(f"\n{'='*60}")
    print(f"Done. Processed: {processed}, Errors: {errors}")
    print(f"Results in: {RESULTS_DIR}")
    print(f"Run 'python {__file__} summary' for aggregate statistics.")


if __name__ == "__main__":
    main()
