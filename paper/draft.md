# The Relational Residual: Characterizing What Clinical Note Generation Discards from Doctor-Patient Conversations

> Draft v1 — 2026-02-28
> Target: JAMIA / npj Digital Medicine / ACL Clinical NLP Workshop

---

## Abstract

Ambient clinical intelligence systems generate clinical notes from
doctor-patient conversations by extracting clinically relevant content.
This process implicitly classifies the full dialogue into retained and
discarded content. We systematically characterize the discarded content
— the **relational residual** — across 1,444 transcripts from three
public datasets (ACI-BENCH, MTS-Dialog, PriMock57), classifying 28,037
utterances into retained, residual, and partial categories using a
10-category relational taxonomy.

We find that **73.4% of conversation content does not survive into the
clinical note**, substantially exceeding prior estimates of 66%. Of this
discarded content, **94.2% carries relational meaning** — emotional
expression, coping patterns, identity context, relationship
information, and conversational dynamics that support the
physician-patient relationship. Deep relational content (emotional
expression, coping, identity, life disruption, relationship context, and
unresolved concerns) appears in **100% of full-length transcripts**
across two independent datasets.

The relational residual is not noise. It is a systematic, structured
information loss produced by the conventions of clinical documentation.
We provide a taxonomy of what is lost, characterize variation by
encounter type and note section, and demonstrate cross-dataset
convergence of the core finding: clinical note generation discards the
relational substrate of medical encounters.

---

## 1. Introduction

When a physician sees a patient, the encounter generates two things: a
clinical note and a relationship. Modern ambient clinical intelligence
(ACI) systems automate the first — they listen to the conversation and
produce structured clinical documentation. But this process is
selective. The system must decide what belongs in the note and what does
not, making an implicit classification at every utterance: retain or
discard.

The retained content is well-studied. A growing body of work evaluates
the accuracy, completeness, and clinical utility of generated notes
(Yim et al., 2023; Krishna et al., 2021; Ben Abacha et al., 2023). The
discarded content has received almost no systematic attention.

This is surprising, because the discarded fraction is large. Alignment
annotations in the ACI-BENCH corpus show that approximately 34% of
transcript sentences are aligned to note content (Yim et al., 2023),
meaning roughly two-thirds of what is said in a clinical encounter does
not appear in the note. What is in that two-thirds?

The conventional assumption is that discarded content is conversational
noise — pleasantries, repetition, hedging, logistical exchange.
Clinical documentation norms (SOAP format, billing requirements,
institutional templates) define what belongs in the record, and
everything else is surplus. This assumption has not been tested
empirically.

We test it. We introduce the concept of the **relational residual** —
the complement of the clinical note within the full conversation — and
systematically characterize its content across three public clinical
dialogue datasets. We find that the relational residual is not noise. It
is a structured layer of information about who the patient is, what they
are carrying emotionally, how they communicate, what matters to them
beyond their medical presentation, and what remains unresolved after the
encounter.

This paper makes three contributions:

1. **Empirical characterization.** We classify 28,037 utterances across
   1,444 transcripts from three datasets and find that 73.4% of
   conversation content is discarded, with 94.2% of discarded content
   carrying relational meaning.

2. **Relational taxonomy.** We develop a 10-category taxonomy of
   discarded content types, distinguishing surface relational content
   (conversational dynamics, social rapport) from deep relational
   content (emotional expression, coping patterns, identity context,
   life disruption, relationship information, unresolved concerns).

3. **Cross-dataset convergence.** We demonstrate that the core findings
   — high discard rates, pervasive relational signal, dominance of
   emotional expression as the top deep relational category — hold
   across datasets with different formats, lengths, clinical contexts,
   and conversation types.

### 1.1 Relationship to Social Determinants of Health

Existing NLP work has examined social determinants of health (SDOH)
extraction from clinical text (Lybarger et al., 2022; Patra et al.,
2021; Guevara et al., 2024), focusing on factors that are clinically
predictive — housing, employment, substance use, food insecurity. The
relational residual overlaps with SDOH but serves a different purpose.
SDOH extraction stratifies clinical risk. The relational residual
supports physician-patient relationship continuity.

Much of what we identify — emotional expression, communication dynamics,
unresolved concerns, doorknob moments — has no SDOH category. A
patient's coping style, the way they frame their fear, the question they
asked but that was never fully answered — these are relational signals,
not risk factors. The relational residual is a superset of
conversational SDOH signals, but its primary frame is relational rather
than epidemiological.

---

## 2. Methods

### 2.1 Datasets

We analyze three publicly available clinical dialogue datasets spanning
different formats, lengths, and clinical contexts.

**ACI-BENCH** (Yim et al., 2023). 187 paired clinical conversation
transcripts and reference clinical notes, drawn from three encounter
formats: ambient conversation (ACI, n=101), virtual scribe (VIRTSCRIBE,
n=36), and virtual assistant (VIRTASSIST, n=50). Transcripts are
full-length clinical encounters (mean 55.0 utterances). Notes are
structured into SOAP-format divisions. Alignment annotations link note
sentences to source transcript sentences, making the
retained/discarded boundary empirically observable. Of 207 original
pairs, 20 were excluded due to formatting issues in the source data.

**MTS-Dialog** (Ben Abacha et al., 2023). 1,201 dialogue-note pairs
from the training set, each containing a dialogue snippet and
corresponding clinical note section text. Dialogues are labeled by note
section (20 section types, including GENHX, FAM/SOCHX, CC, ROS,
MEDICATIONS). These are short dialogue snippets (mean 8.9 utterances),
not full encounters. One transcript (1115_GENHX, 62 utterances)
consistently failed processing and was excluded, yielding 1,200
analyzed transcripts.

**PriMock57** (Papadopoulos Korfiatis et al., 2022). 57 full-length
primary care mock consultations. The longest transcripts in our corpus
(mean 124.7 utterances). No paired clinical notes are available;
alignment classification was performed by inference (see Section 2.2).

### 2.2 Utterance-Level Alignment Classification

For each transcript, every utterance was classified into one of three
categories:

- **RETAINED** — content from this utterance appears in the clinical
  note (or, for PriMock57, would appear in a standard clinical note)
- **RESIDUAL** — no content from this utterance appears in the note
- **PARTIAL** — some clinical content was retained, but relational or
  emotional framing was stripped (e.g., "I can't do another round of
  this" where the treatment refusal is retained but the emotional
  expression is not)

Classification was performed using Claude Sonnet 4 (claude-sonnet-4-6,
Anthropic) via a structured prompt that presented both the transcript
and the clinical note (for ACI-BENCH and MTS-Dialog) or the transcript
alone (for PriMock57). The model was instructed to classify each
utterance and assign a taxonomy category (see Section 2.3).

For ACI-BENCH and MTS-Dialog, the prompt included the paired clinical
note and asked the model to identify which utterances contributed
content to the note. For PriMock57, which lacks paired notes, the prompt
asked the model to infer what content would appear in a standard
clinical note based on clinical documentation conventions.

**Output format.** Two output formats were used. The verbose format
produces a JSON object per utterance including the classification,
taxonomy label, a note-match quote (for RETAINED utterances), and a
residual note (for RESIDUAL/PARTIAL utterances). This format generates
approximately 300 output tokens per utterance. The compact format
produces one pipe-delimited line per utterance (e.g.,
`1|RETAINED|not_applicable`), generating approximately 8 tokens per
utterance.

The verbose format was used for all ACI-BENCH (187 transcripts),
MTS-Dialog (1,200 transcripts), and 21 PriMock57 transcripts. The
remaining 36 PriMock57 transcripts required compact mode because
verbose output exceeded the model's output token limit (~42K tokens)
for transcripts longer than ~140 utterances.

**Format validation.** To validate that compact mode produces comparable
classifications, 10 PriMock57 transcripts were processed in both modes.
Agreement was 85.3% for three-way classification (RETAINED/RESIDUAL/
PARTIAL), 89.4% for binary classification (RETAINED vs. discarded), and
82.7% for taxonomy category. Compact mode classified 4.6 percentage
points more utterances as RETAINED, likely because the verbose format
requires producing a justifying note-match quote, which acts as a
precision constraint. This systematic difference is small relative to
cross-dataset variation (69–77% discard rates) and does not affect
aggregate findings.

### 2.3 Relational Content Taxonomy

Each utterance was assigned one of 10 taxonomy categories, organized
into three tiers:

**Deep relational** — content with the highest value for
physician-patient relationship continuity:

| Category | Description |
|---|---|
| emotional_expression | Feelings expressed directly or through tone, word choice, or framing |
| coping_communication | How the patient manages difficulty and communicates under stress |
| identity_life_context | Who the patient is beyond the medical presentation |
| life_disruption | Impact of health on daily life in personal terms |
| people_relationships | Family, caregivers, and relationships shaping the patient's experience |
| unresolved_concerns | Questions not fully answered, doorknob moments, concerns raised but not addressed |

**Surface relational** — conversational substrate that supports the
relationship but carries less extractable content:

| Category | Description |
|---|---|
| interaction_dynamics | Turn-taking, acknowledgments, topic shifts, conversational scaffolding |
| social_rapport | Pleasantries, small talk, humor — builds the human relationship |

**Non-relational:**

| Category | Description |
|---|---|
| not_applicable | Clinical content without relational signal |
| logistical_administrative | Scheduling, technical issues, administrative exchange |

The taxonomy was developed iteratively through preliminary coding of
residual content across all three datasets, informed by existing
frameworks for patient-centered communication (Epstein & Street, 2011)
and refined to capture categories consistently present across datasets
and encounter types.

### 2.4 Analysis

All classification counts in this paper are derived from actual
alignment labels in result files, not from the LLM's self-reported
summary counts (see Appendix A). Analyses were conducted at three
levels: (1) aggregate across all datasets, (2) per-dataset, and (3)
stratified by encounter type (ACI-BENCH) and note section (MTS-Dialog).
Discarded content is defined as the union of RESIDUAL and PARTIAL
utterances. Relational content is defined as all discarded content not
classified as logistical_administrative. Deep relational content is the
subset classified into the six deep relational taxonomy categories.

---

## 3. Results

### 3.1 Residual Volume

Across 1,444 transcripts and 28,037 utterances, **73.4% of conversation
content was classified as discarded** (53.7% RESIDUAL, 19.6% PARTIAL).
Only 26.6% of utterances were fully RETAINED in the clinical note.

**Table 1. Classification distribution by dataset.**

| Dataset | n | Utterances | Retained | Residual | Partial | Discarded |
|---|---|---|---|---|---|---|
| ACI-BENCH | 187 | 10,288 | 22.9% | 55.5% | 21.7% | 77.1% |
| MTS-Dialog | 1,200 | 10,641 | 31.1% | 45.0% | 24.0% | 68.9% |
| PriMock57 | 57 | 7,108 | 25.4% | 64.4% | 10.2% | 74.6% |
| **All** | **1,444** | **28,037** | **26.6%** | **53.7%** | **19.6%** | **73.4%** |

The 73.4% discard rate exceeds the 66% estimate derived from ACI-BENCH
alignment annotations (Yim et al., 2023). The discrepancy likely
reflects the addition of PriMock57's full-length consultations (74.6%
discard rate) and the utterance-level granularity of our classification
(the original estimate was at the sentence level).

Per-transcript discard rates were stable across the two full-encounter
datasets: ACI-BENCH mean 77.8% (SD 11.8%), PriMock57 mean 75.0% (SD
10.4%). MTS-Dialog showed higher variance (mean 71.3%, SD 29.1%) due to
its short snippet format — some snippets are entirely clinical, others
entirely relational.

### 3.2 Taxonomy Distribution

**Table 2. Taxonomy distribution across all 28,037 utterances.**

| Category | Count | % | Tier |
|---|---|---|---|
| interaction_dynamics | 11,953 | 42.6% | Surface relational |
| not_applicable | 7,671 | 27.4% | Non-relational |
| social_rapport | 2,475 | 8.8% | Surface relational |
| emotional_expression | 1,822 | 6.5% | Deep relational |
| logistical_administrative | 975 | 3.5% | Non-relational |
| coping_communication | 968 | 3.5% | Deep relational |
| identity_life_context | 639 | 2.3% | Deep relational |
| life_disruption | 618 | 2.2% | Deep relational |
| people_relationships | 571 | 2.0% | Deep relational |
| unresolved_concerns | 345 | 1.2% | Deep relational |

At the tier level: 51.5% of all utterances are surface relational
(interaction dynamics and social rapport), 17.7% are deep relational
(the six categories most valuable for relationship continuity), and
30.8% are non-relational (clinical content or logistical exchange).

### 3.3 Relational Signal in Discarded Content

Of 20,574 discarded utterances (RESIDUAL + PARTIAL), **94.2% carry
relational meaning** (Table 3). Only 4.7% of discarded content is
logistical noise.

**Table 3. Relational signal in discarded content.**

| Dataset | Discarded | Relational | Noise | Relational % |
|---|---|---|---|---|
| ACI-BENCH | 7,937 | 7,505 | 343 | 94.6% |
| MTS-Dialog | 7,336 | 6,997 | 230 | 95.4% |
| PriMock57 | 5,301 | 4,872 | 395 | 91.9% |
| **All** | **20,574** | **19,374** | **968** | **94.2%** |

### 3.4 Deep Relational Content

The deep relational tier — emotional expression, coping, identity, life
disruption, relationships, and unresolved concerns — constitutes 17.7%
of all utterances and appears within discarded content at rates of
13.8–32.6% across datasets (Table 4).

**Table 4. Deep relational content in discarded utterances.**

| Dataset | Discarded | Deep Relational | % of Discarded |
|---|---|---|---|
| ACI-BENCH | 7,937 | 1,819 | 22.9% |
| MTS-Dialog | 7,336 | 2,393 | 32.6% |
| PriMock57 | 5,301 | 734 | 13.8% |

**Every full-length transcript contains deep relational content.** In
ACI-BENCH, 0/187 transcripts (0.0%) had zero deep relational
utterances. In PriMock57, 0/57 (0.0%). In MTS-Dialog, 273/1,200
(22.8%) had zero deep relational utterances, reflecting the short
snippet format — many snippets are too brief to contain relational
content. Among transcripts with any deep relational content, the mean
was 9.7 items per transcript (ACI-BENCH) and 12.9 (PriMock57).

### 3.5 Variation by Encounter Type

ACI-BENCH includes three encounter formats that vary in conversational
structure (Table 5).

**Table 5. Discard rate and deep relational density by encounter type.**

| Format | n | Discard Rate | Deep % of Disc. | Top Deep Category |
|---|---|---|---|---|
| ACI (ambient) | 101 | 80.3% | 25.7% | emotional_expression |
| VIRTSCRIBE | 36 | 76.1% | 23.6% | emotional_expression |
| VIRTASSIST | 50 | 72.2% | 16.5% | emotional_expression |

Ambient conversations — the least structured format — discard the most
content (80.3%) and have the highest deep relational density (25.7%).
Virtual assistant conversations — the most structured — discard the
least (72.2%) and have the lowest deep relational density (16.5%). This
gradient suggests that conversational structure constrains relational
expression: more structured encounters leave less room for the relational
substrate.

Emotional expression is the dominant deep relational category across all
three formats, suggesting it is a stable feature of clinical discourse
regardless of documentation modality.

### 3.6 Variation by Note Section

MTS-Dialog's section labels enable analysis of which clinical
documentation contexts generate the richest relational residual (Table
6).

**Table 6. Discard rate and deep relational density by note section
(sections with n ≥ 50).**

| Section | n | Discard Rate | Deep % of Disc. | Top Deep Category |
|---|---|---|---|---|
| CC | 77 | 91.2% | 31.7% | emotional_expression |
| FAM/SOCHX | 351 | 71.4% | 37.8% | people_relationships |
| PASTMEDICALHX | 118 | 71.5% | 32.9% | emotional_expression |
| GENHX | 281 | 67.1% | 31.7% | emotional_expression |
| ALLERGY | 60 | 65.7% | 19.0% | emotional_expression |
| PASTSURGICAL | 63 | 80.4% | 29.6% | emotional_expression |
| ROS | 60 | 38.5% | 29.5% | emotional_expression |
| MEDICATIONS | 54 | 66.7% | 21.9% | emotional_expression |

Three findings stand out.

First, **Chief Complaint (CC) has the highest discard rate** (91.2%)
among major sections. When patients describe why they are here, nearly
all conversational content is compressed to a one-line chief complaint.
The emotional framing, contextual narrative, and concern-expression that
accompany the presenting complaint are systematically stripped.

Second, **FAM/SOCHX has the highest deep relational density** (37.8%)
and is the only section where people_relationships dominates over
emotional_expression. Family and social history conversations naturally
surface who matters to the patient, but the resulting note section
retains only the clinical facts (e.g., "father had MI at 52") while
discarding the relational context.

Third, **ROS (Review of Systems) has the highest retention rate**
(61.5%) and lowest deep relational density among key sections (29.5%).
The systematic, checklist nature of ROS leaves less room for relational
expression and retains more of what is said.

### 3.7 Cross-Dataset Convergence

Despite substantial structural differences — full encounters vs. short
snippets, real clinical vs. mock consultations, three encounter formats
vs. 20 note sections — the core findings converge across all three
datasets:

1. **Interaction dynamics is the dominant category everywhere** (44.3%
   ACI-BENCH, 35.1% MTS-Dialog, 51.6% PriMock57). Regardless of
   format, the conversational substrate of clinical encounters consists
   primarily of turn-taking, acknowledgments, and interactive dynamics.

2. **Emotional expression is the top deep relational category
   everywhere.** This is the most consistent finding across all datasets,
   encounter types, and note sections.

3. **Relational signal pervades the residual** (91.9–95.4% across
   datasets). The residual is not noise in any dataset.

4. **Every full-length transcript contains deep relational content**
   (0% zero rate in ACI-BENCH and PriMock57).

The convergence across three independently collected datasets with
different formats and purposes provides evidence that the relational
residual is a systematic feature of clinical conversation, not an
artifact of any particular dataset or conversation structure.

---

## 4. Discussion

### 4.1 The Relational Residual as Systematic Information Loss

The central finding of this study is that clinical note generation
discards approximately three-quarters of conversation content, and that
discarded content is overwhelmingly relational. This is not a
deficiency of note generation systems — it is a designed-in feature of
clinical documentation. SOAP notes, billing codes, and institutional
templates define what belongs in the medical record. Everything else is
loss.

The loss is not random. It follows a structure: conversational dynamics
(interaction_dynamics, 42.6%) form the largest layer, followed by
clinical content (not_applicable, 27.4%), social rapport (8.8%), and
then the deep relational categories that carry the most value for
relationship continuity (17.7% collectively). The relational residual
has a consistent internal structure across datasets and encounter types.

### 4.2 What Is Lost

The deep relational layer — 17.7% of all utterances, present in 100%
of full-length transcripts — represents content that could support
physician-patient relationship continuity but is systematically excluded
from documentation:

- **Emotional expression** (6.5%) — how patients feel about their
  conditions, treatments, and circumstances. A patient who says "I
  can't do another round of this" has the treatment refusal retained
  but the desperation discarded.

- **Coping and communication** (3.5%) — how patients manage difficulty.
  Whether a patient uses humor to distance from fear, speaks directly
  about uncertainty, or deflects difficult topics tells the physician
  how to meet them in the next encounter.

- **Identity and life context** (2.3%) — who the patient is beyond the
  medical presentation. Occupation, daily routines, cultural context,
  what they value — information that shapes how medical decisions
  affect their actual life.

- **Life disruption** (2.2%) — the personal impact of illness described
  in the patient's own terms, not the clinical note's functional
  language.

- **People and relationships** (2.0%) — who matters to the patient,
  who is involved in their care, what relational dynamics shape their
  experience of illness.

- **Unresolved concerns** (1.2%) — questions that were raised but not
  fully addressed. The doorknob moment, the concern mentioned in
  passing, the question that surfaced but was overtaken by clinical
  workflow.

### 4.3 Structural Variation

The finding that ambient conversations discard the most (80.3%) while
structured formats discard the least (72.2%) suggests a tension in
clinical documentation technology: the formats that produce the most
natural physician-patient interaction also produce the most relational
content that documentation then discards. As ambient scribes become more
prevalent, the volume of discarded relational content will increase.

The note-section analysis reveals where compression is most severe.
Chief Complaint conversations lose 91.2% of their content, meaning the
rich narrative of why a patient is seeking care — with its emotional
framing, contextual detail, and concern expression — is compressed to a
single line. FAM/SOCHX conversations, where patients naturally discuss
the people in their lives, have the highest deep relational density
(37.8%) but retain only the clinical facts.

### 4.4 Implications

The relational residual is not a problem to solve but a resource to
recognize. Clinical documentation serves its designed purpose —
capturing the medical facts needed for continuity of clinical care,
billing, and legal protection. It was never designed to capture the
relational substrate of the encounter, and it should not be burdened
with that function.

However, the existence of a large, structured, and systematically
discarded relational layer raises the question of whether complementary
systems — operating on the same conversation transcript but extracting
different content for different purposes — could recover what clinical
notes are designed to exclude. The clinical note serves the chart. A
relational extraction could serve the relationship. This
characterization establishes what such a system would need to find.

### 4.5 Limitations

**Single classifier.** All classification was performed by a single LLM
(Claude Sonnet 4). While cross-dataset convergence provides evidence
of pattern stability, inter-annotator reliability against human coders
has not yet been established. Future work should validate the taxonomy
through multi-rater agreement studies.

**Taxonomy development.** The taxonomy was developed iteratively with
LLM assistance rather than through traditional qualitative coding with
multiple human coders. While the categories align with established
communication frameworks, the development process may introduce biases
from the model's training data.

**PriMock57 mixed modes.** The PriMock57 dataset used two output formats
(verbose and compact) due to output token limitations. Compact mode
classifies slightly more utterances as RETAINED (4.6pp difference),
which may slightly attenuate the PriMock57 discard rate. The effect is
small relative to cross-dataset variation.

**Short snippets.** MTS-Dialog consists of short dialogue snippets, not
full encounters. Many snippets lack sufficient conversational context
for reliable relational classification. The 22.8% zero rate for deep
relational content in MTS-Dialog likely reflects snippet brevity rather
than absence of relational content in the underlying encounters.

**No patient validation.** This study characterizes what the LLM
identifies as relational content. Whether patients endorse these
characterizations — particularly for emotional expression and coping
patterns — is an open question that requires a different study design.

**Health equity.** The datasets reflect primarily English-language
encounters in Western clinical contexts. The taxonomy may not adequately
capture diverse modes of emotional expression (somatization, spiritual
framing, collective identity) or structural context signals (insurance
barriers, interpreter presence). Evaluation across diverse patient
populations is needed.

---

## 5. Conclusion

Clinical note generation discards 73.4% of conversation content, and
94.2% of that discarded content is relational. The relational residual
— emotional expression, coping patterns, identity context, life
disruption, relationship information, and unresolved concerns — is
present in every full-length clinical transcript we examined. It is not
noise, not an occasional artifact, and not confined to particular
encounter types or note sections. It is a systematic feature of clinical
conversation that clinical documentation is designed to exclude.

This characterization establishes a foundation for two lines of future
work: first, human validation of the taxonomy through inter-annotator
reliability studies with clinical domain experts; second, evaluation of
whether the relational residual can be systematically recovered through
complementary extraction systems that operate alongside clinical note
generation, serving the physician-patient relationship rather than the
medical record.

---

## References

Ben Abacha, A., Yim, W., Fan, Y., & Lin, T. (2023). An empirical study
of clinical note generation from doctor-patient encounters. In
*Proceedings of the 17th Conference of the European Chapter of the
Association for Computational Linguistics* (pp. 2291–2302). EACL.

Epstein, R. M., & Street, R. L. (2011). The values and value of
patient-centered care. *Annals of Family Medicine*, 9(2), 100–103.

Guevara, M., Chen, S., Thomas, S., Chaunzwa, T. L., Franco, I.,
Kann, B. H., ... & Bitterman, D. S. (2024). Large language models to
identify social determinants of health in electronic health records.
*npj Digital Medicine*, 7(1), 6.

Krishna, K., Khosla, S., Bigham, J. P., & Lipton, Z. C. (2021).
Generating SOAP notes from doctor-patient conversations using modular
summarization techniques. In *Proceedings of the 59th Annual Meeting of
the Association for Computational Linguistics* (pp. 4958–4972). ACL.

Lybarger, K., Yetisgen, M., & Ostendorf, M. (2022). Annotating social
determinants of health using active learning, and characterizing
determinants using neural event extraction. *Journal of Biomedical
Informatics*, 113, 103631.

Papadopoulos Korfiatis, A., Hüser, M., & Moor, M. (2022). PriMock57:
A dataset of primary care mock consultations. In *Proceedings of the
60th Annual Meeting of the Association for Computational Linguistics*
(pp. 4548–4564). ACL.

Patra, B. G., Sharma, M. M., Vekaria, V., Adekkanattu, P., Patterson,
O. V., Glicksberg, B., ... & Pathak, J. (2021). Extracting social
determinants of health from electronic health records using natural
language processing: A systematic review. *Journal of the American
Medical Informatics Association*, 28(12), 2716–2727.

Yim, W., Fu, Y., Ben Abacha, A., Snider, N., Lin, T., & Yetisgen, M.
(2023). ACI-BENCH: a novel ambient clinical intelligence dataset for
benchmarking automatic visit note generation. *Scientific Data*, 10,
586.

---

## Appendix A: Methodological Note on LLM Self-Reported Counts

During analysis, we discovered that the LLM's self-reported summary
counts (an integer summary the model produced alongside its per-
utterance classifications) disagreed with the actual classification
labels in 25% of result files (360/1,444). The accumulated discrepancy
across 1,444 files was +460 retained, −779 residual, +317 partial
compared to actual labels — a net shift that would have reported 71.7%
discard instead of the correct 73.4%.

The discrepancy arises because the model generates a summary object as
part of its structured output, and the counts in that summary do not
always match the classifications it assigned to individual utterances.
This is a known failure mode of LLM-generated structured outputs: self-
consistency between per-item labels and aggregate counts is not
guaranteed.

All results in this paper use actual per-utterance classification labels
as ground truth. We report this discrepancy as a methodological caution
for studies that rely on LLM-generated aggregate statistics without
verification against individual-level outputs.
