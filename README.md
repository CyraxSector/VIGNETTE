# VIGNETTE

**VarIational Graph-and-Note Embeddings for subTyping dEmentia**

VIGNETTE is a neural topic model that describes each hospital admission of a person with Alzheimer's disease and
related dementias (ADRD) as a mixture of presentation phenotypes (topics). A graph-attention encoder over all of an
admission's features, structured data and concepts from clinical notes, infers the topic proportions, and the
product-of-experts decoder of ProdLDA reconstructs the features. The encoder follows the variationally regularized
graph neural network (VGNN) of Zhu & Razavian, [Variationally Regularized Graph-based Representation Learning for
Electronic Health Records](https://arxiv.org/abs/1912.03761) (original code:
[NYUMedML/GNN_for_EHR](https://github.com/NYUMedML/GNN_for_EHR)).

This repository holds the code for the paper *VIGNETTE: a graph-attention topic model to identify hospital
presentation phenotypes in dementia using structured data and clinical notes*: cohort construction, feature
extraction, model training and every evaluation reported in it. No data, derived files or trained models are included.

## What the code does

- **Features** of each patient's index admission: diagnoses as Phecodes, Hospital Frailty Risk Score categories,
  goals-of-care codes and delirium; abnormal laboratory results and drug orders from the first 24 hours; and UMLS
  concepts from the admission sections of discharge and radiology notes.
- **Model** (`topic_model.py`, `train_topics.py`): graph-attention encoder, logistic-normal prior and ProdLDA decoder.
  Ablations change one component each: a feed-forward encoder (A1), attention along terminology edges (A2),
  structured data only (A3), notes only (A4), a mixture-of-Gaussians prior as in VaDE (A5) and skip connections (A6).
- **Evaluation**, with criteria fixed before any neural model was trained:
  - reproducibility: stability across training seeds, and replication by refitting on held-out and on later patients;
    comparison with the ablations, LDA, latent class analysis and a Gaussian mixture on principal components;
  - external replication of the structured-data model in eICU-CRD;
  - prognostic value for 1-year death and 30-day readmission beyond comorbidity and frailty scores;
  - dementia specificity against matched inpatients without dementia, and persistence across admissions.

## Setup

Two Python environments (tested with Python 3.10; 3.11 on the GPU cluster):

```
pip install -r requirements.txt                                   # everything except note-concept extraction
python -m venv ~/.venvs/vignette-nlp
~/.venvs/vignette-nlp/bin/pip install -r requirements-nlp.txt     # medspaCy and QuickUMLS (needs numpy < 2)
```

On macOS, keep `scipy<1.15` (1.15.x fails to load `scipy.sparse` on some systems; `requirements.txt` pins 1.14.1).
The device is chosen automatically (CUDA, then Apple MPS, then CPU); override with `VIGNETTE_DEVICE`, e.g.
`VIGNETTE_DEVICE=cpu`.

## Data

Credentialed PhysioNet datasets (PhysioNet credentialing and the data use agreements are required):

- [MIMIC-IV 2.2](https://physionet.org/content/mimiciv/2.2/) (`hosp` module) and
  [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/) (`discharge`, `radiology`). Version 2.2 of
  both is used so that structured data and notes cover the same admissions.
- [eICU Collaborative Research Database 2.0](https://physionet.org/content/eicu-crd/2.0/), for external replication.

**Process the data locally only.** Do not send row-level data or note text to external services, including online
LLM tools, and never commit data or derived files to this repository.

Code maps (public; download them yourself):

- [Phecode map v1.2](https://phewascatalog.org/phecodes) (ICD-9 and ICD-10-CM) and the Phecode definitions
  (`phecode_definitions1.2.csv`).
- Hospital Frailty Risk Score categories, Table A2 of the appendix to Gilbert et al., *Lancet* 2018, saved as
  `hfrs_gilbert2018_tableA2.csv` (columns `icd10_category`, `description`, `points`).
- [CMS](https://www.cms.gov/medicare/coding-billing/icd-10-codes) 2018 General Equivalence Mappings
  (`2018_I9gem.txt`, `2018_I10gem.txt`).
- [RxNorm Full release](https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html) and the
  [UMLS Metathesaurus](https://www.nlm.nih.gov/research/umls/licensedcontent/umlsknowledgesources.html) (both need a
  free UMLS licence). Note concepts use `MRCONSO.RRF` and `MRSTY.RRF`; the terminology edges of A2 use the full
  2026AB release (`MRCONSO`, `MRREL`, `MRCUI`, `MRMAP`).

Expected layout (the defaults; every path can be changed on the command line):

```
~/data/
├── mimic/
│   ├── mimic-iv/2.2/hosp/*.csv.gz
│   ├── mimic-iv-note/2.2/note/*.csv.gz
│   ├── maps/
│   │   ├── Phecode_map_v1_2_icd9_icd10cm.csv, phecode_definitions1.2.csv
│   │   ├── hfrs_gilbert2018_tableA2.csv
│   │   ├── gems/2018_I9gem.txt, 2018_I10gem.txt
│   │   ├── rxnorm/rrf/RXNCONSO.RRF, RXNREL.RRF, RXNSAT.RRF
│   │   ├── rxnorm_ndc_ingredients.csv     # rxnorm_ndc_map.py
│   │   ├── umls/MRCONSO.RRF, MRSTY.RRF
│   │   ├── umls_full/                     # 2026AB: MRCONSO, MRREL, MRCUI, MRMAP
│   │   ├── umls_subset/, quickumls/       # note_concepts.py subset, index
│   └── derived/                           # all outputs
└── eicu-collaborative-research-database-2.0/*.csv.gz
```

## Pipeline

### 1. Cohort and features (`cohort/`)

```
cd cohort
python rxnorm_ndc_map.py                                            # once per RxNorm release
python build_cohort.py --lab_tokens abnormal --rx_hours 24 --out_dir ~/data/mimic/derived/vignette_abnlab_rx24
```

- **Cohort:** each patient's first admission with a dementia code (`adrd_codes.py`; delirium and mild cognitive
  impairment are not used), aged 50 or over, with no recorded death before it and a discharge note. Patients in the
  2017–2019 `anchor_year_group` form the temporal test set; the others are split 80/10/10 into training, validation
  and test by a hash of their identifier.
- **Features:** see the docstrings of `build_cohort.py` and the paper's Supplementary Methods. Tokens in fewer than 10
  or more than 95% of training patients are dropped, and tokens with identical training patients are merged.

**Note concepts** (NLP environment), then the build with notes:

```
NLP=~/.venvs/vignette-nlp/bin/python
$NLP note_concepts.py subset                                        # UMLS subset: semantic types and sources
$NLP note_concepts.py index                                         # QuickUMLS index
$NLP note_concepts.py extract --out_dir ~/data/mimic/derived/vignette_abnlab_rx24
python build_cohort.py --lab_tokens abnormal --rx_hours 24 \
    --note_concepts ~/data/mimic/derived/vignette_abnlab_rx24/note_concepts.parquet \
    --out_dir ~/data/mimic/derived/vignette_abnlab_rx24_notes
```

Concepts are matched with QuickUMLS in medspaCy and kept only if ConText marks them as affirmed and about the patient.

**Other builds:**

- `knowledge_edges.py`: terminology edges between vocabulary tokens for A2 (`knowledge.npy`, counts in
  `knowledge.json`).
- `build_frozen.py`: the matched comparison cohort without dementia (`--index_rule status`, the primary rule, or
  `first`) and the patients' later admissions, tokenised with the frozen ADRD vocabulary.
- `eicu_cohort.py`: the eICU-CRD cohort, its tokens on the vocabulary shared with MIMIC-IV, and the feasibility
  counts. It needs `lab_reference.csv`, the MIMIC-IV units and reference ranges per laboratory item written by
  `eicu_cohort.lab_reference()`.

**Checks:** `verify_cohort.py`, `verify_features.py` and `verify_notes.py` re-derive the cohort, every token and a
sample of note concepts independently and exit with status 1 on any mismatch; `era_audit.py` and `note_audit.py` write
aggregate audits. The verification scripts restate the cohort rules on purpose: update them whenever a rule changes.

### 2. Training (`train_topics.py`, `hpc/`)

```
python train_topics.py --grid --out_dir runs/grid/P                 # 16-setting grid at T = 8, seed 0
python train_topics.py --t 4 --seed 0 --out_dir runs/P/T4/seed0     # one run
```

The paper's runs were trained on a Slurm GPU cluster from a bundle of the input builds:

```
python hpc/export_bundle.py                                         # builds, vocabularies and checksums
python hpc/make_manifest.py grid --out grid.json                    # phases: grid, main, rederive, comparison
sbatch --array=0-<N-1> hpc/run_array.sbatch grid.json
```

`make_manifest.py main --runs_dir <runs>` reads each encoder's grid selection and gives every configuration
(VIGNETTE as `P`, A1–A6, and the post hoc A2r) at each T in {4, 6, 8, 10, 12, 15, 20} with seeds 0–5; `rederive`
gives the refits on test and temporal-test patients at the chosen T (`--chosen P=4,...`); `comparison` gives the
refits on comparison patients. Finished runs (with `run.json`) are skipped, so an array can be resubmitted.

### 3. Evaluation (`evaluate/`)

| Script | What it does |
|---|---|
| `topic_harness.py` | Topic models (`--model runs` for neural runs, `--model lda`): choice of T, stability, replication, coherence and subgroup recovery, confounding checks, outcome models |
| `compare_methods.py` | Paired bootstrap of discrimination between methods, and the preference rule |
| `harness.py`, `baselines.py`, `theta_clr.py` | Clustering: latent class analysis and the Gaussian mixture on principal components; the secondary cluster analysis on the centred log-ratio of θ and its sensitivity analyses |
| `prognostic_value.py` | Prognostic value beyond the Charlson, Elixhauser and frailty scores (`cohort/comorbidity_codes.py`), and dementia against general topics, with the admission-time analysis |
| `specificity.py` | Dementia specificity (recurrence, enrichment, prognosis) and persistence across admissions |
| `eicu_replication.py` | External replication: reference model on the shared vocabulary, refit in eICU-CRD, refit in MIMIC-IV ICU patients, in-hospital death |
| `paper_results.py` | The tables of the paper and its supplement, and the topic and calibration figures, from the aggregate reports |

Reports contain aggregates only; counts below 10 are shown as `<10`.

## Tests

```
python -m pytest
~/.venvs/vignette-nlp/bin/python -m pytest tests/test_note_concepts.py   # note concepts, NLP environment
```

The tests cover the cohort and feature rules, the comorbidity code lists, the model (including recovery of planted
topics), training, the knowledge edges, every evaluation, the eICU cohort and the paper tables. An end-to-end test
builds a cohort from a small synthetic MIMIC-shaped dataset and runs the verification scripts on it. All test data are
invented; no MIMIC or eICU data are needed.

## The original VGNN

`train.py`, `model.py` and `dataloader.py` keep the supervised VGNN of the original code as a reference, with fixes:
the KL term covers only observed nodes, gradient clipping runs after `backward()`, multi-head attention works,
`--mask_rate` is configurable and Apple MPS is supported.

```
python train.py --data_path ~/data/mimic/derived/vignette/ --result_path results --embedding_size 256
```

## License

GPL-3.0, inherited from [NYUMedML/GNN_for_EHR](https://github.com/NYUMedML/GNN_for_EHR). See `LICENSE`.

