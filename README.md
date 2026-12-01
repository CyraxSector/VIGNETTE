# VIGNETTE

**VarIational Graph-and-Note Embeddings for subTyping dEmentia**

VIGNETTE extends the variationally regularized graph neural network (VGNN) of Zhu & Razavian, [Variationally Regularized Graph-based Representation Learning for Electronic Health Records](https://arxiv.org/abs/1912.03761) (original code: [NYUMedML/GNN_for_EHR](https://github.com/NYUMedML/GNN_for_EHR)) for unsupervised subphenotyping of hospitalized patients with Alzheimer's disease and related dementias (ADRD), using structured EHR data and clinical notes from MIMIC-IV.

## Aims

- Describe how hospitalized patients with ADRD present, as a mixture of clinically interpretable topics (presentation phenotypes) learned without labels from each patient's index admission.
- Combine diagnoses, abnormal laboratory results and drug orders from the first 24 hours with clinical concepts from the admission sections of discharge and radiology notes.
- Test reproducibility: stability across training seeds, and replication in held-out patients and in later patients (by `anchor_year_group`).
- Compare with ablations of the model and with LDA, latent class analysis and Gaussian-mixture baselines, and check recovery of hypothesized subgroups (cardiometabolic/vascular, neuropsychiatric, advanced/frailty, acute delirium, mild/incidental).
- Test prognostic value for 1-year death and 30-day readmission beyond comorbidity and frailty scores, specificity to dementia against matched inpatients without dementia, and replication in another database (eICU-CRD).

Model: a graph attention network over all of an admission's tokens (the complete graph, as in VGNN) encodes them into topic proportions, and the product-of-experts decoder of ProdLDA reconstructs them. Ablations change one component each: a feed-forward encoder, knowledge-based edges, skip connections, structured data or notes only, and a mixture-of-Gaussians prior. Discrete clusters of the topic proportions are a secondary analysis.

## Setup

Tested with Python 3.10.

```
pip install -r requirements.txt
```

On macOS, keep `scipy<1.15` (1.15.x fails to load `scipy.sparse` on some systems; `requirements.txt` pins 1.14.1).

The device is chosen automatically: CUDA, then Apple MPS, then CPU. Override with the `VIGNETTE_DEVICE` environment variable, e.g. `VIGNETTE_DEVICE=cpu`.

## Data

VIGNETTE uses two credentialed PhysioNet datasets:

- [MIMIC-IV 2.2](https://physionet.org/content/mimiciv/2.2/) (`hosp` module)
- [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/) (`discharge` and `radiology`)

Version 2.2 of both is used so that structured data and notes cover the same admissions. Access requires PhysioNet credentialing and signing the data use agreements. **Process the data locally only:** do not send row-level data or note text to external services, including online LLM tools, and never commit data or derived files to this repository.

Code maps (public, but download them yourself):

- [Phecode map v1.2 (ICD-9 and ICD-10-CM)](https://phewascatalog.org/phecodes) (Wu et al., 2019) for diagnoses.
- Hospital Frailty Risk Score codes, Table A2 of the appendix to Gilbert et al., *Lancet* 2018, saved as `hfrs_gilbert2018_tableA2.csv` (columns `icd10_category`, `description`, `points`).
- [CMS](https://www.cms.gov/medicare/coding-billing/icd-10-codes) 2018 ICD-10-CM General Equivalence Mappings (`2018_I9gem.txt`, `2018_I10gem.txt`) to bring ICD-9 codes onto the HFRS and goals-of-care lists.
- [RxNorm Full release](https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html) (requires a UMLS licence; we use the 2026-10-05 release) for drug ingredients.
- [UMLS Metathesaurus](https://www.nlm.nih.gov/research/umls/licensedcontent/umlsknowledgesources.html) (`MRCONSO.RRF`, `MRSTY.RRF`; requires a UMLS licence) for note concepts.

Expected layout (the defaults; every path can be changed on the command line):

```
~/data/mimic/
├── mimic-iv/2.2/hosp/*.csv.gz
├── mimic-iv-note/2.2/note/*.csv.gz
├── maps/
│   ├── Phecode_map_v1_2_icd9_icd10cm.csv
│   ├── hfrs_gilbert2018_tableA2.csv
│   ├── gems/2018_I9gem.txt, 2018_I10gem.txt
│   ├── rxnorm/rrf/RXNCONSO.RRF, RXNREL.RRF, RXNSAT.RRF
│   ├── rxnorm_ndc_ingredients.csv   # output of rxnorm_ndc_map.py
│   ├── umls/MRCONSO.RRF, MRSTY.RRF
│   ├── umls_subset/                 # note_concepts.py subset
│   └── quickumls/                   # note_concepts.py index
└── derived/vignette/                # outputs of build_cohort.py
```

## Building the cohort

```
cd cohort
python rxnorm_ndc_map.py      # once per RxNorm release
python build_cohort.py --out_dir ~/data/mimic/derived/vignette
```

Default cohort definition:

- Index admission: each patient's first admission with a dementia-specific ADRD diagnosis (see `adrd_codes.py`; delirium and MCI are not included).
- Age 50 or older at the index admission.
- No recorded date of death before the index admission.
- The index admission has a discharge note (`--allow_missing_note` to drop this).
- Splits: patients in `anchor_year_group` 2017–2019 form a held-out temporal test set (`--temporal_test_groups`); the rest are split into train/validation/test (80/10/10) by a hash of `seed:subject_id`, so a patient keeps their split when the cohort definition changes.
- Label: in-hospital death (`--label death_1y` or `readmit_30d` for alternatives). `readmit_30d` is false for in-hospital deaths.

Features (codes seen in fewer than 10 training patients, `--min_count`, or in more than 95%, `--max_prevalence`, are dropped):

- **Diagnoses** (`--dx_vocab phecode`, default): ICD-9 and ICD-10 codes mapped to integer Phecodes. Leaf Phecodes are rolled up because they split some concepts differently across ICD versions, and ICD-10-only Phecodes (≥ 1000) are dropped. Codes without a Phecode are mapped to ICD-10 (ICD-9 through the GEMs) and kept if they are on the HFRS list (`hfrs:<category>`, dementia categories excluded, falls W00–W19 merged into `hfrs:falls`) or are do-not-resuscitate (`goc:dnr`) or palliative care (`goc:palliative`) codes. Delirium, which shares Phecode 290 with dementia, gets its own `dx:delirium` token (`adrd_codes.DELIRIUM`). `--dx_vocab icd` uses raw ICD codes instead.
- **Labs**: first-24-hour results binned by training-set z-score, excluding sample-quality indices and toxicology screens (`--no_labs`). `--lab_tokens abnormal` keeps only results flagged outside the laboratory reference range (`labevents.flag`), so that a token records an abnormal value rather than that a test was ordered.
- **Medications**: prescriptions mapped to RxNorm ingredients through their NDC; combination products give one token per ingredient. Rows without a mapped NDC take the most common ingredients of the same drug name, and base solutions are dropped. All insulin types become one `rx:insulin` token (`--rx_vocab name` for raw drug names, `--no_meds`). `--rx_hours 24` keeps only orders started before admission + 24 h, so that treatment given late in the stay does not leak the outcome.
- **Note concepts** (`--note_concepts`): UMLS concepts from admission-time note sections, see below.

For subphenotyping we use `--lab_tokens abnormal --rx_hours 24`.

### Note concepts

`cohort/note_concepts.py` extracts UMLS concepts (disorders, findings, signs and symptoms, injuries, behaviour, daily activities) from admission-time sections: the discharge note's chief complaint, history of present illness and past medical history, and radiology indications and impressions from the first 24 hours. Physical exam (often not stated whether admission or discharge) and social history (almost always de-identified) are left out. Concepts are matched with QuickUMLS and kept only when ConText marks them as affirmed and about the patient (not negated, hypothetical, uncertain or about family).

## Checking the outputs

```
cd cohort
python verify_cohort.py
python verify_features.py
python era_audit.py
```

The two verification scripts re-derive the cohort, outcomes, splits and every feature token independently with pandas and compare them with the build outputs; they exit with status 1 on any failure. They restate the cohort rules on purpose, so update them whenever a rule in `build_cohort.py` changes. All three take the same `--mimic_dir` and `--out_dir` as `build_cohort.py`.

## Tests

```
python -m pytest
~/.venvs/vignette-nlp/bin/python -m pytest tests/test_note_concepts.py   # note concepts, NLP environment
```

Unit tests cover the cohort rules (ADRD and delirium codes, splits, vocabulary selection, note sections, the RxNorm walk) and the evaluation metrics. An end-to-end test builds a cohort from a small synthetic MIMIC-shaped dataset and runs both verification scripts on it. All test data are invented, no MIMIC data is needed or used.

## Training the VGNN baseline

```
python train.py --data_path ~/data/mimic/derived/vignette/ --result_path results --embedding_size 256
```

`--data_path` must end with `/`. Useful options: `--num_of_layers`, `--num_of_heads`, `--lbd` (weight of the KL term), `--mask_rate` (fraction of codes dropped per patient during training, default 0.1), `--reg False` to disable variational regularization. Checkpoints and `train.log` are written under `--result_path`.

Changes from the original NYU code:

- The KL term covers only the patient's observed nodes and is 0 for patients with no codes.
- Gradient clipping runs after `backward()`; evaluation runs under `no_grad`.
- `--lbd` is parsed as a float.
- Multi-head attention (`--num_of_heads > 1`) no longer crashes.
- `--mask_rate` is configurable (the paper uses 0.1; the original code used 0.05).
- Apple MPS support.

## License

GPL-3.0, inherited from [NYUMedML/GNN_for_EHR](https://github.com/NYUMedML/GNN_for_EHR). See `LICENSE`.

## Acknowledgements

If you use this code, please also cite the original VGNN paper:

```
@inproceedings{zhu2021variationally,
  title     = {Variationally Regularized Graph-based Representation Learning for Electronic Health Records},
  author    = {Zhu, Weicheng and Razavian, Narges},
  booktitle = {Proceedings of the Conference on Health, Inference, and Learning},
  pages     = {1--13},
  year      = {2021}
}
```
