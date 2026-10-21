# VIGNETTE

**VarIational Graph-and-Note Embeddings for subTyping dEmentia**

VIGNETTE is a research codebase for unsupervised subphenotyping of hospitalized patients with Alzheimer's disease and related dementias (ADRD), using structured EHR data and clinical notes from MIMIC-IV.

It extends the variationally regularized graph neural network (VGNN) of Zhu & Razavian, [Variationally Regularized Graph-based Representation Learning for Electronic Health Records](https://arxiv.org/abs/1912.03761) (original code: [NYUMedML/GNN_for_EHR](https://github.com/NYUMedML/GNN_for_EHR)).

## Aims

- Identify clinically interpretable ADRD subgroups (hypothesized: cardiometabolic/vascular, neuropsychiatric, advanced/frailty, acute delirium, mild/incidental).
- Combine diagnosis, lab and medication codes with discharge and radiology notes.
- Validate without manual chart review: cluster stability, temporal replication across `anchor_year_group`, association with outcomes (in-hospital death, 1-year death, 30-day readmission), and concordance with the literature.

Planned model: graph attention over code and note-concept nodes, self-attention over note chunk embeddings, a variational mixture-of-Gaussians prior over patient embeddings, trained with masked reconstruction and cross-modal contrastive objectives.

## Repository layout

| Path | Description |
|---|---|
| `model.py` | VGNN model (graph attention encoder/decoder with variational regularization) |
| `train.py` | Training loop for the VGNN baseline |
| `utils.py` | Train/evaluate steps, dataset, collate function, device selection |
| `cohort/build_cohort.py` | Builds the ADRD cohort, splits, feature matrices and note sections |
| `cohort/adrd_codes.py` | ICD-9 / ICD-10 ADRD code definitions and subtypes |
| `cohort/note_sections.py` | Section splitting for discharge and radiology notes |
| `data/mimic/preprocess_mimic.py` | Original NYU MIMIC-III preprocessing, kept for reference |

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

Diagnosis harmonization uses the [Phecode map v1.2 (ICD-9 and ICD-10-CM)](https://phewascatalog.org/phecodes).

Expected layout (the defaults; every path can be changed on the command line):

```
~/data/mimic/
├── mimic-iv/2.2/hosp/*.csv.gz
├── mimic-iv-note/2.2/note/*.csv.gz
├── maps/Phecode_map_v1_2_icd9_icd10cm.csv
└── derived/vignette/          # outputs of build_cohort.py
```

## Building the cohort

```
cd cohort
python build_cohort.py --out_dir ~/data/mimic/derived/vignette
```

Default cohort definition:

- Index admission: each patient's first admission with a dementia-specific ADRD diagnosis (see `adrd_codes.py`; delirium and MCI are not included).
- Age 50 or older at the index admission.
- The index admission has a discharge note (`--allow_missing_note` to drop this).
- Features: Phecodes (`--dx_vocab icd` for raw ICD codes), first-24-hour labs binned by training-set z-score, and prescription drug names (`--no_labs`, `--no_meds`). Codes seen in fewer than 10 training patients are dropped (`--min_count`).
- Splits: patients in `anchor_year_group` 2017–2019 form a held-out temporal test set (`--temporal_test_groups`); the rest are split randomly into train/validation/test (80/10/10).
- Label: in-hospital death (`--label death_1y` or `readmit_30d` for alternatives).

Outputs in `--out_dir`:

| File | Contents |
|---|---|
| `{split}_csr.pkl` | `(x, y)`: sparse patient-by-code matrix and labels |
| `{split}_ids.pkl` | `subject_id` for each row |
| `vocab.json` | Code vocabulary (column order of `x`) |
| `cohort.parquet` | Index admissions with subtype flags, outcomes and split |
| `discharge_sections.parquet`, `radiology_sections.parquet` | Notes split into sections |
| `summary.json` | Aggregate statistics only: attrition, demographics, feature and note-section coverage (counts below 10 shown as `<10`) |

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
