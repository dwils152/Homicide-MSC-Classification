# Homicide MSC Classification from NVDRS Narratives

This repository contains the code needed to reproduce the transformer analyses from the manuscript resubmission on homicide manner-specific circumstance (MSC) classification. The workflow trains multilabel classifiers from concatenated coroner/medical examiner and law-enforcement narratives, calibrates probabilities, selects per-label thresholds on the validation split, evaluates on a held-out test split, and runs DeBERTa SHAP/error analyses.

The restricted NVDRS narrative dataset is not included. Place the de-identified incident-level CSV in `data/multilabel_8_concat_incident.csv` before running the workflows.

## Selected Manuscript Results

The random baseline achieved Macro F1 0.113 and Macro AUPRC 0.113. Among the finetuned models, DeBERTa had the strongest average performance across seeds.

| Model | Macro F1 | Micro F1 | Macro AUPRC | Micro AUPRC |
| --- | ---: | ---: | ---: | ---: |
| Random baseline | 0.113 | 0.184 | 0.113 | 0.228 |
| BERT | 0.654 +/- 0.016 | 0.759 +/- 0.013 | 0.686 +/- 0.021 | 0.841 +/- 0.010 |
| ClinicalBERT | 0.646 +/- 0.018 | 0.748 +/- 0.021 | 0.684 +/- 0.025 | 0.838 +/- 0.011 |
| ColBERT | 0.660 +/- 0.028 | 0.755 +/- 0.041 | 0.700 +/- 0.031 | 0.842 +/- 0.019 |
| DeBERTa | **0.683 +/- 0.012** | **0.784 +/- 0.006** | **0.724 +/- 0.017** | **0.863 +/- 0.006** |
| DistilBERT | 0.662 +/- 0.011 | 0.763 +/- 0.009 | 0.699 +/- 0.014 | 0.844 +/- 0.006 |
| Flan-T5 | 0.655 +/- 0.009 | 0.747 +/- 0.007 | 0.690 +/- 0.010 | 0.821 +/- 0.010 |
| LegalBERT | 0.654 +/- 0.015 | 0.757 +/- 0.016 | 0.690 +/- 0.019 | 0.843 +/- 0.009 |
| RoBERTa | 0.666 +/- 0.016 | 0.772 +/- 0.015 | 0.702 +/- 0.018 | 0.854 +/- 0.008 |
| XLNet | 0.673 +/- 0.016 | 0.772 +/- 0.013 | 0.711 +/- 0.019 | 0.855 +/- 0.008 |

Manuscript result tables are retained under `results/manuscript/`.

![Dataset summary](assets/figures/fig2_dataset_summary.png)

*Dataset composition and label prevalence summaries used to characterize the incident-level multilabel classification task.*

![Model performance summary](assets/figures/fig3_performance_summary.png)

*Seed-aggregated model performance comparison across transformer architectures for the eight MSC labels.*

![DeBERTa precision-recall curves](assets/figures/fig4_deberta_pr_curves.png)

*Per-label precision-recall curves for the best-performing DeBERTa model with validation-selected operating thresholds.*

![DeBERTa SHAP token evidence](assets/figures/fig5_shap.png)

*SHAP token evidence highlights recurring narrative cues that increased or decreased DeBERTa predictions for each label.*

![Random violence and brawl error analysis](assets/figures/fig6_error_analysis.png)

*Error analysis contrasts model evidence patterns for random violence and brawl classifications.*

## Repository Layout

- `main.nf`: primary manuscript model-comparison workflow.
- `main_deberta_generalization.nf`: temporal and jurisdictional DeBERTa generalization workflow.
- `main_shap.nf`: SHAP explanation workflow for a trained DeBERTa model.
- `modules/`: minimal Nextflow modules used by those workflows.
- `src/cdc_reports/core/`: model training scripts for encoder models, ColBERT, and Flan-T5.
- `src/cdc_reports/utils/`: dataset splitting, aggregation, statistical testing, plotting, and SHAP utilities.
- `assets/figures/`: PNGs for GitHub display and EPS originals for publication.

## Install

Install Java and Nextflow first. On many clusters this is handled with environment modules, for example:

```bash
module load java
module load nextflow
```

If Nextflow is not available as a module, install it in a user-writable directory:

```bash
curl -s https://get.nextflow.io | bash
mkdir -p ~/bin
mv nextflow ~/bin/
export PATH="$HOME/bin:$PATH"
```

Create the Python environment:

```bash
conda env create -f environment.yml
conda activate cdc-homicide-msc
python -m pip install -e .
```

If your HPC provides a site-specific CUDA/PyTorch build, install that build and keep the remaining Python package versions pinned.

## Run With Nextflow

Primary model comparison:

```bash
nextflow run main.nf -profile slurm \
  --data /path/to/multilabel_8_concat_incident.csv \
  --results results/model_comparison \
  -resume
```

DeBERTa temporal generalization:

```bash
nextflow run main_deberta_generalization.nf -profile slurm \
  --data /path/to/multilabel_8_concat_incident.csv \
  --generalization_method temporal \
  --results results/deberta_generalization/temporal \
  -resume
```

DeBERTa jurisdictional generalization:

```bash
nextflow run main_deberta_generalization.nf -profile slurm \
  --data /path/to/multilabel_8_concat_incident.csv \
  --generalization_method jurisdictional \
  --results results/deberta_generalization/jurisdictional \
  -resume
```

SHAP for a trained DeBERTa model:

```bash
nextflow run main_shap.nf -profile slurm \
  --data /path/to/multilabel_8_concat_incident.csv \
  --splits results/model_comparison/analyze_dataset/splits.tsv \
  --model results/model_comparison/02-test/baseline/microsoft-deberta-base-mnli/lr_5e-05_wd_0.0_trainseed_12345_varseed_1/final_model \
  --results results/shap_deberta \
  -resume
```

## HPC Notes

Run Nextflow from a login/submission node; Nextflow submits the actual training tasks to Slurm. The `slurm` profile in `nextflow.config` maps small preprocessing jobs to the `Orion` label and model training to `GPU` or `LargeGPU`. Edit queue names, GPU resource strings, memory, and walltimes in `nextflow.config` to match your cluster.

For long runs, put work and temporary files on scratch storage:

```bash
export TMPDIR=/scratch/$USER/tmp
export NXF_TEMP=/scratch/$USER/tmp
nextflow run main.nf -profile slurm -work-dir /scratch/$USER/cdc_msc_work -resume
```

The helper script `experiments/run_nextflow_slurm.sh` can be submitted with `sbatch`:

```bash
sbatch experiments/run_nextflow_slurm.sh main.nf --data /path/to/multilabel_8_concat_incident.csv
```

## Minimal Direct Python Path

Nextflow is the recommended way to reproduce the manuscript because it handles the seed grid and job fan-out. For a minimal single-model check:

```bash
python src/cdc_reports/utils/analyze_dataset.py \
  --data_path data/multilabel_8_concat_incident.csv \
  --out_dir results/manual/analyze_dataset \
  --train_seed 12345 \
  --test_frac 0.10 \
  --eval_frac 0.10 \
  --split_method iterative_pairwise

python src/cdc_reports/utils/merge_data_splits.py \
  --data data/multilabel_8_concat_incident.csv \
  --splits results/manual/analyze_dataset/splits.tsv \
  --id_col IncidentID \
  --split_col split \
  --output_csv results/manual/split_data.csv

python src/cdc_reports/core/train.py \
  --data_path results/manual/split_data.csv \
  --model_name microsoft/deberta-base-mnli \
  --max_length 512 \
  --learning_rate 5e-5 \
  --weight_decay 0.0 \
  --batch_size 16 \
  --epochs 15 \
  --train_seed 12345 \
  --var_seed 1 \
  --output_dir results/manual/deberta_seed1/final_model \
  --calibrate \
  --calibration_method platt_per_label \
  --threshold_policy per_label_f1 \
  --threshold_grid_step 0.01 \
  --plot_pr \
  --run_test
```
