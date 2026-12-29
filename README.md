# Sable: landslide susceptibility models

Three models that estimate how likely a place is to have landslides, from satellite and terrain measurements, with a Streamlit page to explore them.

This is a research prototype. **It has not been validated for real warnings.**

## What it does

Each location is described by 29 numbers: 10 for terrain (elevation, slope, wetness and so on), 11 for vegetation, soil and water (Sentinel-2) and 8 for radar texture (Sentinel-1). The models answer one question: landslide, or no landslide?

| Model | ROC-AUC | Accuracy | Landslides found (recall) |
|---|---|---|---|
| Logistic regression | 0.779 | 69.2% | 72.1% |
| Random forest | 0.975 | 91.4% | 93.3% |
| XGBoost | 0.970 | 90.2% | 92.9% |

These come from [`outputs/results.json`](outputs/results.json), on 92,830 test rows.

**Read them with care.** They use a random split. Neighbouring pixels are nearly identical, so the training data contains close copies of the test data and the tree models look better than they are. `train.py` now also trains on some regions and tests on one it never saw (`cross_region` in the results). Those numbers aren't in the table yet, because the models haven't been retrained since that was added.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Only the logistic regression model is stored in Git. The page shows a note in place of the other two until you train them.

## Train

Put one or more of these files in `data/raw/`. Each needs the 29 columns in [`src/features.py`](src/features.py) and a `Decision` column (1 = landslide, 0 = none):

`dataset.csv`, `landslide_dataset.csv`, `maharashtra_dataset.csv`, `Himachal Pradesh_dataset.csv`

```bash
python train.py                 # tune and train all three
python train.py --skip-search   # fixed settings, much faster
```

| Option | Default | Meaning |
|---|---|---|
| `--n-iter` | 6 | Settings to try per model |
| `--cv` | 3 | Cross-validation folds |
| `--tune-samples` | 30000 | Rows used for tuning, 0 for all |
| `--models` | all | Which models to train |

The region test needs at least two files, because each file counts as one region.

`python -m src.predict` runs one example prediction. `python -m src.download_coolr` downloads NASA's landslide catalogue, which the models don't use yet.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They run the whole pipeline and the web page on small made-up data.

## Known limits

- The files don't say which pixels belong to the same landslide, so the random split can't be fixed further. A held-out region is the best check available.
- Rain is not an input. The models describe where slopes are prone to fail, not when.
- No text or NER processing is included.

## Data sources to look at next

[ISRO/NRSC Landslide Atlas of India](https://www.isro.gov.in/Landslide_Atlas_India.html), [NASA COOLR](https://gpm.nasa.gov/applications/landslides/coolr), [IndLands](https://huggingface.co/datasets/DataUploader/IndLands)
