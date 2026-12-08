# Mannich reaction selectivity across catalysts

How well can a model estimate enantioselectivity when it encounters a catalyst it has never seen? This study uses published Mannich reaction measurements to compare three ways of holding out data. It also checks whether predictions preserve the direction of a selectivity change when two catalysts were tested under the same recorded conditions.

![Prediction error across split types and predicted versus measured selectivity changes for catalyst substitutions](docs/selectivity-transfer.png)

## What the data show

The analysis uses **1,926 measured reactions**, spanning **211 catalyst parents** and **76 publications**. Each number below is a mean absolute error in enantiomeric-excess percentage points, with each catalyst parent weighted equally.

| Split unit | Training median | Context only | Additive | With interaction |
| --- | ---: | ---: | ---: | ---: |
| Reaction row | 29.42 | 17.33 | 15.56 | 13.75 |
| Catalyst parent | 29.34 | 18.59 | 16.75 | 15.64 |
| Publication | 29.39 | 27.00 | 25.85 | 26.38 |

In the row split, 1,785 of 1,926 held-out records share a catalyst parent with training. The catalyst split removes this overlap, and the publication split removes source-paper overlap. For the catalyst split, the interaction model has the lower catalyst-averaged error of the two catalyst-aware models. The additive model has the lower row-weighted error (15.62 versus 16.33 pp). On the publication split the additive model also has the lower catalyst-averaged error.

For 183 same-context catalyst pairs held out together, the interaction model reduces the mean error on the *change* in selectivity from **16.31 to 14.72 pp** relative to predicting zero change. Among the 104 pairs with a measured change of at least 10 pp, the interaction model ranks **78** correctly and the additive model ranks **70** correctly. Each comparison uses measurements from the same paper. Several pairs can share reactions, and recorded conditions can omit experimental differences.

## Run it

Use Python 3.12 and download the [pinned ChemAgents CSV](https://raw.githubusercontent.com/chemagents/Mannich-dataset/9cbd97285d945c3131d460f7f1ad33b9e0be76ef/mannich_dataset/mannich_dataset.csv) before running these commands.

```sh
python -m pip install -r requirements.txt
python study.py mannich_dataset.csv
```

The script verifies the source checksum and runs offline from that CSV. It writes the figure, `results.json`, and two tables under `output/`. `predictions.csv` contains every out-of-fold prediction. `matched-catalyst-changes.csv` traces each contrast back to two source records. Source-row numbers are one-based and exclude the header.

## Model and validation

- Keep reactions with preformed imines in three catalyst families. Canonicalize the substrates and catalysts, and drop all records whose projected input tuple repeats. Fit the magnitude of enantiomeric excess, so a larger prediction means stronger selectivity. Product identity, yield, derived free energy and paper identifiers are excluded from the predictors.
- Use chirality-aware **RDKit Morgan count fingerprints** and molecular descriptors to measure similarity. Kernel ridge regression combines substrate and condition similarity with catalyst similarity. The interaction variant includes their product, so two catalysts can behave more similarly in one reaction context than another. Both catalyst-aware versions fit in the transformed coordinate `atanh(|ee| / 100)` and return predictions in percentage points.
- Use five fixed folds per split. The catalyst key is the charge-standardized parent with stereochemistry removed. The paper key is the DOI of the original experiment. Each grouping holds out its own unit, and the overlap counts in `results.json` show where the other unit is shared. The two grouped validations answer different questions.

The model settings were developed on catalyst-grouped folds of this same source, so these comparisons are retrospective. The results describe transfer within this curated data collection and include only the three sampled catalyst families.

## Sources

- Konstantin V. Vasechkin, Ilia D. Nikitin and Maxim V. Fedorov, *A curated comprehensive dataset of asymmetric organocatalytic Mannich reaction*, **Scientific Data** (2026). The ChemAgents data are CC BY 4.0. This study filters and standardizes the pinned release, then derives predictions, figures and matched comparisons from it. Individual source-paper DOIs are preserved in the output tables. [Paper](https://doi.org/10.1038/s41597-026-08287-9) · [Data repository](https://github.com/chemagents/Mannich-dataset/tree/9cbd97285d945c3131d460f7f1ad33b9e0be76ef) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- David Rogers and Mathew Hahn, *Extended-Connectivity Fingerprints*, **Journal of Chemical Information and Modeling** (2010). [Fingerprint paper](https://doi.org/10.1021/ci100050t) · [RDKit](https://www.rdkit.org/)

## Software license

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

The ChemAgents reaction records retain their CC BY 4.0 license. The output tables preserve the source-paper citations.
