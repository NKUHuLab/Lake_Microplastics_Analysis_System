# Lake Microplastics Analysis System

Analysis code for *Estimating the global lake microplastic reservoir links intensive aquaculture to freshwater species threats*.

Download the study files from [Zenodo](https://doi.org/10.5281/zenodo.24837452). Follow the README and file index in that record to assemble the data directories. Its data dictionary defines the fields, units and model outputs. In the commands below, replace `/path/to/archive` with the directory that contains `data/` and `source_data/`.

## Python

The reference environment uses Python 3.12.3.

```sh
python -m pip install -r environment/requirements.txt
python demo/run_demo.py --data-dir "/path/to/archive/data" --source-data-dir "/path/to/archive/source_data" --output-dir outputs/verification
```

The demo writes `verification_summary.json` and intermediate tables. It checks the water and biota compilations, fits the 18 GAM curves for Fig. 2b, fits the country-level fisheries regressions, and runs the two-box residence-time calculation. It also summarizes the archived spatial predictions, species exposure indices and mitigation outputs. The workbook checks use `--source-data-dir` or the `source_data/` directory next to `data/`. Use that option to point to a separate folder of Source Data workbooks.

For pathway attribution, `--summarize-archived` reads the 10,000 draws used in the paper. The default command draws a new set of samples with the seed in `model_config.json`. The archived and resampled fisheries medians are 15.47% and 15.49%, respectively.

## R

The reference estimates use R 4.3.2. Package versions are listed in [environment/r_packages.txt](environment/r_packages.txt).

```r
install.packages(c("tidyverse", "glmmTMB", "broom.mixed", "segmented", "patchwork"))
```

```sh
Rscript demo/run_biota_demo.R "/path/to/archive/data" outputs/biota-primary
Rscript code/05_species_exposure_biota/biota_zinb_glmm.R "/path/to/archive/data" outputs/biota-sensitivity
Rscript code/04_fishery_association/fishery_breakpoint_analysis.R "/path/to/archive/data" outputs/fishery
Rscript code/04_fishery_association/taxonomic_glm_analysis.R "/path/to/archive/data" outputs/fishery
```

The biota scripts fit the ingestion models in Fig. 4f, Extended Data Fig. 5 and Supplementary Tables 12–16. The fisheries scripts fit the national breakpoints in Fig. 3a–b and plot the archived taxon-level coefficients in Fig. 3c–d.

## Analysis modules

| Module | Entry points and inputs |
| --- | --- |
| [Global modelling](code/01_global_modeling/) | `train_and_predict_rf.py` fits the random forest from a training CSV. `grouped_cv_and_sensitivity.py` also takes the study and sampling metadata and a table of lake centroids. `extrapolation_and_uncertainty.py` uses the training and prediction matrices. The prediction and extrapolation scripts can summarize the archived CSVs with `--summarize-archived`. |
| [Pathway attribution](code/02_pathway_attribution/) | `run_pathway_monte_carlo.py --input-dir /path/to/archive/data/module_inputs/pathway_attribution`. |
| [Hydrology](code/03_hydrology_dynamics/) | `hydrology_glm_gam.py --source-data-fig2` fits the curves in Fig. 2b. Supply the training predictor matrix with `--input-csv` to fit the interaction models in Fig. 2a. `two_box_model.py` runs the residence-time ensemble and calculates the flux partition in Extended Data Fig. 3. |
| [Fisheries](code/04_fishery_association/) | `osm_proxy_validation.py --osm-csv` summarizes the per-lake OpenStreetMap proxy. Supply the site-level matched table with `--matched-csv` for study-clustered bootstrap intervals for Spearman's rank correlation. |
| [Species exposure and ingestion](code/05_species_exposure_biota/) | `species_exposure_metrics.py --risk-csv` summarizes the archived lake-level indices. The module also contains the polygon-overlay function for source geometries. |
| [Mitigation](code/06_mitigation_optimization/) | `mitigation_summary_stats.py` reads the archived concentration changes, risk scores and portfolio geometries. `ga_mitigation_optimizer.py` additionally requires Geatpy, the fitted model and the lake constraint matrix. |

The holdout and grouped cross-validation scripts save sample counts and paired observed and predicted log concentrations. Use `--help` on the Python analysis scripts for argument names. Full model refits and spatial overlays require assembled inputs, including the historical 22-predictor training and global prediction matrices. The archive supplies the resulting predictions and indices. The input sources below cover the upstream data used in these analyses.

## Upstream data

- Lake and watershed features and wastewater infrastructure. [HydroSHEDS](https://www.hydrosheds.org/products)
- Population, land cover, precipitation and roads. [LandScan](https://landscan.ornl.gov/) · [ESA CCI Land Cover](https://climate.esa.int/en/projects/land-cover/data/) · [WorldClim](https://worldclim.org/) · [GRIP](https://www.globio.info/download-grip-dataset)
- Economic and fisheries predictors. [Gridded real GDP](https://doi.org/10.1038/s41597-022-01322-5) · [Agricultural GDP](https://doi.org/10.57966/0j71-8d56) · [FAO Global Production](https://www.fao.org/statistics/data-collection/fishery-and-aquaculture/en) · [OpenStreetMap](https://www.openstreetmap.org/)
- Plastic and road-wear emissions. [Macroplastic inventory](https://doi.org/10.1038/s41586-024-07758-6) · [Tyre and brake wear](https://doi.org/10.5061/dryad.qrfj6q5bx)
- Species ranges and traits. [IUCN Red List spatial data](https://www.iucnredlist.org/resources/spatial-data-download) · [FishBase](https://fishbase.se/search.php) · [Avian Diet Database](https://doi.org/10.5281/zenodo.5523102)

## Licence

The analysis code is distributed under the [MIT License](LICENSE). The study archive lists the applicable data terms and third-party attributions.
