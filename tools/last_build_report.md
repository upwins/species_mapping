# Build report

- Building delivery repo at: /home/user/upwins-hsi-preprocessing

- Transforming notebooks:
-   01_calibrate_cal_panels.ipynb
-   02_convert_to_reflectance.ipynb
-   03_create_training_rois.ipynb
-   notebooks/legacy/train_apply_lda_model.ipynb (legacy banner added)
- 
Support code (repo root, imported directly by the notebooks):
-   utils.py
-   hsiViewer/ (5 files)
- 
Cleaned batch script:
-   scripts/batch_convert_reflectance.py (was atmospheric_compensation.py)
- 
Calibration data (committed so nb 02-03 reproduce):
-   data/calibration/cal_tarp_spectra.sli
-   data/calibration/cal_tarp_spectra.hdr
-   data/calibration/CalPanels.pkl
-   data/calibration/panel_low_spectra.npy
-   data/calibration/panel_mid_spectra.npy
-   data/calibration/gain.npy
-   data/calibration/offset.npy
- 
Scaffold:
-   config.yaml
-   requirements.txt
-   .gitignore
-   README.md
-   CITATION.cff
-   LICENSE
-   data/README.md
-   data/sample/README.md
-   .devcontainer/ (copied)
