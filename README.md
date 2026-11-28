# Retinal fundus analysis for diabetic retinopathy (DR) screening support

Classical image-processing pipeline (no GPU needed): enhancement -> vessel segmentation ->
optic-disc localisation -> red-lesion (microaneurysm/haemorrhage) and exudate detection ->
feature extraction -> triage grade. **Research / education only, not a medical device.**

```bash
pip install -r requirements.txt
python dr_fundus.py demo                          # synthetic image, no dataset required
python dr_fundus.py analyze path/to/img_or_folder --out results
```

## Datasets
| Dataset | Use here | Command |
|---|---|---|
| DRIVE (Kaggle: "DRIVE: Digital Retinal Images for Vessel Extraction") | vessel segmentation accuracy | `python dr_fundus.py eval-drive --images DRIVE/training/images --gt DRIVE/training/1st_manual --masks DRIVE/training/mask` |
| APTOS 2019 (Kaggle: aptos2019-blindness-detection) | DR grade (0-4) classifier | `python dr_fundus.py train-aptos --csv train.csv --images train_images --workers 8` then `analyze ... --model dr_model.joblib` |
| Messidor / Messidor-2 | external test set: run `analyze` on the images, compare to its grades | `analyze` |

Images are matched to ground truth by their leading number (`21_training.tif` <-> `21_manual1.gif`).

## Outputs per image (`results/`)
`*_panel.png` (overview figure), `*_vessels.png`, `*_red_lesions.png`, `*_exudates.png`,
`*_enhanced.png`, `*_report.json` (features, lesion list, grade, quality warnings).

## Method summary
1. **Pre-processing** - FOV mask; illumination correction on the green channel; CLAHE; Ben Graham colour normalisation.
2. **Vessels** - multi-scale Frangi vesselness (scales tied to FOV size), hysteresis threshold, removal of compact blobs.
3. **Optic disc** - brightness x vessel-convergence, refined by region growing; excluded from lesion search.
4. **Red lesions** - black-hat on the green channel, vessels masked out, shape filtering; small = MA, large = haemorrhage.
5. **Exudates** - difference to large median background, hysteresis threshold, vessels/disc masked out.
6. **Grading** - uncalibrated rule-based triage, or a RandomForest on the 16 handcrafted features trained on APTOS.

## Limitations (please read)
- Thresholds were only sanity-checked on a synthetic image (no dataset access in the build environment). Run `eval-drive` and tune `Config` (`vessel_low/high`, `red_k`, `bright_k`) on real data before trusting numbers.
- Expect false positives from vessel remnants, and cotton-wool spots, drusen, reflexes are not handled; neovascularisation (proliferative DR) is not detected.
- Handcrafted-feature classifiers typically reach modest APTOS kappa; for state-of-the-art grading, fine-tune a CNN (e.g. EfficientNet) on the `*_enhanced.png` images and use this pipeline for explainable vessel/lesion overlays.
- Not clinically validated. Outputs must not be used for diagnosis or treatment decisions.
