# Seg2Pick

Seg2Pick is a seismic time-frequency segmentation workflow for detecting and labeling resonance-like earthquake signals from spectrogram data. This repository contains the local training, labeling, and prediction scripts used in the Seg2Pick workflow.

The repository is organized around four main steps:

1. Install the environment.
2. Label spectrogram data.
3. Train the segmentation model.
4. Test the trained model.

Large runtime assets are not stored directly in Git. Download the trained checkpoint and demo data from the GitHub Release page:

```text
https://github.com/gaka2012/Seg2Pick/releases/tag/v1.0.0
```

Expected release assets:

```text
best_model.ckpt
data.zip
```

## Repository Structure

```text
Seg2Pick/
|-- my_model_train.py          # Model training entry point
|-- predict_process.py         # Prediction and result plotting workflow
|-- label_data.py              # Interactive labeling workflow
|-- functions.py               # Shared helper functions
|-- reverb-main/               # Local reverb package used by this project
`-- README.md                  # This file
```

After downloading and extracting the release data, the project also expects directories such as:

```text
data/
best_model/
checkpoints/
logs/
wandb/
```

These directories are ignored by Git because they contain large data, model checkpoints, or runtime logs.

## 1. Installation

Clone the repository:

```bash
git clone https://github.com/gaka2012/Seg2Pick.git
cd Seg2Pick
```

Create and activate the Conda environment:

```bash
conda env create -f reverb-main/environment.yml
conda activate Seg2Pick
```

Expose the local `reverb` source tree to Python:

```bash
export PYTHONPATH=$PWD/reverb-main/src:$PYTHONPATH
```

Verify that `reverb` can be imported:

```bash
python -c "import reverb; print(reverb.__file__)"
```

If the environment is missing optional dependencies used by the local scripts, install them manually:

```bash
pip install torchinfo torcheval obspy -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Download the release assets and place them in the project root:

```text
best_model.ckpt
data.zip
```

Extract the demo data:

```bash
unzip data.zip
```

If needed, place the checkpoint under the path expected by `predict_process.py`:

```text
best_model/checkpoints/my_model/run_0/best_model.ckpt
```

## 2. Label Data

The labeling workflow is implemented in:

```bash
python label_data.py
```

This script is used to create or refine rectangular labels on spectrogram images. It is an interactive labeling tool, not the training script and not the prediction script.

Main purpose:

- Load pre-generated spectrogram H5 files.
- Load matching sliced waveform files.
- Estimate an initial bounding box from time-frequency energy statistics.
- Let the user manually adjust the time and frequency boundaries.
- Save the final label coordinates.

Expected input:

```text
data/label_data/                         # Raw mseed and RESP files, if regenerating H5 files
data/0-SJ01/0_Specs_data/*.h5            # Pre-generated spectrogram H5 files
data/0-SJ01/0_Slice_st_data/*.mseed      # Matching sliced waveform files
data/0-SJ01/0_Spec_plot/*.png            # Optional PNG files used to choose samples for labeling
```

Main output:

```text
fixed_points.txt
day_<index>_annotated.svg
```

Current workflow:

1. Define spectrogram parameters, including 10-minute slices and the output shape `(399, 468)`.
2. Optionally generate spectrogram H5 files from raw mseed and RESP files.
3. Load existing spectrogram H5 files from `data/0-SJ01/0_Specs_data`.
4. Load matching sliced mseed files from `data/0-SJ01/0_Slice_st_data`.
5. Use existing PNG files in `data/0-SJ01/0_Spec_plot` to decide which images need labels.
6. Estimate an initial earthquake box from column and row energy statistics.
7. Use the interactive figure to fix the X range and Y range.
8. Append the final label coordinates to `fixed_points.txt`.

If the H5 files already exist, keep the H5-generation lines commented:

```python
#generate_h5(mseed_files,resp_data_path,specs,spec_data_dir,st_out_dir,datetimes)
#exit()
```

If starting from raw mseed data, enable this preprocessing block first, run the script once to generate H5 files, then disable it again before interactive labeling.

## 3. Train Model

The training workflow is implemented in:

```bash
python my_model_train.py
```

Before running training, activate the environment and set `PYTHONPATH`:

```bash
conda activate Seg2Pick
export PYTHONPATH=$PWD/reverb-main/src:$PYTHONPATH
python my_model_train.py
```

Expected training input:

```text
my_model_train.py
reverb-main/src/reverb/
reverb-main/src/reverb/training/dataloaders.py
reverb-main/src/reverb/training/pl_models.py
data/train/training_label.json
data/train/288/0_Specs_data/*.h5
```

The file `data/train/training_label.json` is a COCO-style annotation file. Its `images[*].file_name` entries point to the spectrogram H5 files used by the training dataset.

Each H5 file is expected to contain:

```text
spectrogram_array
```

Training summary:

1. Read `data/train/training_label.json`.
2. Shuffle the sample indices using multiple random seeds.
3. Split data into train, validation, and test subsets.
4. Load H5 spectrogram arrays with `RawDataDataset`.
5. Generate binary masks from the COCO annotations.
6. Normalize spectrogram values with `ClipZeroOneScaler(-250, -150)`.
7. Train a `segmentation_models_pytorch.Unet` model with a `resnet18` encoder.
8. Use two output classes: background and target signal.
9. Log validation and test IoU during training.
10. Save the best checkpoint according to validation loss.

Current output paths:

```text
checkpoints/<run_name>/init.ckpt
checkpoints/<run_name>/best_model.ckpt
logs/no_imagenet_1/version_*/metrics.csv
wandb/offline-run-*/
```

Notes:

- The current script loops over several random seeds with `for xx in range(1, 6)`.
- The run names are generated as `no_imagenet_model_<id>`.
- Check the run name before training if you want to avoid overwriting old checkpoints.
- The model definition uses `encoder_weights='imagenet'`, but the encoder parameters are reset afterward, so the actual experiment behaves like random initialization.

Quick data check:

```bash
find data/train/288/0_Specs_data -maxdepth 1 -type f -name '*.h5' | wc -l

python - <<'PY'
import json, os

with open("data/train/training_label.json") as f:
    labels = json.load(f)

missing = [
    image["file_name"]
    for image in labels["images"]
    if not os.path.exists(image["file_name"])
]

print("images:", len(labels["images"]))
print("annotations:", len(labels["annotations"]))
print("missing h5:", len(missing))
print(missing[:5])
PY
```

## 4. Test Model

The prediction and plotting workflow is implemented in:

```bash
python predict_process.py
```

Before running prediction:

```bash
conda activate Seg2Pick
export PYTHONPATH=$PWD/reverb-main/src:$PYTHONPATH
python predict_process.py
```

Expected model checkpoint:

```text
best_model/checkpoints/my_model/run_0/best_model.ckpt
```

Expected prediction input:

```text
data/test/<YYYY.JJJ>.CHZ/0_Specs_data/*.h5
```

Main output:

```text
data/my_model_result/<YYYY.JJJ>.CHZ/*.h5
data/result_figure/<YYYY.JJJ>.CHZ/*.png
```

Current prediction workflow:

1. Define one or more target Julian days, for example `2022.263`.
2. Skip raw mseed preprocessing if spectrogram H5 files already exist.
3. Run the trained Seg2Pick model on `data/test/<YYYY.JJJ>.CHZ/0_Specs_data`.
4. Save predicted mask H5 files under `data/my_model_result/<YYYY.JJJ>.CHZ`.
5. Plot the original spectrogram with predicted boxes overlaid.

The optional preprocessing block in `predict_process.py` can be enabled if starting from raw mseed data. It can:

- Merge raw mseed files.
- Slice waveform data.
- Generate spectrogram H5 files.
- Prepare CHZ-only or all-component data.

For normal prediction using existing H5 files, keep:

```python
flag_combinations = []
```

Then the active workflow is:

```python
predict_data(julday_str, cha_name_list)
predict_plot_2_figure(julday_str)
```

## GitHub Asset Policy

The Git repository should contain code and documentation only. Large files should stay out of Git and be distributed through GitHub Releases.

Keep these files and directories ignored:

```text
data/
best_model/
checkpoints/
logs/
wandb/
*.ckpt
*.h5
*.mseed
*.zip
```

Recommended layout:

```text
GitHub repository:
  source code, README, environment files, small configuration files

GitHub Release:
  best_model.ckpt, data.zip, optional demo data
```

## Citation

If you use this repository in your work, please cite the Seg2Pick project and the original Reverb codebase where appropriate.
