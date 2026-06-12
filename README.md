[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20666508.svg)](https://doi.org/10.5281/zenodo.20666508)

# IHCA_ECG

Code for in-hospital cardiac arrest prediction from 12-lead ECG waveforms.

## 1D ECG CNN

The training code implements the manuscript method:

- 12-lead ECG input with channel-wise standardization.
- 8 one-dimensional residual blocks.
- Each residual block has 2 convolution layers, BatchNorm, ReLU, and a squeeze-and-excitation block.
- Convolution kernel length is 12.
- Channels follow `64*k`, where `k` starts at 1 and increases every 2 residual blocks.
- Downsampling is applied every 2 residual blocks, producing total temporal subsampling of `2^4`.
- SE reduction ratio is 16.
- Global average pooling, dropout, final fully connected layer, and sigmoid probability.
- Adam optimizer with learning rate `1e-4`, L2 weight penalty `1e-3`, 100 epochs, and best validation checkpoint saving.

## Installation

```bash
cd /Users/cyli/Documents/project/IHCA_ECG
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Format

Prepare split CSV files under `data_config/`:

- `train.csv`
- `val.csv`
- optional `test.csv`

Each CSV should contain:

- `pat_id`: patient identifier.
- `filename`: pickle filename under the ECG folder.
- `class`: binary label, where `1` means IHCA and `0` means non-IHCA.

Example:

```csv
pat_id,class,filename
P2140,0,P2140_226.pckl
```

Set the pickle folder in `data_config/config.json`:

```json
{
  "folder_path": "../ecg_pickles",
  "sig_len": 1250
}
```

Each `.pckl` file should contain a Python dictionary. The keys are integer lead indices `0` through `11`, and each value is a list of ECG voltage values for that lead.
Each lead is normalized independently, then cropped or zero-padded to `--sig-len` samples. The default is `1250`, corresponding to 500 Hz for 2.5 seconds.

## Train

```bash
python -m ihca_ecg.train \
  --data-config data_config \
  --output-dir runs/ecg_cnn \
  --epochs 100 \
  --batch-size 32 \
  --aug
```

The best checkpoint is saved as `runs/ecg_cnn/best_model.pt`. Training history is saved as `history.json`.

You can also override the pickle folder from the command line:

```bash
python -m ihca_ecg.train --data-config data_config --folder-path /path/to/pickle_ecg_folder
```
