# Visual Cortex Encoding Model

This repo contains a simple baseline **visual cortex encoding model**:

> Image → CNN (ResNet50) features → Linear readout → fMRI voxel responses

Currently it supports:
- Synthetic data (for debugging the pipeline)
- A basic image + voxel dataset interface
- A simple PyTorch training loop

## Project Structure

- `models/`
  - `cnn_encoder.py` – ResNet50-based feature extractor + encoding model
- `src/`
  - `dataset.py` – PyTorch Dataset for images + voxel responses
  - `train.py` – Training script
  - `eval.py` – basic correlation metric
- `data/`
  - `images/` – image stimuli
  - `voxels.npy` – fMRI voxel responses (not included in repo)

## Getting Started

```bash
git clone https://github.com/evanimenon/visual-cortex-encoder.git
cd visual-cortex-encoder
pip install -r requirements.txt
python -m src.train
