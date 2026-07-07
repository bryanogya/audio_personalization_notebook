# Multimodal Personalized EQ Prediction

This repository contains a notebook-based deep learning workflow for predicting personalized 6-band equalizer settings from audio content, device frequency response, and user preference vectors.

The project uses multimodal input data to estimate EQ gain values that compensate for device response while adapting the output toward a personalized target response.

## Project Overview

Personalized EQ prediction requires three sources of information:

- Audio content, represented by Mel-spectrogram features.
- Device frequency response, represented as a normalized 128-bin response curve.
- User preference, represented by a 3-dimensional vector for bass, mid, and treble preference.

The model predicts 6 EQ gain values at the following center frequencies:

| Band | Frequency |
| --- | --- |
| 1 | 60 Hz |
| 2 | 150 Hz |
| 3 | 400 Hz |
| 4 | 1000 Hz |
| 5 | 2400 Hz |
| 6 | 15000 Hz |

The predicted gains are then interpolated into a 128-bin frequency curve and added to the device response for spectral evaluation.

## Main Notebook

The main workflow is implemented in:

```text
Final_Project.ipynb
```

The notebook includes the full experiment pipeline:

1. Configuration
2. Audio preprocessing
3. Device response preprocessing
4. Harman target preprocessing
5. Synthetic user preference generation
6. Target EQ generation
7. Dataset creation
8. Train, validation, and test split
9. Multimodal model definition
10. Training
11. Testing and evaluation
12. Prediction
13. Worst prediction analysis
14. Ablation study
15. Baseline comparison
16. Visualization

## Features

- Mel-spectrogram audio feature extraction from GTZAN audio files.
- Device frequency response preprocessing from SquigLink text files.
- Harman target response interpolation.
- Synthetic user preference generation using Latin Hypercube Sampling and anchor profiles.
- Target EQ generation from audio characteristics, device compensation, and preference adjustment.
- Group-based train, validation, and test split to avoid audio file leakage.
- Multimodal model with Transformer audio encoder and MLP-based device and preference encoders.
- Combined objective function using MSE loss and spectral loss.
- Evaluation with MSE, MAE, RMSE, Spectral Convergence, and Log Spectral Distance.
- Baseline comparison against Zero EQ and Mean EQ.
- Ablation study across different modality combinations.
- Visualization for training history, prediction results, per-band error, correlation, baseline, ablation, and sensitivity analysis.

## Dataset

The project uses three main data sources:

| Data Source | Role | Format |
| --- | --- | --- |
| GTZAN audio dataset | Audio input | WAV |
| SquigLink device response | Device input | TXT |
| Harman target response | Reference target | TXT |
| Synthetic preferences | User preference input | NPY and CSV |

The notebook selects 30 audio files per genre. With 10 GTZAN genres, this gives 300 audio files.

After segmentation and splitting, the notebook output shows:

| Split | Samples | Unique Audio Files |
| --- | ---: | ---: |
| Train | 1889 | 210 |
| Validation | 405 | 45 |
| Test | 404 | 45 |

The split uses `GroupShuffleSplit` based on the original audio filename. This prevents the same original audio file from appearing in more than one split.

## Input and Target Format

Each training sample contains:

| Name | Shape | Description |
| --- | --- | --- |
| `audio` | `[1, 128, 259]` | Mel-spectrogram input |
| `device` | `[128]` | Device frequency response |
| `preference` | `[3]` | Bass, mid, and treble preference |
| `target_eq` | `[6]` | Target 6-band EQ gain |
| `target_curve` | `[128]` | Target EQ curve |
| `personalized_target` | `[128]` | Personalized target response |

## Preprocessing

### Audio

Audio files are converted into Mel-spectrogram features using:

| Parameter | Value |
| --- | ---: |
| Sample rate | 44100 Hz |
| Segment duration | 3 seconds |
| Overlap | 0.5 |
| Mel bands | 128 |
| FFT size | 2048 |
| Hop length | 512 |

The notebook saves the processed audio features as `.npy` files in:

```text
data/processed/audio/
```

The audio metadata is saved in:

```text
data/metadata/audio_metadata.csv
```

### Device Response

Device response text files are grouped by device name, averaged, normalized at 1 kHz, interpolated into 128 logarithmic frequency bins, smoothed, clipped, and saved as `.npy` files.

Output folder:

```text
data/processed/device/
```

### Harman Target

The Harman target is loaded from:

```text
data/raw/harman/Harman_Target.txt
```

It is normalized at 1 kHz and interpolated into the same 128-bin frequency grid.

Output file:

```text
data/processed/harman/harman_target.npy
```

### User Preference

The notebook generates 50 synthetic preference vectors with three dimensions:

```text
[bass, mid, treble]
```

The preference values are generated using Latin Hypercube Sampling and anchor profiles such as balanced, basshead, v-shape, mid-focused, treblehead, warm, and bright.

Output files:

```text
data/processed/preferences/user_preference.npy
data/metadata/preferences_metadata.csv
```

## Target EQ Generation

The target EQ is generated using three components:

1. User preference adjustment
2. Audio content adjustment
3. Device response compensation

The notebook starts from the Harman target response, then applies user preference changes to bass, mid, and treble regions. It also analyzes the Mel-spectrogram energy ratio to detect whether the audio is bass-heavy, bass-light, bright, or dark.

The final EQ curve is computed as:

```text
target_eq_curve = personalized_target - device_response
```

The curve is clipped to the range:

```text
-12 dB to 12 dB
```

Then the curve is sampled into 6 EQ bands.

## Model Architecture

The model is implemented as `MultimodalEQModel`.

### Audio Encoder

The audio encoder uses a Transformer-based architecture:

- Adaptive pooling to fixed time steps.
- Patch embedding using 2D convolution.
- Positional encoding.
- Transformer encoder layers.
- Mean pooling across sequence tokens.
- Linear projection and LayerNorm.

Main parameters:

| Parameter | Value |
| --- | ---: |
| Audio embedding dimension | 256 |
| Patch size | 16 |
| Number of attention heads | 8 |
| Number of Transformer layers | 4 |
| Dropout | 0.1 |

### Device Encoder

The device encoder is an MLP:

```text
128 -> 256 -> 128
```

It uses ReLU, dropout, and LayerNorm.

### Preference Encoder

The preference encoder is an MLP:

```text
3 -> 64 -> 128
```

It uses ReLU, dropout, and LayerNorm.

### Fusion Head

The model concatenates the enabled modality embeddings and passes them into a regression head:

```text
fusion_dim -> 256 -> 128 -> 64 -> 6
```

The output is the predicted 6-band EQ gain.

## Training Setup

The notebook trains the full model using:

| Parameter | Value |
| --- | ---: |
| Batch size | 16 |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| Maximum epochs | 100 |
| Early stopping patience | 10 |
| Gradient clipping | 1.0 |
| Optimizer | AdamW |
| Learning rate scheduler | ReduceLROnPlateau |
| Random seed | 42 |

The training objective combines EQ prediction loss and spectral loss:

```text
loss = 0.8 * MSE + 0.2 * SpectralLoss
```

The spectral loss is computed on the predicted response curve:

```text
predicted_response = device_response + interpolated_predicted_eq
```

It is compared against the personalized target response.

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/bryanogya/audio_personalization_notebook.git
cd multimodal-personalized-eq-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Main libraries used in the notebook:

```text
PyTorch
NumPy
Pandas
Librosa
SoundFile
SciPy
Scikit-learn
Matplotlib
tqdm
```

### 3. Open the notebook

```bash
jupyter notebook Final_Project.ipynb
```

Run the cells from top to bottom.

### 4. Regenerate processed data when needed

The preprocessing functions are included in the notebook, but they are commented by default. Run them only when the raw data is available and the processed files need to be regenerated.

```python
audio_metadata = preprocess_audio()
device_metadata = preprocess_devices()
harman_target = preprocess_harman()
user_preferences = save_user_preferences()
```

### 5. Train the model

Run:

```python
history = train_model()
```

The best checkpoint is saved to:

```text
checkpoints/full_model/best_model.pth
```

### 6. Evaluate the model

Run:

```python
validate_model()
```

The notebook saves:

```text
checkpoints/full_model/test_results.npz
checkpoints/full_model/test_metrics.json
```

### 7. Run prediction

Example:

```python
run_prediction(
    audio_path="data/processed/audio/sample_0001.npy",
    device_path="data/processed/device/7Hz Salnotes Zero.npy",
    preference_path="data/processed/preferences/user_preference.npy",
    preference_index=0,
)
```

Example output from the notebook:

| Frequency | Predicted Gain |
| --- | ---: |
| 60 Hz | -4.3633 dB |
| 150 Hz | -6.3326 dB |
| 400 Hz | -0.5734 dB |
| 1000 Hz | 0.0542 dB |
| 2400 Hz | -1.5932 dB |
| 15000 Hz | -2.4663 dB |

## Evaluation Metrics

The notebook evaluates the model using:

| Metric | Description | Direction |
| --- | --- | --- |
| MSE | Mean Squared Error for EQ gains | Lower is better |
| MAE | Mean Absolute Error for EQ gains | Lower is better |
| RMSE | Root Mean Squared Error for EQ gains | Lower is better |
| SC | Spectral Convergence on response curves | Lower is better |
| LSD | Log Spectral Distance on response curves | Lower is better |

## Full Model Result

Test result from the notebook:

| Metric | Value |
| --- | ---: |
| Test Loss | 0.9535 |
| Test MSE | 0.2576 |
| Test MAE | 0.3977 dB |
| Test RMSE | 0.5076 dB |
| Test Spectral Loss | 3.7372 |
| Spectral Convergence | 0.5449 |
| Log Spectral Distance | 3.1924 |

Per-band test error:

| Band | MAE | RMSE |
| --- | ---: | ---: |
| 60 Hz | 0.4607 dB | 0.5592 dB |
| 150 Hz | 0.5010 dB | 0.6360 dB |
| 400 Hz | 0.2973 dB | 0.3652 dB |
| 1000 Hz | 0.2814 dB | 0.3812 dB |
| 2400 Hz | 0.4063 dB | 0.4880 dB |
| 15000 Hz | 0.4395 dB | 0.5583 dB |

## Baseline Comparison

The notebook compares the proposed model with Zero EQ and Mean EQ.

| Model | MSE | MAE | RMSE | SC | LSD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero EQ | 18.4701 | 3.2245 | 4.2711 | 0.7271 | 4.2207 |
| Mean EQ | 7.9776 | 2.1096 | 2.8044 | 0.6487 | 3.8161 |
| Proposed Model | 0.2576 | 0.3977 | 0.5076 | 0.5449 | 3.1924 |

MAE improvement:

| Comparison | Improvement |
| --- | ---: |
| Proposed Model vs Zero EQ | 87.67% |
| Proposed Model vs Mean EQ | 81.15% |

## Ablation Study

The ablation study evaluates the contribution of each modality.

| Model Variant | Input Used |
| --- | --- |
| Audio Only | Audio |
| Audio + Device | Audio and device response |
| Audio + Preference | Audio and user preference |
| Device + Preference | Device response and user preference |
| Full Model | Audio, device response, and user preference |

Ablation result from the notebook:

| Model | MSE | MAE | RMSE | SC | LSD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audio Only | 8.0053 | 2.1095 | 2.8089 | 0.6577 | 3.8659 |
| Audio + Device | 3.0630 | 1.3815 | 1.7439 | 0.6044 | 3.5642 |
| Audio + Preference | 5.4241 | 1.6407 | 2.3062 | 0.6125 | 3.5854 |
| Device + Preference | 0.3184 | 0.4362 | 0.5612 | 0.5504 | 3.2307 |
| Full Model | 0.2709 | 0.3911 | 0.5154 | 0.5389 | 3.1636 |

The Full Model gives the lowest MSE and MAE in the ablation experiment.

## Visualization Outputs

The notebook generates figures for:

| Analysis | Output Folder |
| --- | --- |
| Training history | `outputs/figures/full_model/` |
| Prediction plots | `outputs/figures/full_model/` |
| Dataset frequency response | `outputs/figures/dataset/` |
| Per-band error | `outputs/figures/full_model/` |
| Scatter plots | `outputs/figures/scatter/` |
| Error histogram | `outputs/figures/histogram/` |
| Correlation matrix | `outputs/figures/correlation/` |
| Baseline comparison | `outputs/figures/baseline/` |
| Ablation comparison | `outputs/figures/ablation/` |
| Sensitivity analysis | `outputs/figures/sensitivity/` |

Important generated files include:

```text
outputs/figures/full_model/history_loss.png
outputs/figures/full_model/history_mse.png
outputs/figures/full_model/history_mae.png
outputs/figures/full_model/history_spectral_loss.png
outputs/figures/full_model/history_sc.png
outputs/figures/full_model/history_lsd.png
outputs/figures/full_model/per_band_mae.png
outputs/figures/full_model/per_band_rmse.png
outputs/figures/baseline/mae_baseline_comparison.png
outputs/figures/ablation/mae_ablation_comparison.png
outputs/figures/sensitivity/preference_sensitivity_bass.png
outputs/figures/sensitivity/preference_sensitivity_mid.png
outputs/figures/sensitivity/preference_sensitivity_treble.png
outputs/figures/sensitivity/device_sensitivity.png
```

## Project Structure

```text
multimodal-personalized-eq-prediction/
├── data/
│   ├── raw/
│   │   ├── audio/
│   │   ├── device/
│   │   └── harman/
│   ├── processed/
│   │   ├── audio/
│   │   ├── device/
│   │   ├── harman/
│   │   └── preferences/
│   ├── metadata/
│   └── splits/
│
├── checkpoints/
│   ├── full_model/
│   ├── baseline/
│   └── ablation/
│
├── outputs/
│   └── figures/
│       ├── full_model/
│       ├── dataset/
│       ├── scatter/
│       ├── histogram/
│       ├── correlation/
│       ├── baseline/
│       ├── ablation/
│       └── sensitivity/
│
├── Final_Project.ipynb
├── requirements.txt
└── README.md
```

## Key Findings

- The proposed model achieves 0.3977 dB MAE on the test set.
- The proposed model reduces MAE by 87.67% compared with Zero EQ.
- The proposed model reduces MAE by 81.15% compared with Mean EQ.
- The Full Model gives the best result in the ablation study.
- Device response and user preference are highly important because the Device + Preference variant performs close to the Full Model.
- The 1000 Hz band has the lowest MAE at 0.2814 dB.
- The 150 Hz band has the highest MAE at 0.5010 dB.
- LSD improves compared with the baselines, but the improvement is limited because the model predicts only 6 EQ gain values while spectral metrics are computed on the interpolated 128-bin response curve.

## Limitations

- User preferences are synthetic, not collected from real listening tests.
- The target EQ is generated from rule-based logic, not from real user-selected EQ labels.
- The model predicts 6 EQ bands, so it cannot represent fine-grained frequency response details directly.
- Spectral evaluation uses interpolated response curves, which can be more sensitive than the 6-band output space.
- The notebook workflow is designed for experimentation and reporting, not yet as a packaged command-line application.

## Author

- Bryan Ogya Kusuma
- Ahmad Ghifari Ramadhani
- Muhammad Alvarezi Usamah

## Important Links

- Repository: https://github.com/bryanogya/multimodal-personalized-eq-prediction
- GTZAN Dataset: https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification
- SquigLink: https://squig.link/

## License

This project is intended for academic and research purposes.
