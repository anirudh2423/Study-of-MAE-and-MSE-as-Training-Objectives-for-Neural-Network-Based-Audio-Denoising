# Study of MAE and MSE as Training Objectives for Neural Network Based Audio Denoising

This project investigates the distinct effects of Mean Absolute Error (MAE) and Mean Squared Error (MSE) loss functions when optimizing deep neural networks for single-channel audio denoising.

## Mathematical Formulation

The core objective is to recover a clean signal $x \in \mathbb{R}^T$ from a noisy observation $y = x + n$, where $n$ represents additive noise. We approximate the clean signal using a neural network function $f_\theta(y)$ parameterized by $\theta$.

The training process involves minimizing a loss function $\mathcal{L}$ over a dataset of $N$ pairs. We investigate two distinct objectives:

### 1. Mean Absolute Error (L1 Norm)
MAE promotes sparsity in the error signal and is known to be robust against outliers. The objective is defined as:

$$
\mathcal{L}_{MAE} = \frac{1}{N \cdot T} \sum_{i=1}^{N} \sum_{t=1}^{T} | x_t^{(i)} - f_\theta(y_t^{(i)}) |
$$

### 2. Mean Squared Error (L2 Norm)
MSE minimizes the variance of the error and corresponds to the Maximum Likelihood Estimation (MLE) under the assumption of Gaussian noise. The objective is defined as:

$$
\mathcal{L}_{MSE} = \frac{1}{N \cdot T} \sum_{i=1}^{N} \sum_{t=1}^{T} ( x_t^{(i)} - f_\theta(y_t^{(i)}) )^2
$$

## Project Architecture

The denoising model is implemented as a feed-forward deep neural network with an Encoder-Bottleneck-Decoder structure.

-   **Input**: Frame-based magnitude vectors (dim=512)
-   **Architecture**: Fully Connected (Linear) layers with Layer Normalization and ReLu activations.
-   **Optimization**: Adam optimizer with `ReduceLROnPlateau` scheduling.

## Experimental Results and Evaluation

The repository includes a rigorous evaluation pipeline to quantify the performance differences between the two objectives.

### Metrics
We utilize a framewise MAE improvement metric to evaluate test set performance equivalent to:

$$
\text{Improvement} (\%) = \frac{\mu_{noisy} - \mu_{denoised}}{\mu_{noisy}} \times 100
$$

where $\mu$ denotes the mean absolute difference from the ground truth clean signal across the test set.

### Visual Analysis

#### Training Convergence
The following plot typically illustrates the training and validation loss trajectories. Note the difference in convergence speed between the two objectives.

![Training Loss Curve](loss_curve.jpg)

#### Learning Rate Schedule
ADAM optimizer adjustment over epochs using `ReduceLROnPlateau`.

![Learning Rate Schedule](lr_curve.jpg)

#### Quantitative Comparison
A side-by-side comparison of the final model performance across multiple metrics.

![MAE vs MSE Comparison](final_comparison.png)

### Key Observations
*   **MAE optimization** typically results in reconstructed signals where the error distribution is Laplacian. This often preserves edges (transients in audio) better but may result in musical noise artifacts if not carefully regularized.
*   **MSE optimization** forces the error towards zero more aggressively for large deviations but tolerates many small errors, often leading to a smoother residual noise floor but potentially "muffled" high-frequency components.

## Repository Structure

*   `train_denoiser.py`: Main entry point for training. Includes the `AudioDenoiser` model and `AudioDenoiserTrainer`.
*   `audio_preprocessing.py`: Handles dataset preparation, zipping, and normalization into memory-mapped arrays (`.npy`).
*   `visualize_metrics.py`: Generates comparative plots (Loss curves, MAE vs MSE histograms).
*   `REPORT_DSP.pdf`: Full technical report detailing the theoretical background and extensive result analysis.

## Usage

### 1. Preprocessing
Prepare the dataset for efficient training. This script extracts raw WAV files and converts them into memory-mapped NumPy arrays.
```bash
python audio_preprocessing.py
```

### 2. Training
Train the model using the default configuration detailed in `CONFIG`. To switch between MAE and MSE, modify the criterion in the trainer class.
```bash
python train_denoiser.py
```

### 3. Analysis
Generate visual comparisons of the training trajectory and final test metrics.
```bash
python visualize_metrics.py
```
