# Time-Series Forecasting Pipeline

**Roll Number:** 102303303  

## Project Overview
This repository contains a time-series forecasting pipeline built from scratch using PyTorch. The project predicts future sequences based on historical data windows, implementing a custom recurrent model and a baseline Multi-Layer Perceptron (MLP). 

Models were trained and evaluated on two datasets:
1. **Kaggle Electricity Production Dataset**
2. **Apple Stock Prices (AAPL)**

## Mandatory Parameters
Network and window parameters were explicitly derived from my roll number (102303303):
- **Window Size:** 13 `(Sum of digits: 15 % 10 + 8)`
- **Prediction Horizon:** 1 `(Last 2 digits: 03 % 3 + 1)`
- **Hidden Size:** 14 `(First 3 digits: 102 % 16 + 8)`
- **Model Assignment:** Custom GRU `(Last digit 3 is ODD)`

## Models Implemented
- **Custom GRU:** Built entirely from scratch using PyTorch linear layers (no `nn.GRU`). Features manually implemented Update and Reset gates to manage sequence memory over the 13-step window.
- **MLP Baseline:** A standard feed-forward network that flattens the sequence window to process temporal data without sequential memory.
- **Comparisons:** PyTorch's built-in LSTM and Transformer models are included in the evaluation loop for architectural comparison.

## Ablation Study
An ablation study evaluates the Custom GRU against alternative window sizes (6, 13, and 26). The results demonstrated that while a shorter window of 6 lacked sufficient context (highest error), expanding the window to 26 provided the GRU with enough historical data to lower the MSE significantly compared to the assigned baseline of 13.