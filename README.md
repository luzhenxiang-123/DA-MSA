# DA-MSA
# Title
DA-MSA: A Density-Aware and Asymmetric Framework for Multimodal Sentiment Analysis

# Description
This repository contains the official PyTorch implementation and the experimental data processing scripts for the DA-MSA framework. The model addresses information density heterogeneity in multimodal sentiment analysis through an asymmetric Up-Down structure and Cross-Diffusion Attention mechanism.

# Dataset Information
The experiments are conducted on four public third-party datasets. You can obtain the raw data and pre-extracted features from their official repositories:
* **CMU-MOSI & CMU-MOSEI**: Monologue video clips annotated with continuous sentiment intensity. Available via the [CMU-Multimodal Data SDK](https://github.com/A2Zadeh/CMU-MultimodalSDK).
* **CH-SIMS**: Chinese multimodal sentiment analysis dataset with fine-grained annotations. Available via the [MMSA Repository](https://github.com/thuiar/MMSA).
* **MELD**: Multiparty dialogue dataset annotated with discrete emotion labels. Available via the [MELD Official Repository](https://github.com/declare-lab/MELD).

# Code Information
* `train.py`: Main script to train the DA-MSA model.
* `models/`: Directory containing the implementation of the DAMF module and Cross-Diffusion Attention.
* `data_loader.py`: Scripts for loading and aligning the multimodal features.

# Usage Instructions
1. Clone this repository to your local machine.
2. Download the pre-extracted features for the datasets and place them in the `/data` directory.
3. Run the training script:
   `python train.py --dataset mosi --batch_size 32 --lr 1e-6`

# Requirements
* Python 3.8+
* PyTorch 2.0+
* CUDA 12.4
* Transformers (HuggingFace)

# Methodology
The data processing involves extracting text features using BERT (bert-base-uncased/bert-base-chinese) and loading pre-extracted visual and acoustic features. The DA-MSA aligns these heterogeneous features asymmetrically before synthesizing them via a diffusion-based attention mechanism.

# Citations
If you use this code or DA-MSA framework, please cite the associated paper. 
(Add paper citation here once published)

# License & Contribution Guidelines
This project is licensed under the MIT License.













