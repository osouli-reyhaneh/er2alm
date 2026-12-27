# ER2ALM: Enhanced Recommendation Systems with Retrieval-Augmented LLM

A PyTorch baseline implementation inspired by the concepts of the paper:
"Enhanced Recommendation Systems with Retrieval-Augmented Large Language Model" (JAIR 2025)
Authors: Chuyuan Wei, Ke Duan, Shengda Zhuo, Hongchun Wang, Shuqiang Huang, Jie Liu
DOI: https://doi.org/10.1613/jair.1.17809

---

## Conceptual Framework

Modern recommender systems suffer from cold start, data sparsity, and noisy auxiliary signals. ER2ALM addresses these challenges through three core components:

1. Retrieval-Augmented Profiling: Dynamically retrieves historical user interactions to uncover implicit intents.
2. Side-Information Expansion: Leverages language representations to augment sparse item attributes.
3. Noise-Reduction / Denoising Gate: Applies adaptive gating between intrinsic embeddings and augmented signals to prevent hallucinated or irrelevant side information from degrading recommendation quality.

---

## Repository Structure

er2alm_project/
├── data/
│   └── u.data                  # MovieLens 100K ratings dataset
├── src/
│   ├── er2alm.py               # Core architecture (Embeddings, RAG expansion, Denoise filter)
│   └── train_eval.py           # Data loader, training loop, leave-one-out ranking evaluation
├── checkpoints/
│   └── er2alm_weights.pt       # Trained model weights
├── requirements.txt            # Dependencies
├── .gitignore
└── README.md

---

## Model Architecture (src/er2alm.py)

- Base Embeddings: 64-dimensional user and item representations.
- RAG Expansion Module: Multi-layer non-linear transformation simulating semantic feature expansion.
- Denoising Filter:
  g = sigmoid(W * [e_base || e_aug] + b)
  e_final = g * e_aug + (1 - g) * e_base
- Predictor: Fully connected projection layer outputting click-through preference logits.

---

## Reproduction & Setup

### 1. Requirements
pip install -r requirements.txt

### 2. Dataset Setup
Place u.data from MovieLens 100K inside the data/ folder:
Shape: 943 users, 1682 items, 100,000 interactions

### 3. Run Training & Evaluation
python src/train_eval.py

---

## Experimental Evaluation (MovieLens 100K)

### Protocol
- Split Scheme: Temporal Leave-One-Out (latest interaction per user held out for test; previous interactions used for training).
- Ranking Evaluation: For each test user, the ground-truth item is ranked against 99 randomly sampled negative items.
- Metrics: Hit Ratio @ 10 (Hit@10), Normalized Discounted Cumulative Gain @ 10 (NDCG@10).

### Training Progression

| Epoch | BCE Loss | Hit@10 | NDCG@10 |
| :---: | :---: | :---: | :---: |
| 01 | 0.4436 | 0.2110 | 0.1035 |
| 02 | 0.3880 | 0.2004 | 0.0965 |
| 03 | 0.3716 | 0.1813 | 0.0893 |
| 04 | 0.3626 | 0.1771 | 0.0873 |
| 05 | 0.3573 | 0.1686 | 0.0813 |

Best Performance: Epoch 1 achieved Hit@10 = 0.2110 and NDCG@10 = 0.1035.

---

## Citation

@article{wei2025enhanced,
  title={Enhanced Recommendation Systems with Retrieval-Augmented Large Language Model},
  author={Wei, Chuyuan and Duan, Ke and Zhuo, Shengda and Wang, Hongchun and Huang, Shuqiang and Liu, Jie},
  journal={Journal of Artificial Intelligence Research},
  volume={82},
  year={2025},
  doi={10.1613/jair.1.17809}
}

---

## Author
- Reyhaneh Osouli — Ph.D. Student in Software Engineering
- GitHub: https://github.com/osouli-reyhaneh
