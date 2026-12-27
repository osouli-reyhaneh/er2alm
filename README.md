# ER2ALM: Enhanced Recommendation Systems with Retrieval-Augmented LLM<br/>
<br/>
A PyTorch baseline implementation inspired by the concepts of the paper:<br/>
"Enhanced Recommendation Systems with Retrieval-Augmented Large Language Model" (JAIR 2025)<br/>
Authors: Chuyuan Wei, Ke Duan, Shengda Zhuo, Hongchun Wang, Shuqiang Huang, Jie Liu<br/>
DOI: https://doi.org/10.1613/jair.1.17809<br/>
<br/>
---<br/>
<br/>
## Conceptual Framework<br/>
<br/>
Modern recommender systems suffer from cold start, data sparsity, and noisy auxiliary signals. ER2ALM addresses these challenges through three core components:<br/>
<br/>
1. Retrieval-Augmented Profiling: Dynamically retrieves historical user interactions to uncover implicit intents.<br/>
2. Side-Information Expansion: Leverages language representations to augment sparse item attributes.<br/>
3. Noise-Reduction / Denoising Gate: Applies adaptive gating between intrinsic embeddings and augmented signals to prevent hallucinated or irrelevant side information from degrading recommendation quality.<br/>
<br/>
---<br/>
<br/>
## Repository Structure<br/>
<br/>
er2alm_project/<br/>
├── data/<br/>
│   └── u.data                  # MovieLens 100K ratings dataset<br/>
├── src/<br/>
│   ├── er2alm.py               # Core architecture (Embeddings, RAG expansion, Denoise filter)<br/>
│   └── train_eval.py           # Data loader, training loop, leave-one-out ranking evaluation<br/>
├── checkpoints/<br/>
│   └── er2alm_weights.pt       # Trained model weights<br/>
├── requirements.txt            # Dependencies<br/>
├── .gitignore<br/>
└── README.md<br/>
<br/>
---<br/>
<br/>
## Model Architecture (src/er2alm.py)<br/>
<br/>
- Base Embeddings: 64-dimensional user and item representations.<br/>
- RAG Expansion Module: Multi-layer non-linear transformation simulating semantic feature expansion.<br/>
- Denoising Filter:<br/>
  g = sigmoid(W * [e_base || e_aug] + b)<br/>
  e_final = g * e_aug + (1 - g) * e_base<br/>
- Predictor: Fully connected projection layer outputting click-through preference logits.<br/>
<br/>
---<br/>
<br/>
## Reproduction & Setup<br/>
<br/>
### 1. Requirements<br/>
pip install -r requirements.txt<br/>
<br/>
### 2. Dataset Setup<br/>
Place u.data from MovieLens 100K inside the data/ folder:<br/>
Shape: 943 users, 1682 items, 100,000 interactions<br/>
<br/>
### 3. Run Training & Evaluation<br/>
python src/train_eval.py<br/>
<br/>
---<br/>
<br/>
## Experimental Evaluation (MovieLens 100K)<br/>
<br/>
### Protocol<br/>
- Split Scheme: Temporal Leave-One-Out (latest interaction per user held out for test; previous interactions used for training).<br/>
- Ranking Evaluation: For each test user, the ground-truth item is ranked against 99 randomly sampled negative items.<br/>
- Metrics: Hit Ratio @ 10 (Hit@10), Normalized Discounted Cumulative Gain @ 10 (NDCG@10).<br/>
<br/>
### Training Progression<br/>
<br/>
| Epoch | BCE Loss | Hit@10 | NDCG@10 |<br/>
| :---: | :---: | :---: | :---: |<br/>
| 01 | 0.4436 | 0.2110 | 0.1035 |<br/>
| 02 | 0.3880 | 0.2004 | 0.0965 |<br/>
| 03 | 0.3716 | 0.1813 | 0.0893 |<br/>
| 04 | 0.3626 | 0.1771 | 0.0873 |<br/>
| 05 | 0.3573 | 0.1686 | 0.0813 |<br/>
<br/>
Best Performance: Epoch 1 achieved Hit@10 = 0.2110 and NDCG@10 = 0.1035.<br/>
<br/>
---<br/>
<br/>
## Citation<br/>
<br/>
@article{wei2025enhanced,<br/>
  title={Enhanced Recommendation Systems with Retrieval-Augmented Large Language Model},<br/>
  author={Wei, Chuyuan and Duan, Ke and Zhuo, Shengda and Wang, Hongchun and Huang, Shuqiang and Liu, Jie},<br/>
  journal={Journal of Artificial Intelligence Research},<br/>
  volume={82},<br/>
  year={2025},<br/>
  doi={10.1613/jair.1.17809}<br/>
}<br/>
<br/>
---<br/>
<br/>
## Author<br/>
- Reyhaneh Osouli — Ph.D. Student in Software Engineering<br/>
- GitHub: https://github.com/osouli-reyhaneh<br/>
