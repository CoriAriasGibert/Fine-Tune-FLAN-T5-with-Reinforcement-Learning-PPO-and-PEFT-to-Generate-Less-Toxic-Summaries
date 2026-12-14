## 🧪 Lab 3: Fine-Tune FLAN-T5 with RL (PPO) and PEFT to Detoxify Summaries

📄 **Notebook:** [`Lab_3_fine_tune_model_to_detoxify_summaries.ipynb`](https://github.com/CoriAriasGibert/Fine-Tune-FLAN-T5-with-Reinforcement-Learning-PPO-and-PEFT-to-Generate-Less-Toxic-Summaries/blob/cba023a4c9819abd3f92ab0f7f2d2049e5110074/Lab_3_fine_tune_model_to_detoxify_summaries.ipynb)

### 🔍 Overview
This notebook explores **Reinforcement Learning from Human Feedback (RLHF)** concepts applied to text detoxification. It fine-tunes a **FLAN-T5** model to generate less toxic dialogue summaries using **Proximal Policy Optimization (PPO)**, **Parameter-Efficient Fine-Tuning (PEFT)**, and a reward/toxicity evaluation setup (such as Meta AI's hate speech classification/reward signals).

### ⚙️ Key Steps & Components
1. **📦 Environment & Dependencies:** Sets up PyTorch, Hugging Face `transformers`, `peft`, `trl` (PPO), and evaluation utilities.
2. **🤖 Model, Reward & Toxicity Setup:** Loads the base/fine-tuned FLAN-T5 model and configures the reward model and toxicity evaluator to score generated summaries.
3. **🎯 PPO Fine-Tuning Loop:** Optimizes the policy model using PPO rewards while keeping updates controlled via PEFT/KL penalties to reduce toxicity without collapsing generation quality.
4. **📊 Evaluation:** Compares toxicity metrics and sample outputs before and after RL fine-tuning.

### 🛠️ Requirements & Setup
- **Hardware:** A CUDA-enabled GPU (e.g., NVIDIA T4, V100, or A100) with at least **16 GB of VRAM** is strongly recommended for running the PPO training loop and reward model inference.
- **Software:** Python 3.9+ and Jupyter Notebook / JupyterLab (or Google Colab / AWS SageMaker Studio).
- **Main Libraries:**
  - `torch`
  - `transformers`
  - `datasets`
  - `peft`
  - `trl`
  - `evaluate`

### 🚀 How to Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/CoriAriasGibert/Fine-Tune-FLAN-T5-with-Reinforcement-Learning-PPO-and-PEFT-to-Generate-Less-Toxic-Summaries.git](https://github.com/CoriAriasGibert/Fine-Tune-FLAN-T5-with-Reinforcement-Learning-PPO-and-PEFT-to-Generate-Less-Toxic-Summaries.git)
   cd Fine-Tune-FLAN-T5-with-Reinforcement-Learning-PPO-and-PEFT-to-Generate-Less-Toxic-Summaries


2. Install dependencies:
   Ensure your environment has the required packages installed (all installation cells are also included at the top of the notebook):
   pip install torch transformers datasets peft trl evaluate
   
3. Launch the notebook:
   Open Lab_3_fine_tune_model_to_detoxify_summaries.ipynb in Jupyter or upload it to Google Colab / SageMaker, attach a GPU runtime, and run the cells sequentially.

📌 Notes

⚬ 🎓 Created as part of hands-on experimentation with Generative AI with LLMs (RLHF / PPO alignment workflows).
⚬ ⚡ Tip: If you encounter Out-Of-Memory (OOM) errors during PPO updates, try reducing the batch_size or mini_batch_size in the PPOConfig.
