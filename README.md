# RAVO

<p align="center">
<a href="https://arxiv.org/abs/2612.00724"><img src="https://img.shields.io/badge/arXiv-2612.00724-B31B1B?logo=arxiv&logoColor=white" alt="arXiv:2612.00724"></a>
<a href="https://huggingface.co/collections/waynechu/ravo"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Checkpoints-ffcc4d?logo=huggingface&logoColor=black"></a>
<a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-green"></a>
</p>

RAVO (**R**eliability-**A**ware **V**isual **O**n-Policy Distillation) is a visual self-distillation framework that improves both the quality of privileged teacher guidance and the reliability of its transfer to the student. It independently evaluates the positive teacher, student, and negative teacher under privileged, full-image, and corrupted visual conditions. Their verified performance is then used to filter unreliable guidance and adapt the strength of each training signal.

## ✨ Highlights

- **Privileged teacher reinforcement:** Uses verifiable rewards to strengthen the positive teacher's ability to exploit fine-grained regional evidence and provide more effective guidance.
- **Reliability-aware gating:** Admits distillation only when independently verified behavior under privileged, full-image, and corrupted visual conditions supports reliable knowledge transfer.
- **Adaptive supervision weighting:** Dynamically scales accepted distillation according to positive-teacher performance and adjusts student RLVR according to the informativeness of success–failure variation within each rollout group.
- **Seamless integration with token-level refinement:** Complements methods such as VAD by selecting and scaling reliable guidance at the query level while allowing them to refine the transferred visual corrections at the token level.

![Comparison of different method](asset/method_compare.png)

## 💡 Overview

RAVO uses three visual conditions for every image-question pair:

- The **positive teacher** observes the evidence-cropped image.
- The **student** observes the original full image.
- The **negative teacher** observes a randomly masked evidence crop.

Each branch independently generates multiple responses. A verifier compares their final answers with the reference answer and estimates how reliably each branch solves the current query.

RAVO consists of four components:

1. **Independent Answer Verification.** Independently generate and verify responses from all three visual conditions to estimate their query-level performance.
2. **Privileged Teacher Reinforcement.** Apply reinforcement learning with verifiable rewards to positive-teacher rollouts, encouraging the model to use privileged regional evidence more effectively.
3. **Reliability-Aware Gating.** Accept distillation only when the positive teacher performs at least as well as the student and the student performs at least as well as the corrupted-view negative teacher. Queries that do not satisfy this ordering are excluded from teacher-guided distillation.
4. **Adaptive Supervision Weighting.** Assign stronger distillation weights to queries on which the positive teacher is more reliable. Student reinforcement learning is weighted separately, with greater emphasis on rollout groups that contain both correct and incorrect responses.

The final training objective combines positive-teacher reinforcement, student on-policy distillation, and student reinforcement learning. Student task feedback remains available even when a query is rejected by the distillation gate.

![Overview of the RAVO framework](asset/ravo.png)

## 🤗 Model Checkpoints

We provide the trained checkpoints on Hugging Face so that you can direcly download.

| Scale | Base Model        | Checkpoint                                                          |
| ----- | ----------------- | ------------------------------------------------------------------- |
| 4B    | `Qwen/Qwen3.5-4B` | [waynechu/RAVO-4B](https://huggingface.co/waynechu/RAVO-4B)         |
| 4B    | `Qwen/Qwen3.5-4B` | [waynechu/RAVO-VAD-4B](https://huggingface.co/waynechu/RAVO-VAD-4B) |
| 9B    | `Qwen/Qwen3.5-9B` | [waynechu/RAVO-9B](https://huggingface.co/waynechu/RAVO-9B)         |
| 9B    | `Qwen/Qwen3.5-9B` | [waynechu/RAVO-VAD-9B](https://huggingface.co/waynechu/RAVO-VAD-9B) |

## 🔧 Getting Started

### 1. Environment

```bash
conda create -n ravo python=3.12
conda activate ravo

pip install --upgrade pip
pip install --no-deps -r requirements.txt
pip install flash-attn --no-build-isolation
pip install causal-conv1d==1.6.1 --no-build-isolation
```

### 2. Data Preparation

RAVO uses the public [Vision-OPD-6K](https://huggingface.co/datasets/yuanqianhao/Vision-OPD-6K) training dataset.

```bash
python scripts/prepare_data.py --data-dir ./data
```

The preparation script downloads the images and metadata from Hugging Face, extracts the image archives, and converts `train.jsonl` into the `train.parquet` file expected by the training pipeline.

## 🚀 Training

### 1. Train RAVO

Before training, set `MODEL_PATH` in `scripts/run_ravo.sh` to the local path or Hugging Face identifier of the base model. Then launch the Qwen3.5-4B training recipe:

```bash
bash scripts/train_ravo.sh
```

Training hyperparameters can be changed in `scripts/train_ravo.sh` or `scripts/run_ravo.sh`. Additional Hydra overrides can also be appended to the launch command.

RAVO is compatible with methods that refine token-level supervision like VAD. To run ravo integrated with VAD, launch:

```bash
bash scripts/train_ravo_vad.sh
```

### 2. Merge Checkpoints

After training, merge the FSDP-sharded actor checkpoint into a standard Hugging Face checkpoint:

```bash
bash scripts/merge_checkpoint.sh 
```

## 🧭 Evaluation

### 1. Deploy the Trained Model

Serve the merged checkpoint with vLLM:

```bash
MODEL_PATH=./checkpoints/RAVO-4B/global_step_130 \
bash scripts/start_trained_model.sh
```

By default, the script uses GPUs 0 and 1 with tensor parallelism, listens on port `8000`, and registers the model as `RAVO-4B`. The model is exposed through an OpenAI-compatible API.

### 2. Deploy the Judge Model

Set `MODEL_PATH` in `scripts/start_judge_model.sh` to the local judge checkpoint. The default configuration uses Qwen3.8-27B:

```bash
bash scripts/start_judge_model.sh
```

By default, the judge uses GPUs 2 and 3 with tensor parallelism, listens on port `8001`, and registers itself as `judge-model`.

### 3. Run Evaluation

Evaluate the deployed model on the default fine-grained visual benchmarks:

```bash
bash scripts/run_eval.sh
```

The `BENCHMARK` environment variable accepts a comma-separated list. For example:

```bash
BENCHMARK=vstar,zoombench,hrbench-4k,hrbench-8k \
bash scripts/run_eval.sh
```

Supported benchmarks include `vstar`, `zoombench`, `hrbench-4k`, `hrbench-8k`, `mme-realworld`, `mme-realworld-cn`, `mme-realworld-lite`, `visualprobe`, `mmvp`, `cv-bench`, `mmstar`, and the POPE variants.

For each benchmark, the evaluation pipeline:

1. Downloads and prepares benchmark data.
2. Runs single-forward inference through the OpenAI-compatible model endpoint.
3. Applies deterministic answer matching and LLM-based judging.
4. Calculates and reports the final accuracy.

Evaluation outputs are written to `eval_results/`.

### 4. Run Inference and Judging Separately

The end-to-end evaluation pipeline may leave some GPUs idle because model inference and answer judging run sequentially. To allocate all available GPUs to each stage, disable the judging and accuracy steps in `scripts/run_eval.sh`, run inference first, and then evaluate the saved answers with:

```bash
bash scripts/run_judge.sh
```

Adjust `CUDA_VISIBLE_DEVICES` in the model-serving scripts to match your hardware configuration.

## 👏 Acknowledgements

We would like to thank the authors of the following projects for their great works:

- [Vision-OPD](https://github.com/VisionOPD/Vision-OPD)
- [OPD-V](https://github.com/aniri15/OPD-V)
- [VAD](https://github.com/DeepExperience/VAD_Multimodal_OPD)

## 🔗 Citation

If you find RAVO useful in your research, please consider citing:

```bibtex
@article{zhu2026ravo,
  title={RAVO: Reliability-Aware Visual On-Policy Distillation},
  author={Zhu, Weiye and Fu, Weifu and Zhang, Zekai and Liu, Yong and Zheng, Feng},
  journal={arXiv preprint arXiv:2612.00724},
  year={2026}
}
```
