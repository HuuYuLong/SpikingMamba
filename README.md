# SpikingMamba: Towards Energy-Efficient Large Language Models via Knowledge Distillation from Mamba

This repository contains the code and released models for **SpikingMamba**, an energy-efficient family of large language models based on **spiking neural networks (SNNs)** distilled from **Mamba**. It accompanies the paper:

<!-- <div style="display: flex; justify-content: center;">
  <img src="assets/img.png" alt="SpikingMamba Overview" style="width:auto;">
</div> -->
![SpikingMamba Overview](assets/img.png)

> SpikingMamba: Towards Energy-Efficient Large Language Models via Knowledge Distillation from Mamba  
> Yulong Huang*, Jianxiong Tang*, Chao Wang*, Ziyi Wang, Jianguo Zhang, Zhichao Lu, Bojun Cheng✉, Luziwei Leng✉, TMLR 2026.  
> OpenReview: https://openreview.net/forum?id=uxb2jcCLxt

Large Language Models (LLMs) usually rely on dense matrix multiplications, which makes them energy-intensive and hard to deploy on edge devices. SpikingMamba addresses this limitation by replacing dense computations with sparse spike-based accumulations, significantly improving energy efficiency with minimal loss in accuracy.

Experiments show that **SpikingMamba‑1.3B** achieves:

- **4.76× energy benefit** compared to its Mamba teacher;
- Only **4.78% zero-shot accuracy gap** before RL;
- After RL, the gap is further reduced to **2.23%**.

## Overview

SpikingMamba integrates three key components:

- **SI‑LIF neuron (Signed-Integer Leaky Integrate-and-Fire)**  
  A spiking neuron that uses signed multi-level spikes to preserve semantic polarity and magnitude, enabling more expressive SNNs while still allowing efficient integer arithmetic.

- **Smoothed Gradient Compensation (SGC) path**  
  A training-only auxiliary path that smooths gradients through quantization and spike functions, mitigating accuracy loss from discretization. The SGC path is removed at inference time, so the deployed model remains fully spike-driven and efficient.

- **Single-stage knowledge distillation from Mamba**  
  A direct, single-stage distillation pipeline that transfers zero-shot capabilities from a pretrained Mamba teacher to a SpikingMamba student without full SNN pretraining from scratch. This significantly reduces the training cost of high-performance SNN-based LLMs. A further **reinforcement learning (RL)** phase can be applied to close the performance gap even more.

## Repository Structure

The main components of this repository are:

- `alignment/` – alignment utilities and configs (data processing, decontamination, model helpers)  
- `train_smamba/` – training entry points for SpikingMamba  
  - `train_smamba_distill.py` – main script for distillation training  
  - `train_smamba_distill.yaml` – default configuration for distillation  
- `trainer/` – generic training logic  
  - `kd_trainer.py` – base knowledge distillation trainer  
  - `mamba_kd_trainer.py` – Mamba/SpikingMamba-specific KD trainer  
- `train_configs.py` – central configuration and argument parsing for experiments  
- `dataset.py` – dataset and dataloader utilities  
- `environment.yml` – full environment specification used in our experiments  
- `deepspeed_zero3.yaml`, `multi_gpu.yaml` – distributed / DeepSpeed configuration files  
- `util.py` – small utility helpers used across scripts  
- `LICENSE`, `README.md` – license and documentation  

Please adapt this section to match the exact directory names in your local copy.

## Installation

We recommend using a recent CUDA-enabled PyTorch environment.

```bash
conda create -n spikingmamba python=3.10 -y
conda activate spikingmamba

# Install PyTorch (adjust the CUDA / version to your system)
pip install "torch==2.1.1+cu118" --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
pip install -r requirements.txt
```

If you rely on an existing Mamba / Mamba-SSM implementation, please make sure to install compatible versions (e.g., `mamba-ssm`, `causal-conv1d`, `flash-attn`, etc.) as specified in your `environment.yml` or `requirements.txt`.

## Getting Started

### End-to-end Distillation phrase
We explore two ways for this,

SFT using 3layer hidden loss and kl_loss

```bash
ACCELERATE_LOG_LEVEL=info accelerate launch --config_file deepspeed_zero3.yaml \
  train_smamba/train_smamba_distill.py \
  train_smamba/llama3_0.train_smamba_distill.yaml   # You can check and modify this config file firsty
```
This should rougly takes 1~2 days in 8x80G A100.

### Reinforcement Learning (Optional)
 
```bash
ACCELERATE_LOG_LEVEL=info accelerate launch --config_file deepspeed_zero3.yaml \
  train_smamba/train_smamba_distill.py \
  train_smamba/llama3_0.train_smamba_distill.yaml   # You can check and modify this config file firsty
```
This model is available here.

```bash
ACCELERATE_LOG_LEVEL=info accelerate launch --config_file deepspeed_zero3.yaml \
  train_smamba/train_smamba_distill.py \
  train_smamba/llama3_0.train_smamba_distill.yaml   # You can check and modify this config file firsty
```

This should rougly takes few hours in 8x80G A100.

### Loading a Pretrained SpikingMamba Model

The following example shows how to load a SpikingMamba model and generate text. Please update class and module names to match your implementation.

```python
import torch
from transformers import AutoTokenizer
from spikingmamba.models import SpikingMambaForCausalLM

model_name = "your-org/SpikingMamba-1.3B"  # or a local path
dtype = torch.bfloat16

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = SpikingMambaForCausalLM.from_pretrained(
    model_name,
    torch_dtype=dtype,
).cuda()
model.eval()

prompt = "Explain why spiking neural networks can be more energy efficient than transformers."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        top_k=1,
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Evaluation

Please follow the instructions [here](benchmark/README.md). Our evaluation includes: a. Standard tasks in [LM Eval](https://github.com/jxiw/MambaInLlama/tree/main/benchmark/llm_eval), b. [Chat Benchmarks](https://github.com/jxiw/MambaInLlama/tree/main/benchmark/alpaca_eval) and [here](https://github.com/jxiw/MambaInLlama/tree/main/benchmark/mt_bench), c. Reasoning tasks [Math and Code Reasoning Benchmarks](https://github.com/jxiw/ZeroEval), and d. Long-range tasks, [NeedleInAHaystack](benchmark/needle/README.md). Our goal is to provide a thorough evaluation and study.



## Citation
If you use this codebase, or otherwise found our work valuable, please cite:

```
@article{
huang2026spikingmamba,
title={SpikingMamba: Towards Energy-Efficient Large Language Models via Knowledge Distillation from Mamba},
author={Yulong Huang and Jianxiong Tang and Chao Wang and Ziyi Wang and Jianguo Zhang and Zhichao Lu and Bojun Cheng and Luziwei Leng},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=uxb2jcCLxt},
}
```


