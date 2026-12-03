# Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA

## Objective

The objective is to fine-tune a pre-trained causal language model using a domain-specific question-and-answer dataset, save the trained adapter, and compare the original model with the fine-tuned model using the same unseen test questions.

## Tasks and Implementation

### 1. Install the required libraries

The notebook installs the libraries used for model loading, dataset preparation, fine-tuning, and evaluation:

* `transformers`

* `datasets`

* `peft`

* `trl`

* `accelerate`

* `bitsandbytes`

* `torchao`

* `sacrebleu` (for BLEU evaluation)

### 2. Check GPU availability

The notebook uses PyTorch to check whether CUDA is available. If a CUDA GPU is available, it displays the GPU name and memory. It uses FP16 on a CUDA GPU and FP32 on the CPU. A GPU can speed up training by processing many tensor operations in parallel.

Record the hardware details produced by your own run in the results section. The available hardware may differ between computers and notebook environments.

### 3. Select the pre-trained model

The notebook uses **`Qwen/Qwen2.5-0.5B-Instruct`**, a small instruction-tuned causal language model. The model and tokenizer are loaded using Hugging Face Transformers.

The corrected notebook loads the complete model onto a single selected device (GPU when available, otherwise CPU). It avoids `device_map="auto"` in the training setup to prevent automatic offloading from leaving parameters on an incompatible device.

### 4. Create the domain-specific dataset

The example domain is **Campus Essentials**, a fictional university shop. The notebook contains **30 question-and-answer examples** about the shop's products, prices, location, opening hours, payment methods, reservations, and exchange policy.

The data is synthetic example data created for this practical. It does not describe a verified real shop.

### 5. Prepare the prompt format

Each question-and-answer pair is converted into the model's chat format using the tokenizer's `apply_chat_template` method. The resulting text is used as the training dataset for supervised fine-tuning.

### 6. Configure LoRA using PEFT

The notebook applies LoRA using PEFT. The configuration uses:

* Rank (`r`): `8`

* LoRA alpha: `16`

* LoRA dropout: `0.05`

* Target modules: attention and feed-forward projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`)

* Task type: causal language modelling

LoRA trains a smaller set of adapter parameters while keeping the original model weights frozen, reducing the number of trainable parameters compared with full fine-tuning.

**Method used:** The notebook implements standard LoRA. Although `bitsandbytes` is installed, the notebook does not configure 4-bit quantization; therefore, it should not be described as a QLoRA implementation. QLoRA is an optional alternative when the selected model and hardware support 4-bit quantization and it is required by the available memory.

### 7. Save the LoRA adapter

The trained adapter and tokenizer are saved to:

```text
./uni_fundamentals_lora/final_adapter
```

The saved adapter is loaded again during the evaluation stage.

### 8. Test the original and fine-tuned models

Both models are tested using the same three held-out questions. These questions concern the shop's location, accepted payment methods, and the requirements for exchanging a damaged product. The notebook displays the original model's answers, the fine-tuned model's answers, and the expected reference answers in a comparison table.

### 9. Evaluate using BLEU

The notebook calculates SacreBLEU scores for the original and fine-tuned model answers against the reference answers. BLEU measures text overlap. It should be considered together with manual checking of whether answers are correct, relevant, and consistent with the dataset.

## Results and Evidence

Complete this section after running the corrected notebook. Use the actual results from your own run; do not make up values.

| Evidence / result                        | Value to record                                          |
| ---------------------------------------- | -------------------------------------------------------- |
| GPU name and memory (or CPU-only status) | Add the output from the GPU-check cell                   |
| Number of training examples              | 30                                                       |
| Pre-trained model                        | `Qwen/Qwen2.5-0.5B-Instruct`                             |
| LoRA trainable parameters                | Add the output from `model.print_trainable_parameters()` |
| Training loss                            | Add the actual value printed after `trainer.train()`     |
| Training steps                           | Add the actual value printed after training              |
| Original model BLEU score                | Add the actual evaluation result                         |
| Fine-tuned model BLEU score              | Add the actual evaluation result                         |

## Observations

LoRA makes fine-tuning more parameter-efficient by training adapter parameters instead of updating all the base model weights. The practical uses a small, synthetic dataset, so its results are a demonstration rather than evidence of general model performance. The comparison table should be inspected to determine whether the fine-tuned answers better match the expected Campus Essentials information. A higher BLEU score alone does not guarantee that an answer is factually correct, and a small test set is not sufficient to draw broad conclusions.

After running the notebook, add a brief observation describing what happened in your run. Mention whether training completed, how the generated answers differed, and whether the BLEU scores support an improvement.

## Learning Outcomes

After completing this practical, the student should be able to:

* Install and use the main Hugging Face libraries for LLM fine-tuning.

* Check GPU availability and identify the available hardware.

* Load an instruction-tuned causal language model and tokenizer.

* Create and format a domain-specific question-and-answer dataset.

* Configure LoRA using the PEFT library.

* Fine-tune a model using TRL's `SFTTrainer`.

* Save and reload a LoRA adapter.

* Compare the original and fine-tuned model using the same unseen questions.

* Interpret BLEU results and recognise the limitations of a small evaluation dataset.
