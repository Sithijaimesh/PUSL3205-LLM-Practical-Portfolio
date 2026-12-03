# Lab 03 - Developing a Tiny Transformer Language Model

Main notebook: [`notebooks/tiny_transformer_llm.ipynb`](notebooks/tiny_transformer_llm.ipynb)\
Supporting practice notebook: [`notebooks/transformer_practice.ipynb`](notebooks/transformer_practice.ipynb)\
original Colab exports: [`src/`](src/)\
Results and evidence: [`results/`](results/), [`screenshots/`](screenshots/)

## Objective

The objective of this laboratory activity was to build a small Transformer language model from scratch and train it to predict the next character in a short story. The activity covered the complete language-model pipeline: loading and exploring the TinyStories dataset, character-level tokenisation, creating input-target pairs, implementing a causal Transformer, training with cross-entropy loss, monitoring learning curves, calculating perplexity, generating text from a prompt, comparing model settings, and saving the trained model for later use.

A secondary objective was to understand the mechanisms that make Transformer language models work, including causal masking, multi-head self-attention, residual connections, layer normalisation, and sampling strategies.

## Tasks and Implementation

### Task 1 - Load and Explore the Dataset

The first 1,000 TinyStories examples were loaded from Hugging Face and split into 900 training stories and 100 validation stories.

```python
raw_dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train[:1000]",
)

dataset = raw_dataset.train_test_split(test_size=0.1, seed=SEED)
train_stories = dataset["train"]["text"]
val_stories = dataset["test"]["text"]
```

Several complete stories were displayed, and the length distribution was examined in both words and characters.

Dataset summary:

| Item                  |                          Value |
| --------------------- | -----------------------------: |
| Training stories      |                            900 |
| Validation stories    |                            100 |
| Mean story length     | 182.8 words / 937.0 characters |
| Minimum length        |      61 words / 274 characters |
| Maximum length        |   837 words / 4,123 characters |
| Training characters   |                        844,154 |
| Validation characters |                         98,484 |
| Character vocabulary  |                             75 |

![Story length distributions](screenshots/01_story_lengths.png)

The stories are short and formulaic: they usually introduce a character, present a small event or problem, and end with a simple resolution. This structure makes them suitable for a small character-level model.

### Task 2 - Preprocess and Tokenise the Text

A character-level tokenizer was used. Every unique character in the training and validation text received an integer ID.

```python
chars = sorted(set(train_text + val_text))
vocab_size = len(chars)

stoi = {ch: index for index, ch in enumerate(chars)}
itos = {index: ch for index, ch in enumerate(chars)}

def encode(text):
    return [stoi[ch] for ch in text if ch in stoi]

def decode(ids):
    return "".join(itos[int(index)] for index in ids)
```

The final vocabulary contained 75 characters. Character-level tokenisation keeps the vocabulary small and avoids out-of-vocabulary words, but it also makes learning long-range structure harder because the model must learn spelling as well as grammar.

### Task 3 - Prepare Input and Target Sequences

Each training sample is a block of 64 consecutive characters. The input is the block from position `i`, and the target is the same block shifted one character to the right.

```python
def get_batch(split_name, cfg):
    source = train_data if split_name == "train" else val_data
    starts = torch.randint(len(source) - cfg.block_size - 1, (cfg.batch_size,))

    x = torch.stack([source[i : i + cfg.block_size] for i in starts])
    y = torch.stack([source[i + 1 : i + cfg.block_size + 1] for i in starts])
    return x.to(device), y.to(device)
```

The resulting input and target shapes were both `(32, 64)`: 32 sequences per batch and 64 characters per sequence.

***

### Task 4 - Build the Transformer Architecture

The model is a decoder-only Transformer with:

* a token embedding table (`vocab_size × 64`);

* a learned positional embedding table (`block_size × 64`);

* two `nn.TransformerEncoderLayer` blocks;

* masked multi-head self-attention with 2 attention heads;

* a feed-forward network with a hidden size of 128;

* residual connections and layer normalisation inside each encoder layer;

* a final linear language-model head that maps the 64-dimensional hidden state to the 75-character vocabulary.

The causal mask is an upper-triangular boolean matrix. Positions containing `True` are blocked, so each character can attend only to itself and earlier characters. This prevents the model from seeing the next character during training.

The model contained **80,715 trainable parameters**.

***

### Task 5 - Initialise the Model, Loss Function, and Optimiser

The model was moved to the available device, and the loss and optimiser were configured:

```python
model = TinyTransformer(config).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
```

AdamW was used because it is a standard, stable optimiser for Transformer training. Gradient clipping with a maximum norm of `1.0` was added to reduce the risk of exploding gradients.

***

### Task 6 - Train the Model

The model was trained for 15 epochs with 100 optimisation steps per epoch. Each step sampled a new batch of 32 sequences, calculated the next-character cross-entropy loss, backpropagated, clipped the gradients, and updated the parameters.

Training completed in approximately **0.44 minutes** on the CPU used for this run.

***

### Task 7 - Monitor Training with Loss Curves

Training and validation loss were recorded after every epoch. The two curves decreased together, which indicates that the model was learning generalisable character patterns rather than simply memorising the training data.

![Training and validation loss](screenshots/02_training_loss.png)

| Epoch | Training loss | Validation loss |
| ----: | ------------: | --------------: |
|     1 |        2.8924 |          2.5156 |
|     5 |        2.0586 |          2.0235 |
|    10 |        1.7239 |          1.7150 |
|    15 |        1.5676 |          1.5530 |

***

### Task 8 - Evaluate Validation Loss and Perplexity

Perplexity is the exponential of the cross-entropy loss. It represents the effective number of characters the model is uncertain about at each prediction.

```python
final_val_loss = evaluate(config, num_batches=20)
final_val_perplexity = math.exp(final_val_loss)
```

| Metric                |  Value |
| --------------------- | -----: |
| Final training loss   | 1.5676 |
| Final validation loss | 1.5725 |
| Validation perplexity |   4.82 |

A perplexity of 4.82 is much lower than the 75-character vocabulary size, showing that the model learned meaningful next-character probabilities. However, the model is still far from producing fully fluent text.

***

### Task 9 - Generate Stories

Generation starts with a prompt, encodes it, and repeatedly samples the next character from the model's output distribution. Temperature controls randomness, and top-k filtering removes extremely unlikely characters.

The final generation settings were `temperature=0.5` and `top_k=10`, which produced more stable text than the initial `0.8 / 50` setting.

Raw generated sample (prompt: "Once upon a time"):

> Once upon a time, a be him. Where was saw a little gry to the for ther. He loved back hear and her mom and she stil the ground. The worked on a lot in to play wall and she said had said to the happy the clame, he was a same that the p

The output follows the local rhythm of a story and contains recognisable words and phrases, but it is not fully grammatical or globally coherent. This is an expected limitation of an 80,715-parameter character-level model trained on only 900 short stories for 15 epochs.

The complete set of prompts and outputs is saved in [`results/generated_samples.txt`](results/generated_samples.txt).

***

### Task 10 - Experiment with Model Settings

A short controlled comparison was run with three configurations. Each model was trained for 3 epochs with 50 steps per epoch and evaluated on the same validation data. The baseline used 2 layers and 2 heads; the other runs changed only the number of heads or only the number of layers.

| Experiment                      | Layers | Heads | Validation loss | Perplexity | Parameters |
| ------------------------------- | -----: | ----: | --------------: | ---------: | ---------: |
| 2 layers, 2 heads (baseline)    |      2 |     2 |           2.436 |     11.429 |     80,715 |
| 2 layers, 4 heads (more heads)  |      2 |     4 |           2.432 |     11.384 |     80,715 |
| 4 layers, 2 heads (more layers) |      4 |     2 |           2.376 |     10.760 |    147,659 |

![Effect of depth and attention heads](screenshots/03_experiment_comparison.png)

Increasing the number of heads from 2 to 4 produced only a very small improvement. Increasing the number of layers from 2 to 4 produced a larger reduction in validation loss, although it also increased the parameter count. Because these runs were intentionally short, the generated samples from them are still poorly formed; the loss values are the more reliable evidence at this stage.

The full table, including short generated samples, is saved in [`results/experiments.csv`](results/experiments.csv).

***

### Task 11 - Save the Trained Model

The checkpoint stores the model weights, the character vocabulary, the vocabulary size, and the architecture configuration. All four are required to rebuild the model and generate text later.
torch.save(checkpoint, RESULTS\_DIR / "tiny\_transformer.pt")

````

| Item | Value |
| --- | ---: |
| Checkpoint file | `results/tiny_transformer.pt` |
| Checkpoint size | 326.6 KB |
| Reloaded parameters | 80,715 |
| Reloaded vocabulary size | 75 |

A `load_tiny_transformer()` function was added to rebuild the model from the checkpoint and verify that generation still works after reloading.

---

### Optional Extension - Gradio Chat Window

The optional Gradio interface is included in the notebook:

```python
demo = gr.ChatInterface(
    fn=chat_with_transformer,
    title="My Tiny Transformer Chatbot",
    description="A character-level Transformer trained from scratch on TinyStories.",
)
# demo.launch()
````

It is not launched automatically because starting a web server would block the notebook. Gradio was not installed in the local environment used for the evidence run, so the notebook reports a clear installation message instead of failing.

***

## Review of the Original Files: What Was Missing

The two original Colab exports were preserved in [`src/`](src/) for provenance. The review identified several gaps, which were fixed in the cleaned notebooks.

| Lab requirement               | Original file                   | Status                                                              | Action taken                                                    |
| ----------------------------- | ------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------- |
| Load and explore TinyStories  | `tiny_transformer_llm_colab.py` | Partial - only the first 500 characters were printed                | Added story samples, length statistics, and histograms          |
| Character-level tokenisation  | `tiny_transformer_llm_colab.py` | Present                                                             | Kept, with unknown-character filtering for prompts              |
| Input-target sequences        | `tiny_transformer_llm_colab.py` | Present                                                             | Kept and documented                                             |
| Transformer architecture      | `tiny_transformer_llm_colab.py` | Present via `nn.TransformerEncoder`                                 | Kept, with explicit causal-mask explanation                     |
| Initialise loss and optimiser | `tiny_transformer_llm_colab.py` | Present                                                             | Added gradient clipping                                         |
| Train the model               | `tiny_transformer_llm_colab.py` | Present                                                             | Kept, with timing and loss history                              |
| Monitor training              | `tiny_transformer_llm_colab.py` | Present                                                             | Added saved loss curve and loss table                           |
| Evaluate with perplexity      | `tiny_transformer_llm_colab.py` | Present                                                             | Kept and saved metrics to JSON                                  |
| Generate stories              | `tiny_transformer_llm_colab.py` | **Missing** - `generate()` was called by the chat but never defined | Added `generate_text()` and generated sample outputs            |
| Experiment with settings      | `tiny_transformer_llm_colab.py` | **Missing**                                                         | Added controlled layers/heads experiment and comparison chart   |
| Save the model                | `tiny_transformer_llm_colab.py` | Present but used Colab-only `files.download()`                      | Kept local checkpoint and added a reload function               |
| Optional Gradio chat          | `tiny_transformer_llm_colab.py` | Present but broken because `generate()` was undefined               | Fixed the function and guarded the optional import              |
| Executable notebook           | Not included in the repository  | **Missing**                                                         | Created and executed `tiny_transformer_llm.ipynb`               |
| Results and evidence          | Not included                    | **Missing**                                                         | Added metrics, plots, samples, checkpoint, and experiment table |
| Manual architecture practice  | `transformer_practice.py`       | Standalone script without validation, plots, or saved results       | Converted to `transformer_practice.ipynb` and executed          |

***

## Results and Evidence

| Evidence                         | Location                                                                               |
| -------------------------------- | -------------------------------------------------------------------------------------- |
| Main executed notebook           | [`notebooks/tiny_transformer_llm.ipynb`](notebooks/tiny_transformer_llm.ipynb)         |
| Supporting architecture notebook | [`notebooks/transformer_practice.ipynb`](notebooks/transformer_practice.ipynb)         |
| Original Colab exports           | [`src/`](src/)                                                                         |
| Training metrics                 | [`results/metrics.json`](results/metrics.json)                                         |
| Experiment comparison            | [`results/experiments.csv`](results/experiments.csv)                                   |
| Generated stories                | [`results/generated_samples.txt`](results/generated_samples.txt)                       |
| Saved checkpoint                 | [`results/tiny_transformer.pt`](results/tiny_transformer.pt)                           |
| Story length chart               | [`screenshots/01_story_lengths.png`](screenshots/01_story_lengths.png)                 |
| Training loss curve              | [`screenshots/02_training_loss.png`](screenshots/02_training_loss.png)                 |
| Experiment chart                 | [`screenshots/03_experiment_comparison.png`](screenshots/03_experiment_comparison.png) |
| Practice loss curve              | [`screenshots/04_practice_loss_curve.png`](screenshots/04_practice_loss_curve.png)     |

**Key results:**

* The dataset contained 900 training stories and 100 validation stories.

* The character vocabulary contained 75 characters.

* The model had 80,715 trainable parameters.

* Training for 15 epochs reduced the training loss from 2.8924 to 1.5676.

* Final validation loss was 1.5725 and validation perplexity was 4.82.

* The best short experiment used 4 layers and 2 heads, with validation loss 2.376 and perplexity 10.760.

* The checkpoint was saved, reloaded, and used to generate text successfully.

***

### Supporting Practice: Manual Transformer Block

`transformer_practice.ipynb` builds a single causal Transformer block explicitly rather than relying on `nn.TransformerEncoder`. It defines its own multi-head attention, feed-forward network, residual connections, and layer normalisation.

The practice model was trained on a repeated synthetic corpus of 19,400 characters with a 19-character vocabulary and 14,963 parameters.

| Metric                |                                                Value |
| --------------------- | ---------------------------------------------------: |
| Initial loss (step 0) |                                               3.3244 |
| Loss at step 500      |                                               0.1427 |
| Final loss            |                                               0.0754 |
| Generated prompt      |                                            "the cat" |
| Sample output         | "the cat sat on the mat. the dog ran in the park..." |

![Practice loss curve](screenshots/04_practice_loss_curve.png)

This exercise confirmed that the manual attention block, causal mask, residual connections, and output head were implemented correctly before applying the same ideas to TinyStories.

***

## Observations

1. **The original main script could not complete Task 9.** The Gradio chat called a `generate()` function that did not exist anywhere in the file. Adding the function fixed both story generation and the optional chat.

2. **Task 10 was missing entirely.** The original script trained one configuration only. The new experiment isolates the effect of attention heads and Transformer layers, showing that extra depth reduced validation loss more than extra heads in the short comparison.

3. **The Colab download step was not portable.** `files.download("tiny_transformer.pt")` only works inside Google Colab. The cleaned notebook saves the checkpoint locally and includes a reload function instead.

4. **The model is very small.** With 80,715 parameters and a 75-character vocabulary, it learns spelling and local word patterns but not long-range story structure. The generated text is locally plausible but not fully grammatical.

5. **More epochs alone are not enough.** The loss was still decreasing at epoch 15, so additional training would lower the loss further, but the limited model capacity and small dataset would still constrain fluency.

6. **Sampling settings matter.** The initial `temperature=0.8, top_k=50` setting produced highly unstable text. Lowering the temperature to `0.5` and top-k to `10` made the output more repetitive but noticeably more readable.

7. **Validation loss was noisy.** Validation loss was estimated from randomly sampled batches. Using 20 batches reduced the noise, but the value still varies slightly between runs.

8. **The first dataset download was slow.** Downloading and preparing TinyStories took approximately nine minutes on the first run. The Hugging Face cache made later runs fast.

9. **The short experiments are not fully trained models.** The 3-epoch experiment models produce poorly formed samples. Their loss values are useful for comparing settings, but they should not be judged on generation quality.

10. **The practice notebook was valuable for debugging.** Building the attention block manually made it easier to verify the causal mask and residual structure before using the higher-level `nn.TransformerEncoder` in the main model.

***

## Learning Outcomes

After completing this laboratory activity, I gained practical experience in:

* loading and exploring a Hugging Face language-modelling dataset;

* building a character-level tokenizer and encoding/decoding text;

* creating input-target pairs for next-character prediction;

* implementing token and positional embeddings;

* applying causal masking in a decoder-only Transformer;

* using multi-head self-attention, feed-forward layers, residual connections, and layer normalisation;

* training a Transformer from scratch with PyTorch, AdamW, and gradient clipping;

* monitoring training and validation loss and diagnosing underfitting or overfitting;

* calculating and interpreting validation perplexity;

* generating text with temperature and top-k sampling;

* designing a controlled comparison of model depth and attention heads;

* saving, reloading, and reusing a model checkpoint;

* recognising the limitations of small models and small datasets.

These skills provide the foundation for the later laboratories on fine-tuning, retrieval-augmented generation, and AI agents.

***

## How to Reproduce

From the repository root:

```powershell
.\LLM_portofolio\Scripts\Activate.ps1
jupyter lab
```

Install the additional Lab 03 dependencies if necessary:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install datasets
```

Open `Lab-03-Tiny-Transformer/notebooks/tiny_transformer_llm.ipynb`, select the `Python 3` kernel, and run all cells.

To execute the notebook from the command line:

```powershell
.\LLM_portofolio\Scripts\Activate.ps1
jupyter nbconvert --to notebook --execute --inplace Lab-03-Tiny-Transformer\notebooks\tiny_transformer_llm.ipynb
```

The optional Gradio interface requires:

```powershell
pip install gradio
```

All required packages for the other labs are listed in the repository's [`requirements.txt`](../requirements.txt). PyTorch, Hugging Face `datasets`, and Gradio are additional dependencies for this lab.
