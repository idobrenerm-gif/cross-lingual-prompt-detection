# Lecturer's specification (verbatim)

Source: email from Dr. Alexander (Sasha) Apartsin to Ido Brener, 2026-11-12, in reply to our request for feedback on the new direction (thread "LLM course (83578) project: new direction and meeting request"). Copied by Ido on 2026-12-01. The text below is unedited (including the original spelling); only the greeting, signature and quoted earlier messages are left out.

This is the binding source for D-017. `docs/PROJECT.md` summarizes it; where they differ, this file wins.

---

1. Task: Test several models (*ChatGPT, Anthropic, etc.) and see if you can
detect text generated from a cross-lingual prompt (prompt in one language
and the result is requested in another language). Notice that the prompt is
not necessarily a "translate" request. Could be "What is the capital of
Israel", Answer in Hebrew

2. First, you need to create a dataset
2.1 Collect prompts (see what datasets for prompts are available to
represent diverse tasks)
2.2 Prepare two forms of prompts: In Hebrew (ask LLM to translate prompt
beforehand) and in English+with "generate response in Hebrew" suffix
2.3 Consider different variations: types of prompt tasks, placement of
"generate in Hebrew", original prompt+ translation, languages beyond Hebrew
2.4 Better to focus on models and tasks that have simple short answers (a
tweet), no reasoning. Perhaps add to prompt "create tweet about it"

3. Train a "judge model"
3.1 Train model (join for chatGPT and antropic? or per generated model)
3.2 Use pretrined BERT
3.3 Train as binary classifier

4. Analyze the results
4.1 Probably the results will be mixed, you will need statistical
hypothesis testing to compare positive/negative and other model

Expected results
1. Give each model a number of "cross-language prompting detectability" and
try to perform error analysis, what tasks, prompts make detectability
possible

Write me back if you have any questions

---

# Feedback after the interim presentation (2026-12-16)

These are the lecturer's suggestions, not a replacement for the specification above. Added by Ido on 2026-12-26.

**Said during the presentation** (as summarized in Ido's email to the lecturer the same day, not verbatim): move away from BERT, since it focuses on a text's meaning rather than its wording, and look into perplexity instead.

**Email from Dr. Apartsin to Ido, 2026-12-16** (thread "Perplexity material following our interim presentation"; verbatim, only the signature and quoted message are left out, and code fences were added):

1. You can compute the "probability" of each sentence given the model: perplexity
It could be that Hebrew-prompted and English-prompted have different perplexity values

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, device_map="auto"
).eval()

@torch.inference_mode()
def perplexity(sentence):
    inputs = tokenizer(
        sentence, return_tensors="pt"
    ).to(model.device)

    loss = model(**inputs, labels=inputs.input_ids).loss
    return loss.exp().item()

print(perplexity("The cat is sitting on the mat."))
```

2. You actually could train a model to produce different probabilities using DPO-like training

```python
from datasets import Dataset
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig

dataset = Dataset.from_dict({
    "chosen": positive_sentences,
    "rejected": negative_sentences
})

trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B",
    train_dataset=dataset,
    args=DPOConfig(
        output_dir="./qwen-dpo",
        learning_rate=1e-5,
        num_train_epochs=3,
        per_device_train_batch_size=2
    ),
    peft_config=LoraConfig(
        r=16,
        target_modules="all-linear",
        task_type="CAUSAL_LM"
    )
)

trainer.train()
trainer.save_model("./qwen-dpo")
```
