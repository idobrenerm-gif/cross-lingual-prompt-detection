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
