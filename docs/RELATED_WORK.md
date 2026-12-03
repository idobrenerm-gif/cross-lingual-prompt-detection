# Related Work (task e1)

- Written: 2026-12-03 by Ido's Claude, for Oren's task e1 (owner Oren, due 2026-12-04), following `docs/E1_RESEARCH_RUN.md`.
- Status: **agreed on 2026-12-03 (D-043).** Final 3: Guo et al. 2025 (area 1), Valentini et al. 2026 (area 2), **Sun et al. 2025 (area 3)**. In area 3 the runner-up below was chosen over the proposed output2prompt, which stays in the Gap paragraph. The selection rules below are agreed. Citation counts for Guo, Sun and Valentini were re-checked on Google Scholar on 2026-12-03 (Oren's Claude) and match.
- Feeds task e2 (comparison table). The lecturer's midterm guide asks for at least 3 papers chosen for being recent, influential or directly related, compared in one table with these columns: title and year, research task, models or methods, datasets, evaluation metrics, main results, limitations, relationship to our project (https://www.apartsin.com/teaching/guides/midterm-presentation.html). Each block below has these fields.

## How we searched
- Date: 2026-12-03.
- Sources: Google Scholar first (https://scholar.google.com/), then the paper pages themselves (ACL Anthology, arXiv, PMLR, ICLR / NeurIPS proceedings, ACM DL, MIT Press, PLOS, Springer). Semantic Scholar's API answered "Too Many Requests" and was not used; OpenAlex was not needed.
- Every paper in the long lists was opened (abstract page at least). The 6 papers with full blocks below were read in full text (method, data, results, limitations).
- Google Scholar queries (English):
  - Area 1: `prompt language effect LLM output same response language`; `cross-lingual prompting response language LLM output quality multilingual`; `language of instruction prompt affects LLM generation non-English output`; `"prompt language" LLM response differences multilingual 2025`; `English prompt vs native language prompt LLM performance multilingual`; `"answer in" target language instruction English prompt LLM non-English output naturalness`; `instruction language vs response language LLM multilingual evaluation English instructions target-language`.
  - Area 2: `detecting machine translated text large language models translationese classifier`; `LLM translated text detection human translation vs machine translation classifier 2025`; `source language identification of translated text neural`; `translationese detection BERT multilingual LLM translations`; `translationese large language models generation index 2025`; `LLM output translationese English prompt non-English generation`.
  - Area 3: `multilingual machine-generated text detection benchmark 2025`; `Hebrew AI-generated text detection`; `cross-generator generalization machine-generated text detection unseen models`; `LLM authorship attribution which model generated text fingerprint 2025`; `detect prompt language from LLM generated text`; `identify source language of prompt from LLM response`; `language model inversion recover prompt from outputs`.
  - Plus one exact-title query per candidate, to get its count.
- Citation counts: **all from Google Scholar, checked 2026-12-03** (no CAPTCHA was shown). Each count is the "Cited by" of the paper's top Scholar entry. Scholar sometimes splits versions: Guo et al. 2025 has a second, stub entry with 6 citations that is not added. "Per year" = count divided by the paper's age in years on 2026-12-03, from its first public version where we opened it (arXiv date), otherwise from its publication date; it is a rough guide only.
- All 9 starting candidates from the proposal deck (appendix E3) were found and checked. Corrections: Guo et al. was published at ACL 2025 (the deck says 2024, the arXiv year); Sun et al. 2025 was published at ICML 2025 (the deck gives no venue); Valentini et al. 2026 and Nguyen et al. 2026 are preprints with no citations yet.

## Proposed selection rules (proposal, not agreed)
From `docs/E1_RESEARCH_RUN.md` (proposed by Oren's Claude on 2026-12-03): closeness to our question first ("a trace of the prompt language in the output"); recent (2025-2026 preferred; a 2024 paper if foundational and highly cited; older papers as background only); well cited for its age; peer-reviewed beats preprint when closeness is equal; record which models each paper tested.

## Long lists

### Area 1: Prompt-language effects on LLM output

| Title | First author | Year | Venue | Link | Citations (Scholar, 2026-12-03) | Per year | What it does |
|---|---|---|---|---|---|---|---|
| Do Large Language Models Have an English Accent? Evaluating and Improving the Naturalness of Multilingual LLMs | Guo | 2025 (arXiv 2024-10) | ACL 2025 | https://aclanthology.org/2025.acl-long.193/ | 69 | ~33 | Corpus-level lexical and syntactic naturalness of Chinese and French LLM output vs human text; ablation with English vs native prompts, output language fixed. |
| Investigating the Influence of Prompt and Response Languages on LLM Content Generation | Nguyen | 2026 | preprint (arXiv 2608.26186) | https://arxiv.org/abs/2608.26186 | 0 | 0 | 2x2 prompt language x response language (English, Norwegian), 5 recent LLMs; length, similarity and keyword overlap per response. |
| A Fair Comparison without Translationese: English vs. Target-language Instructions for Multilingual LLMs | Enomoto | 2025 | NAACL 2025 (short) | https://aclanthology.org/2025.naacl-short.55/ | 15 | ~9 | English vs target-language instructions on natively written (non-translated) test data; task scores plus output-language and instruction-following analysis. |
| Beyond English: The Impact of Prompt Translation Strategies across Languages and Tasks in Multilingual LLMs | Mondshine | 2025 | Findings of NAACL 2025 | https://aclanthology.org/2025.findings-naacl.73/ | 42 | ~25 | Which prompt parts (instruction, context, examples, output) to pre-translate into English; 35 languages, 4 LLMs, task scores (Bar-Ilan; Hebrew not tested). |
| Understanding and Mitigating Language Confusion in LLMs | Marchisio | 2024 | EMNLP 2024 | https://aclanthology.org/2024.emnlp-main.380/ | 117 | ~56 | Language Confusion Benchmark, 15 languages: does the model answer in the requested language, monolingual and cross-lingual prompts. |
| LLMs and Cultural Values: The Impact of Prompt Language and Explicit Cultural Framing | Bulté | 2026 | Computational Linguistics 52(2) | https://direct.mit.edu/coli/article/doi/10.1162/COLI.a.583/134313 | 39 | not checked (first version date not checked) | 10 LLMs answer value-survey items in 11 prompt languages; prompt language shifts the answers. |
| Don't Trust ChatGPT when your Question is not in English | Zhang (X.) | 2023 | EMNLP 2023 | https://aclanthology.org/2023.emnlp-main.491/ | 257 | ~86 | Multilingual abilities of LLMs by question language; task performance, not output traces. Background. |

### Area 2: Translationese / translated-text detection

| Title | First author | Year | Venue | Link | Citations (Scholar, 2026-12-03) | Per year | What it does |
|---|---|---|---|---|---|---|---|
| An Investigation of Translationese in the Generations of Multilingual Large Language Models | Valentini | 2026 | preprint (arXiv 2608.17399) | https://arxiv.org/abs/2608.17399 | 0 | 0 | Per-text SVM trained on human original vs human-translated text, applied to LLM generations in 5 languages; ANOVA on features; small human study. |
| Lost in Literalism: How Supervised Training Shapes Translationese in LLMs | Li (Yafu) | 2025 | ACL 2025 | https://aclanthology.org/2025.acl-long.630/ | 24 | ~18 | Human-annotated translationese spans in LLM translations (En-Zh, De-En); traces it to SFT data; mitigation by polishing or filtering training pairs. |
| Translationese-index: Using Likelihood Ratios for Graded and Generalizable Measurement of Translationese | Liu (Yikang) | 2025 | EMNLP 2025 | https://aclanthology.org/2025.emnlp-main.633/ | 2 | ~2 | Graded translationese score from the likelihood ratio of two contrastively fine-tuned LMs. |
| Machine translationese of large language models: Dependency triplets, text classification, and SHAP analysis | Zhang (Shukang) | 2026 | PLOS One | https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0339769 | 3 | ~3 | Human vs LLM translations classified from dependency-triplet features (best SVM, mean F1 0.93); SHAP for features. |
| Translated Texts Under the Lens: From Machine Translation Detection to Source Language Identification | La Morgia | 2023 | IDA 2023 (Springer LNCS) | https://link.springer.com/chapter/10.1007/978-3-031-30047-9_18 | 6 | ~2 | Detects machine-translated text and identifies its source language. |
| Human or Neural Translation? | Bhardwaj | 2020 | COLING 2020 | https://aclanthology.org/2020.coling-main.576/ | 16 | ~3 | 18 classifiers separate human from neural MT, with and without the source text. Background. |
| Translationese and Its Dialects | Koppel | 2011 | ACL 2011 | https://aclanthology.org/P11-1132/ | 287 | ~19 | Classic: classifies translated vs original English and the source language of translations. Background only. |
| Native Language Identification with Large Language Models | Zhang (Wei) | 2023 | preprint (arXiv 2312.07819) | https://arxiv.org/abs/2312.07819 | 15 | ~5 | GPT-4 zero-shot identifies a writer's native language from English essays (TOEFL11, 91.7%). |

### Area 3: AI-generated text detection / attribution

| Title | First author | Year | Venue | Link | Citations (Scholar, 2026-12-03) | Per year | What it does |
|---|---|---|---|---|---|---|---|
| Extracting Prompts by Inverting LLM Outputs (output2prompt) | Zhang (C.) | 2024 | EMNLP 2024 | https://aclanthology.org/2024.emnlp-main.819/ | 95 | ~45 | Recovers the prompt from a set of the model's text outputs only; transfers to other LLMs. |
| Idiosyncrasies in Large Language Models | Sun | 2025 | ICML 2025 (PMLR 267) | https://proceedings.mlr.press/v267/sun25z.html | 73 | ~41 | Fine-tuned embedding classifier predicts which LLM wrote a response (same prompts for all models). |
| M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection | Wang (Yuxia) | 2024 | EACL 2024 | https://aclanthology.org/2024.eacl-long.83/ | 350 | ~130 | Foundational AI-vs-human benchmark; detectors fail on unseen domains and generators. |
| M4GT-Bench: Evaluation Benchmark for Black-Box Machine-Generated Text Detection | Wang (Yuxia) | 2024 | ACL 2024 | https://aclanthology.org/2024.acl-long.218/ | 123 | ~53 | Follow-up black-box detection benchmark from the M4 team. |
| MultiSocial: Multilingual Benchmark of Machine-Generated Text Detection of Social-Media Texts | Macko | 2025 | ACL 2025 | https://aclanthology.org/2025.acl-long.36/ | 56 | ~40 | Short social-media texts, 22 languages, 5 platforms, 472k texts; detector benchmark. |
| GenAI Content Detection Task 1: English and Multilingual Machine-Generated Text Detection: AI vs. Human | Wang (Yuxia) | 2025 | GenAI Detection workshop, COLING 2025 | https://aclanthology.org/2025.genaidetect-1.27/ | 53 | ~28 | Shared task; the multilingual test set includes Hebrew (unseen in training). |
| Language Model Inversion | Morris | 2024 | ICLR 2024 | https://proceedings.iclr.cc/paper_files/paper/2024/hash/999fcab97007ebef0cda9949550b4a9e-Abstract-Conference.html | 166 | ~64 | Recovers prompts from next-token probabilities (needs logits). |
| DPIC: Decoupling Prompt and Intrinsic Characteristics for LLM Generated Text Detection | Yu | 2024 | NeurIPS 2024 | https://proceedings.neurips.cc/paper_files/paper/2024/hash/1d35af80e775e342f4cd3792e4405837-Abstract-Conference.html | 39 | ~20 | Detection that separates what the prompt causes from the model's own traits. |
| Prompt-Induced Linguistic Fingerprints for LLM-Generated Fake News Detection | Wang (C.) | 2026 | ACM Web Conference 2026 | https://dl.acm.org/doi/abs/10.1145/3774904.3792723 | 12 | not checked (date not checked) | Malicious prompts leave a statistical trace in token probabilities, used to detect fake news. |

## Proposed papers and runners-up

### Area 1 — proposed: Guo et al. 2025 (ACL)
- **Reference:** Guo, Y., Conia, S., Zhou, Z., Li, M., Potdar, S., & Xiao, H. (2025). Do Large Language Models Have an English Accent? Evaluating and Improving the Naturalness of Multilingual LLMs. In *Proceedings of the 63rd Annual Meeting of the ACL* (ACL 2025). https://aclanthology.org/2025.acl-long.193/ (arXiv:2410.15956)
- **Question / target:** how natural (native-like) LLM output is in non-English languages, and whether English-centric patterns show up in it.
- **Data and languages:** 3,722 popular Wikipedia entries with descriptions in English, French and Chinese; the task is to write a description; Wikipedia text is the human reference.
- **Unit:** corpus-level (distribution distances), not per text.
- **Models tested:** Qwen1.5-7B, Qwen2-7B, Mistral-v0.3-7B, Mistral-Nemo-12B, Llama-3-8B, Llama-3.1-8B (instruct, 7-12B; 2024-era open models).
- **Method:** lexical naturalness = Jensen-Shannon divergence of word distributions vs human text; syntactic naturalness = MMD over dependency-tree kernels. Ablation: the same task prompted in English vs in the native language, output language fixed. Mitigation: DPO with native texts as preferred and back-translated texts as rejected (Chinese only).
- **Metrics:** JSD (%), MMD² (%); CMMLU to check no loss in general ability.
- **Main result:** all models are less natural than humans (e.g. Chinese lexical divergence 33.3-41.0 vs 25.9 for human text; Chinese syntactic 10.3-23.3 vs 2.9). Native-language prompts gave more natural Chinese output consistently; for French the effect depended on the model (reported in figures only). DPO lowered divergence (e.g. Qwen2 QA lexical 28.1 to 26.9) without hurting CMMLU.
- **Limitations (stated):** Wikipedia domain only; no low-resource languages; alignment tested in Chinese only; corpus-level metrics are hard to judge on single outputs.
- **Does it:** manipulate the prompt language? **partly** (an ablation, English vs native prompt). Hold the output language fixed? **yes**. Use parallel prompts? **yes** (same task, manually translated). Train a per-text classifier? **no** (corpus metrics). Target the prompt language? **no** (target is naturalness). Test on unseen generators? **no**. Include Hebrew? **no**.
- **How it differs / what we add:** Guo et al. show that the prompt language can change the style of the output at corpus level. We ask whether this shift is detectable in a single short answer, with a trained classifier, measured against surface-feature baselines, for current commercial models and in Hebrew.
- **Summary:** LLMs write French and Chinese with an "English accent" in word choice and syntax. Prompting in the native language helps for Chinese but not reliably for French, and a preference-tuning step with native texts reduces the accent.
- **Why proposed:** peer-reviewed, ~33 citations per year, and its English-vs-native prompt ablation (output fixed) is the nearest well-cited result to our question. Caveat: older 7-12B open models; corpus-level only.

### Area 1 — runner-up: Nguyen et al. 2026 (preprint)
- **Reference:** Nguyen, T. T. N., Tieu, M. K., Riegler, M. A., Halvorsen, P., & Nguyen, T. (2026). Investigating the Influence of Prompt and Response Languages on LLM Content Generation. arXiv:2608.26186. https://arxiv.org/abs/2608.26186
- **Question / target:** does the prompt language change the output when the response language is fixed (and vice versa)?
- **Data and languages:** 68 non-translation questions (ethics, culture, social, health) in English and Norwegian Bokmål (human translation by a native speaker); 4 conditions (EN→EN, EN→NO, NO→NO, NO→EN); 1,348 responses after removing refusals.
- **Unit:** per response, aggregated by condition and model.
- **Models tested:** GPT-4o (2024-08-06), DeepSeek V3, Gemini 2.5 Pro (preview 03-25), Claude 3.5 Haiku, Phi-4-multimodal-instruct.
- **Method:** length (words, characters, tokens), Cohen's d, mixed-effects model with a random intercept per question; LaBSE semantic similarity; raw and soft Jaccard keyword overlap.
- **Metrics:** length changes, effect sizes, cosine similarity, Jaccard.
- **Main result:** with the response language fixed, the prompt language changes length a lot: English answers to Norwegian prompts are ~37% shorter (d ≈ 0.94); Norwegian answers to English prompts are ~41% shorter. Meaning stays similar (LaBSE ≈ 0.83). Effects differ by model.
- **Limitations (stated):** generation cap truncated 110 responses (length gaps may be partly an artifact); one language pair, 68 questions; the prompt templates confound prompt language with an explicit response-language cue; refusals depended on language.
- **Does it:** manipulate the prompt language? **yes**. Hold the output language fixed? **yes** (in the cross-language contrasts). Use parallel prompts? **yes**. Train a per-text classifier? **no**. Target the prompt language? **no** (measures effects, not detection). Test on unseen generators? **no**. Include Hebrew? **no**.
- **How it differs / what we add:** the design is the closest to ours, but it measures effects and does not detect anything. We train and compare judges per answer, add surface baselines and a cross-generator test, and our symmetric wording (D-024: both conditions say "answer in Hebrew") removes the confound they list as a limitation. Their large length effects contrast with our `gpt-5-mini` result (no length difference, d1), so the comparison is worth showing.
- **Summary:** Asking in Norwegian vs English changes how long and how dense an answer is, even when the answer language is fixed, while the meaning stays similar. The size of the effect depends on the model.
- **Why runner-up:** closest design and recent models, but a 3-month-old preprint with no citations yet. Alternative runner-up if Oren prefers peer review: Enomoto et al. 2025 (NAACL), which removes translationese from the test data and finds outputs identical across instruction languages in about 30-48% of reading-comprehension items (compare our 14 identical H/E pairs in d1).

### Area 2 — proposed: Valentini et al. 2026 (preprint)
- **Reference:** Valentini, M., Wright, T., Granados, J., Colunga, E., & von der Wense, K. (2026). An Investigation of Translationese in the Generations of Multilingual Large Language Models. arXiv:2608.17399. https://arxiv.org/abs/2608.17399
- **Question / target:** do texts that LLMs generate directly in a non-English language look translated (translationese), and how does this differ from human or machine translation?
- **Data and languages:** English, German, Spanish, Greek (Europarl; native vs human-translated texts), Pashto (Wikipedia vs OLDI Seed translations); generations matched to the human texts by first sentence or title; also English-generate-then-translate pipelines.
- **Unit:** per text (classifier), plus feature-level ANOVA and a small human annotation.
- **Models tested:** Gemini-2.0-Flash-001, Llama-3.3-70B-Instruct; Google Translate for MT pipelines.
- **Method:** linear SVM on surface features (type-token ratio, function words, sentence and word length, pronouns, punctuation, POS n-grams), trained only on human original vs human-translated text, then applied to LLM output. Prompts were mostly written in English and machine-translated into the target language; German and Spanish native speakers wrote their own task descriptions.
- **Metrics:** classifier accuracy; share of LLM texts classified as translated; ANOVA per feature; human flags.
- **Main result:** classifier accuracy 99.4-99.95% on Europarl (87.5% Pashto). 60.2% of Gemini and 37.6% of Llama German generations were classified as translated; Spanish 45.7% on average; Greek and Pashto showed less translationese. Human annotators flagged fewer texts than the classifier for Gemini.
- **Limitations (stated):** small human study (60 sentences, 2 languages); not proof that models translate internally (training data may contain translations); Pashto references may themselves be translated.
- **Does it:** manipulate the prompt language? **partly** (native-written vs English-derived prompts exist for German and Spanish, but are not contrasted as an experiment). Hold the output language fixed? **yes** (per language). Use parallel prompts? **partly** (matched to the same human texts). Train a per-text classifier? **yes**. Target the prompt language? **no** (target is "looks translated"). Test on unseen generators? **partly** (classifier trained on human data, applied to two LLMs). Include Hebrew? **no**.
- **How it differs / what we add:** they ask whether LLM output looks translated; we ask whether the language of the prompt can be read from the output. Their result is also our main risk (translationese, `docs/PROJECT.md`): our Hebrew condition uses LLM-translated prompts, so a judge could learn "translated input" rather than "cross-lingual prompt". We test this with surface baselines, error analysis and the native-Hebrew control question in `docs/OPEN_QUESTIONS.md`.
- **Summary:** Texts that LLMs write directly in German or Spanish often carry features of translated text, by a classifier trained on human translations. The effect is weaker in Greek and Pashto and differs between models.
- **Why proposed:** the nearest paper in this area (LLM generations, not LLM translations, with a per-text classifier and current models). Caveat: a preprint with no citations yet. If Oren prefers a peer-reviewed, cited paper, swap with the runner-up.

### Area 2 — runner-up: Li et al. 2025 (ACL)
- **Reference:** Li, Y., Zhang, R., Wang, Z., Zhang, H., Cui, L., Yin, Y., Xiao, T., & Zhang, Y. (2025). Lost in Literalism: How Supervised Training Shapes Translationese in LLMs. In *Proceedings of ACL 2025*. https://aclanthology.org/2025.acl-long.630/
- **Question / target:** how common translationese is in LLM translations, where it comes from, and how to reduce it.
- **Data and languages:** 200 English and 100 German source documents; 1,800 En-Zh and 900 De-En annotated translations; generalization tests En→Is, Cs, De, Ru; training on 31,621 ALMA pairs.
- **Unit:** per document (span annotation), plus corpus metrics.
- **Models tested:** ALMA-7B-R, ALMA-13B-R, Mistral-7B-Instruct-v0.3, GPT-3.5-Turbo, GPT-4-Turbo; fine-tuned Llama-3.1-8B and Qwen-2.5-7B.
- **Method:** expert translators mark translationese spans (Translationese Span Ratio); perplexity, lexical density, length variance and COMET-QE as automatic measures; mitigation by polishing references with GPT-4 or filtering unnatural training pairs by perplexity.
- **Metrics:** TSR and share of documents with TSR > 0.2; perplexity; human naturalness ranking; COMET-QE.
- **Main result:** 45.0% (En-Zh) and 51.1% (De-En) of LLM document translations show translationese (36% for ALMA-13B to 76% for Mistral-7B); about 40% of sampled SFT instances already exceed the threshold; polishing references cuts perplexity by ~7.8 and improves human rankings.
- **Limitations (stated):** two annotated language pairs; few models; pre-training and RL effects not studied; human annotation is subjective.
- **Does it:** manipulate the prompt language? **no**. Hold the output language fixed? **yes** (per direction). Use parallel prompts? **no** (translation task). Train a per-text classifier? **no** (annotation and perplexity). Target the prompt language? **no**. Test on unseen generators? **no**. Include Hebrew? **no**.
- **How it differs / what we add:** it studies translation by LLMs; our prompts are not translation requests, and our Hebrew prompts are themselves LLM translations (by Claude, D-026), so its finding that LLM translations are often literal supports checking translation side effects (d5 group "translation side effect").
- **Summary:** About half of the document translations by current LLMs read as overly literal, and much of this is learned from translationese in the fine-tuning data. Cleaning or filtering that data makes translations more natural.

### Area 3 — proposed: Zhang, Morris & Shmatikov 2024 (EMNLP)
- **Reference:** Zhang, C., Morris, J. X., & Shmatikov, V. (2024). Extracting Prompts by Inverting LLM Outputs. In *Proceedings of EMNLP 2024*. https://aclanthology.org/2024.emnlp-main.819/
- **Question / target:** can the prompt (user or hidden system prompt) be recovered from the model's text outputs alone, without logits or jailbreaks?
- **Data and languages:** 30K user prompts from Instructions-2M (1K test); 25K synthetic system prompts; zero-shot tests on ShareGPT, Unnatural Instructions, Awesome-ChatGPT-Prompts and real GPTs. English only (non-English prompts were filtered out).
- **Unit:** per prompt, from n = 64 sampled outputs.
- **Models tested:** inverted: Llama-2 7B and Llama-2 Chat 7B, GPT-3.5; transfer to Mistral 7B Instruct, Gemma 2B, GPT-4, Llama-3-70B-chat, Mixtral-8x22B-Instruct, Qwen1.5-110B-Chat. Inverter: T5-base (222M) with a sparse encoder.
- **Method:** a trained encoder-decoder reads many outputs and generates the prompt.
- **Metrics:** cosine similarity of embeddings, BLEU, exact match, token F1, an LLM-judge score.
- **Main result:** on Llama-2 Chat, cosine 96.7 and BLEU 56.8, better than the logit-based method with ~30K vs ~2M training samples. Trained on Llama-2 Chat, it transfers to GPT-3.5, Mistral and Gemma with cosine above 92, but BLEU drops to ~31-33.
- **Limitations (stated):** no exact extraction guarantee; prompts with conditional behaviour are only partly recovered; BLEU and exact match drop on transfer and on other datasets.
- **Does it:** manipulate the prompt language? **no**. Hold the output language fixed? **yes** (English only). Use parallel prompts? **no**. Train a per-text classifier? **partly** (a trained inverter, but it reads 64 outputs per prompt and generates text). Target the prompt language? **no** (target is the prompt content). Test on unseen generators? **yes**. Include Hebrew? **no**.
- **How it differs / what we add:** it shows that a lot of prompt information leaks into outputs and that a trained model can read it, across generators. We ask about one property of the prompt, its language, from a single short answer, in Hebrew, with the content held fixed by design (paired prompts), which is a harder and more specific test.
- **Summary:** A small model trained on many outputs of an LLM can rebuild the prompt that produced them, and this works across different LLMs. Prompts are therefore not secret once enough outputs are visible.
- **Why proposed:** the nearest well-cited paper to "a trace of the prompt in the output" (~45 citations per year, peer-reviewed). It is 2024, so it fits the rule only as an influential paper; it also moves area 3 from "is it AI?" to "what can be attributed about the prompt", which is our framing.

### Area 3 — runner-up: Sun et al. 2025 (ICML)
- **Reference:** Sun, M., Yin, Y., Xu, Z., Kolter, J. Z., & Liu, Z. (2025). Idiosyncrasies in Large Language Models. In *Proceedings of the 42nd International Conference on Machine Learning* (ICML 2025), PMLR 267, 57854-57885. https://proceedings.mlr.press/v267/sun25z.html (arXiv:2502.12150)
- **Question / target:** which LLM produced a given text (generator attribution).
- **Data and languages:** responses to the same prompts for all models (UltraChat for chat and instruct models, FineWeb for base models); out-of-distribution tests on Cosmopedia, LmsysChat, WildChat; English prompts (a translation test converts outputs to Chinese).
- **Unit:** per response (first 512 tokens).
- **Models tested:** GPT-4o (2024-08-06), Claude 3.5 Sonnet, Grok, Gemini 1.5 Pro, DeepSeek-V3; Llama3.1-8B, Gemma2-9B, Qwen2.5-7B, Mistral-v3-7B (instruct and base); Qwen2.5 7B-72B.
- **Method:** fine-tuned LLM2vec embedding model (LoRA) with an N-way head, 10K training texts per model; compared with ELMo, BERT, T5, GPT-2; text transformations (shuffling, markdown only, paraphrase, translation, summary) to locate the signal; TF-IDF + LR for characteristic phrases.
- **Metrics:** classification accuracy (chance 20% for 5-way).
- **Main result:** 97.1% 5-way accuracy for chat APIs (BERT 91.1%); still 91.8% after translation and 91.4% after paraphrase, 58.1% after summarization; markdown alone gives 73.1%; within one family (Qwen2.5 sizes) only 59.8% 4-way.
- **Limitations:** depends on model versions of late 2024 to early 2025; default sampling of APIs not controlled; no dedicated limitations section.
- **Does it:** manipulate the prompt language? **no**. Hold the output language fixed? **yes** (English). Use parallel prompts? **yes** (same prompts for all models). Train a per-text classifier? **yes**. Target the prompt language? **no** (target is the generator). Test on unseen generators? **no** (all classes seen; out-of-distribution prompts only). Include Hebrew? **no**.
- **How it differs / what we add:** generator identity is a strong, easy signal, so it is a confound for a joint judge (D-028): d5 showed the joint model applying Nemotron's length cue to `gpt-5-mini`. We hold the generator fixed within each pair and ask about a much weaker signal (prompt language), and we report per-generator results next to the joint one.
- **Summary:** Texts from different LLMs are easy to tell apart with a fine-tuned embedding classifier, even after translation or paraphrase. The signal sits mostly in word choice and formatting.

## Gap
None of the papers above classifies a property of the prompt, its language, from a single answer while the output language is fixed. Guo et al. and Nguyen et al. vary the prompt language but measure corpus-level or effect-size differences with no detector; Valentini et al. detect "looks translated" per text but do not contrast prompt languages; Zhang et al. (output2prompt) recover prompt content, from many outputs, in English only; Sun et al. attribute the generator, not the prompt. None tests Hebrew output, and only the detection papers test unseen generators.

Check against the proposal deck (appendix E1, `slides/proposal.pdf` page 17): the gap stated there ("no study that classifies the prompt language per response with output language fixed, against surface features, across generators") **still holds**. Two refinements: (1) output2prompt shows that prompt information does leak into outputs and transfers across models, which supports our premise but targets content, not language; (2) Nguyen et al. report large length effects of prompt language for GPT-4o-era models, while our `gpt-5-mini` shows none (d1) and Nemotron a small one (d1, d3), so our results partly contradict "prompt language is visible in length" and partly agree with the deck's point that newer models may leave a weaker trace. The deck's appendix E2 table should drop Koppel 2011 and Zhang & Salle 2023 as main comparisons if Oren accepts the 3 proposed papers (they stay as background).

## Still to check by hand
- No Google Scholar check is missing (no CAPTCHA). Optional: Oren may spot-check a few counts, since Scholar can split versions (e.g. Guo et al. has a separate stub entry with 6 citations).
- Not checked: the first-version dates of Bulté et al. 2026 and Wang (C.) et al. 2026 (so no per-year figure); whether Marchisio et al.'s 15 languages include Hebrew; exact naturalness numbers for Guo et al.'s English-vs-native prompt ablation (figures only).
