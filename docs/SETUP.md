# Setup

How to get API access and run the project locally. Each team member creates **their own keys** and keeps them in their own local `.env` file. Keys are never committed, sent in chat or shared between us.

Last updated: 2026-11-30 (Ido). The lecturer confirmed there is no course AI budget, so we rely on free tiers and student credit where possible.

## 1. Environment

```bash
git clone https://github.com/idobrenerm-gif/hebrew-prompt-language-detection.git
cd hebrew-prompt-language-detection
python3.11 -m venv .venv && source .venv/bin/activate   # or: conda env create -f environment.yml
pip install -r requirements.txt
cp .env.example .env        # then fill in your own values
```

## 2. Providers

| Provider | Route | Cost to us | Notes |
|---|---|---|---|
| OpenAI GPT models | Azure OpenAI in Microsoft Foundry, Azure for Students subscription | USD 100 student credit, no credit card | Microsoft-sold models (Azure OpenAI and other models with Microsoft as publisher) are paid from the credit. Some student subscriptions are restricted to certain regions. |
| Google Gemini | Google AI Studio API key | Free tier | Rate-limited per project. Free-tier inputs and outputs may be used by Google to improve its products; acceptable for our synthetic prompts, never send personal data. |
| Anthropic Claude | Claude Console API key | Paid (prepaid credits) | Claude in Microsoft Foundry is **not** available on student or credit-only Azure subscriptions, so the Azure credit cannot pay for it. |

### 2.1 Azure for Students (GPT models)
1. Sign up at https://azure.microsoft.com/free/students with your university email and verify student status. No credit card is needed.
2. Open https://ai.azure.com (Microsoft Foundry) and create a project. This also creates a Foundry resource. If creation fails with `RequestDisallowedByAzure`, your student subscription blocks that region: try another region (e.g. Sweden Central, East US 2, West Europe).
3. In the project: **Models + endpoints → Deploy model**. Pick a GPT model with deployment type *Global Standard*. For testing the key, the cheapest small model is enough; which generator models we use in the study is still open (see `docs/OPEN_QUESTIONS.md`).
4. Write down the **deployment name** you chose.
5. In the resource's **Keys and Endpoint** page, copy the endpoint (`https://<resource>.openai.azure.com`) and Key 1 into `.env` (`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`).
6. Recommended: in the Azure portal, **Cost Management → Budgets**, create a budget alert (e.g. at USD 25 and 50) so we see spending early.

### 2.2 Google AI Studio (Gemini)
1. Go to https://aistudio.google.com and sign in with a Google account.
2. **Get API key → Create API key**, and put it in `.env` as `GEMINI_API_KEY`.
3. Check your active limits on the AI Studio rate-limit page before large runs.

### 2.3 Anthropic (Claude)
1. Sign in at https://console.anthropic.com.
2. Add prepaid credits under **Billing** (only when we decide to use Claude as a generator; see open questions).
3. **API Keys → Create key**, and put it in `.env` as `ANTHROPIC_API_KEY`.
4. Set a monthly spend limit in the console.

## 3. Check your keys

```bash
python -m src.utils.check_api_keys
```

Prints `OK`, `SKIPPED` (no values) or `FAIL` (with the error) for each provider, without printing keys. Anthropic and Gemini are checked by listing models (no tokens billed); Azure sends one tiny chat request to your deployment.

```bash
python -m pytest tests
```

Includes guards that `.env.example` has no values and that `.env` is ignored and not tracked.

## 4. Cost rules (from the lecturer's LLM access guide)
- Debug on 10 to 50 examples before running a full dataset.
- Use cheap models while developing; scale up once everything works.
- Keep prompts and outputs short (we pay for both).
- Use batch APIs for large runs where available.
