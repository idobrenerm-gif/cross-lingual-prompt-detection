# Setup

How to get API access and run the project locally. Each team member creates **their own keys** and keeps them in their own local `.env` file. Keys are never committed, sent in chat or shared between us.

Last updated: 2026-12-01 (Oren). The lecturer confirmed there is no course AI budget, so we rely on free tiers and student credit where possible.

## 1. Environment

```bash
git clone https://github.com/idobrenerm-gif/cross-lingual-prompt-detection.git
cd cross-lingual-prompt-detection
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
2. Find the regions your student subscription allows: Azure portal → **Policy → Assignments → Allowed resource deployment regions → Parameters**. The Foundry region list is not filtered by this policy, so most of the regions it shows are blocked (`RequestDisallowedByAzure` / `InvalidTemplateDeployment`). On Ido's subscription (2026-11-30) North Central US and Sweden Central were blocked; Italy North worked. **The allowed regions differ between subscriptions:** on Oren's (2026-12-01) Italy North was not allowed. The allowed regions were Denmark East, Austria East, Belgium Central, Poland Central and Israel Central, and only Poland Central was also in Foundry's region list. Check that the model is available in your region in Microsoft's [region availability table](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability).
3. Open https://ai.azure.com (Microsoft Foundry) → **Create project**. Under *Advanced options* pick subscription *Azure for Students* and an allowed region, and turn off "Set up recommended resources" (App Insights costs extra).
4. Check which models have quota: **Manage → Quota → Show all**, search the model name. Most models show `0/0` on a student subscription. On Ido's subscription `gpt-5-mini` (Global Standard) had 500K TPM; `gpt-5.4-mini` had none. Oren's subscription also had 500K TPM for `gpt-5-mini` (Global Standard).
5. **Models → Deploy → Deploy a base model**, choose a model with quota, **Custom settings**, deployment type *Global Standard*, then **Deploy**. Which generator models we use in the study is still open (see `docs/OPEN_QUESTIONS.md`).
   To keep the model version fixed, open **Model version settings** and set the upgrade policy to *Opt out of automatic model version upgrades* (for an existing deployment: **Models → Edit**). Oren's deployment defaulted to *Upgrade once new default version becomes available*. Opting out does not stop Microsoft from retiring the version.
6. Write down the **deployment name** you chose.
7. On the project **Home** page, copy the API key and the *Azure OpenAI endpoint* (`https://<resource>.openai.azure.com`) and Key 1 into `.env` (`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`).
8. Recommended: in the Azure portal, **Cost Management → Budgets**, create a budget alert (e.g. at USD 25 and 50) so we see spending early. Open it from the subscription, so the budget covers only Azure for Students. The default reset period is monthly; choose *Annually* to track spending across months. For alerts at USD 25 and 50, use a USD 50 budget with *Actual cost* alerts at 50% and 100%. Alerts do not stop spending.

### 2.2 Google AI Studio (Gemini)
1. Go to https://aistudio.google.com and sign in with a Google account.
2. **Get API key → Create API key**, and put it in `.env` as `GEMINI_API_KEY`.
3. Check your active limits on the AI Studio rate-limit page before large runs.

### 2.2.1 Antigravity CLI (LLM judge, f3)
Runs Gemini from a script on a paid Google AI Pro plan, without an API key. Needed only to re-run `src/evaluation/llm_judge.py run`; the report uses the saved scores.
1. Install the CLI (https://antigravity.google/docs/getting-started); on Windows, in PowerShell: `irm https://antigravity.google/cli/install.ps1 | iex`. The desktop app does not include it.
2. Run `agy` once in an empty folder outside the repo and sign in with the Google account that has the plan.
3. In `agy`, run `/config` and keep **Use AI Credits** off, so nothing is charged beyond the plan. `/usage` shows the remaining quota.
4. `agy models` must list `gemini-helium-medium`.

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
