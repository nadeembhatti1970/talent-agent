# Talent Agent

A six-role job search and application tailoring pipeline. The Researcher normalizes job listings, the Career Analyst scores them against a candidate profile, the CV Editor and Cover Letter Writer create tailored Word documents, the Document Reviewer checks them for role alignment and factual support, and the Summary Report Writer creates HTML and CSV trackers.

Each role uses OpenRouter's OpenAI-compatible Chat Completions API. The default model is `openrouter/free`, which routes requests to currently available free models. Override it with `OPENROUTER_MODEL` if needed.

## Setup

Requires Python 3.10+. Core dependencies (`openai`, `python-docx`, `pandas`, `python-dotenv`, `requests`) are installed automatically. The default job source, JobSpy, needs the optional `jobspy` extra (`python-jobspy`).

One-step setup (creates `.venv`, installs everything including JobSpy, and copies `.env.example` to `.env` if missing; uses `uv` when available, otherwise `venv` + `pip`; safe to re-run):

```bash
./scripts/setup.sh
source .venv/bin/activate
```

Manual equivalent:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[jobspy]'
cp .env.example .env
```

On Debian/Ubuntu, install into a virtual environment instead of the system Python (which may be marked as externally managed). With `uv`, the equivalent is:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e '.[jobspy]'
cp .env.example .env
```

If you only use `reed`, `adzuna`, `apify` or local `--jobs` files, `-e .` without the extra is enough.

Then run the installed command from the project directory. To use `talent-agent` directly without typing `.venv/bin/`, activate the environment once in each terminal:

```bash
source .venv/bin/activate
talent-agent run --search
```

Alternatively, install the project as an editable uv tool with `uv tool install --editable .`; ensure `~/.local/bin` is on your `PATH`, then `talent-agent run --search` works without activating `.venv`.

Set `OPENROUTER_API_KEY` in `.env`. A free OpenRouter account and key are required. The key stays local and must never be committed.

## Run from Jupyter

Open [`notebooks/run_talent_agent.ipynb`](notebooks/run_talent_agent.ipynb) with a Jupyter kernel using the project's virtual environment, then run its cells from top to bottom. The notebook runs the equivalent of `talent-agent run --search`, using `config/search.json`, the default candidate CV, and credentials from `.env`; set `JOB_SOURCE` and its credentials (see "Job search sources") in `.env` before running.

## Run with local job data

Supply job listings as a JSON array with `title`, `company`, `location`, `url`, and `description` fields (the CLI normalizes common scraper field names too). Include `employment_type` and `salary` or `salaryRange` for best results with the job type and compensation filters. The included candidate CV at `candidate/master_cv.docx` is the default; override it with `--cv` if needed. The LinkedIn profile URL is configured in `talent_agent/settings.py` and can be overridden with `--linkedin-url`.

```bash
talent-agent run --jobs examples/jobs.json
```

Artifacts are written under `outputs/YYYY-MM-DD/` by default. For repeat runs on the same day, pass `--run-id` to avoid replacing the prior run, for example `--run-id evening`.

## Output settings

The `output` object in [`config/search.json`](config/search.json) controls the output root, whether date-named subfolders are used, the date format, artifact filenames, tracker formats, and application document format. Defaults keep artifacts in `outputs/YYYY-MM-DD/`, write the raw and prioritized job data as JSON, create HTML and CSV trackers, and save tailored applications as DOCX. Application documents can also be written as Markdown (`md`).

CLI overrides are available, for example:

```bash
talent-agent run --jobs examples/jobs.json --output-dir ./job-results \
  --no-dated-subfolders --application-format md --tracker-format html
```

Use `--tracker-format html --tracker-format csv` to generate both tracker formats. Artifact filenames can be changed in the config file or with `--raw-jobs-filename`, `--prioritized-jobs-filename`, `--tracker-html-filename`, and `--tracker-csv-filename`.

## Job search sources

`talent-agent run --search` fetches listings from the source or comma-separated sources named by `JOB_SOURCE` in `.env`:

```dotenv
JOB_SOURCE=jobspy,reed
```

Each source needs its own dependencies and credentials. Sources are queried in the listed order and their results are interleaved before applying `max_results` to each keyword, employment type, and location search. A source timeout, rate limit, or malformed response is logged and skipped for that query; the search continues with the remaining sources and the next query. If every source fails for a query, that query contributes no listings instead of stopping the run. Duplicate sources and invalid names are still rejected.

| `JOB_SOURCE` | Cost | Setup |
|---|---|---|
| `jobspy` (default) | Free | `pip install -e '.[jobspy]'`; optional `JOBSPY_SITES` (`linkedin`, `indeed`, `glassdoor`) and `JOBSPY_COUNTRY` |
| `reed` | Free API key | `REED_API_KEY` (UK jobs) |
| `adzuna` | Free API key | `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, optional `ADZUNA_COUNTRY` (default `gb`) |
| `apify` | Paid actor | see below |

`jobspy` scrapes LinkedIn's public guest pages, which LinkedIn's terms prohibit and which it rate-limits; use it for low-volume personal searches. `reed` and `adzuna` are official APIs and the safest choice. When `max_results` is `null`, these sources fall back to 50 results per search.

LinkedIn 429 responses are rate limits, not fatal errors. The pipeline suppresses JobSpy's repeated `ERROR:jobspy.linkedin ... 429` lines, prints one concise warning, keeps any partial results, and retries a fully blocked LinkedIn query once. To improve coverage, set `JOBSPY_PROXIES` to a comma-separated proxy list, or increase `JOBSPY_QUERY_DELAY_SECONDS` to space queries out. `JOBSPY_RETRY_DELAY_SECONDS` controls the delay before the single retry. When JobSpy returns a LinkedIn row with no description, the pipeline fetches the public job page directly to recover it; `JOBSPY_ENRICH_LIMIT` caps how many recoveries run per query and `JOBSPY_ENRICH_DELAY_SECONDS` spaces them out.

## Search with Apify

With `JOB_SOURCE=apify`, the Researcher can call an Apify actor if `APIFY_API_TOKEN` is configured:

```bash
talent-agent run --search
```

Set `APIFY_ACTOR_ID` to an actor you have access to. The built-in request supports Curious Coder's [LinkedIn Jobs Scraper](https://apify.com/curious_coder/linkedin-jobs-scraper/input-schema) input (`keywords`, `location`, `datePosted`, and `limitPerSource`); date options are `past_24_hours`, `past_week`, `past_month`, and `any_time`. Store IDs in either `owner/actor` or `owner~actor` form are accepted. The Researcher starts actor runs asynchronously, polls for completion, then retrieves the dataset; this avoids holding a single synchronous request open while an uncapped search is running. Apify's own actor timeout and service limits still apply. For another actor, adjust the input body in `talent_agent/researcher.py`. LinkedIn access and scraping must follow the actor provider's terms and applicable site rules; the project does not automate browser login or bypass access controls.

## Search, workplace, and compensation settings

Edit [`config/search.json`](config/search.json) to set the keywords, `locations` list, `date_posted`, employment types, workplace arrangements, pay filters, security-clearance exclusion, and optional `github_profile_url`. `date_posted` accepts `past_24_hours`, `past_week` (the default), `past_month`, or `any_time`; use `any_time` to search without a posting-date restriction. Override the config for one run with `--date-posted` followed by one of those values. The GitHub URL can also be set as `GITHUB_PROFILE_URL` in `talent_agent/settings.py`. With a numeric `max_results`, the Researcher requests up to that many listings from each source and caps the combined results for each keyword, employment type, and location search at that number. Search results are then interleaved and deduplicated; there is no overall cap across searches. Set `max_results` to `null` to omit the result-limit fields from Apify requests and skip the local cap. The actor or platform may still impose its own limits. Keywords can be a string or an array. `employment_types` accepts `contract`, `permanent`, or both. `workplace_arrangements` accepts `remote`, `hybrid` (partly remote), and/or `onsite`; it defaults to all three. For example, set it to `["remote"]` to include known remote jobs only. Listings with an unknown workplace arrangement are retained for manual review; known arrangements outside the selected list are excluded. Workplace type fields supplied by the source are preferred, with listing text used as a fallback. The same setting can be overridden for one run with repeatable `--workplace-arrangement` options. Contract listings use `minimum_day_rate`; permanent listings use `minimum_annual_salary`. Hourly contract rates are converted to a daily rate using an 8-hour workday before comparison. Amounts use the configured `currency`. A listing with no parseable pay amount is kept by default; set `exclude_unknown_compensation` to `true` to reject it when the corresponding minimum is active. `include_unknown_contract_compensation` can override this for contract roles, allowing listings without a stated rate through for manual review while still enforcing the minimum on known daily or converted hourly rates. Listings whose pay period is explicitly annual are not treated as unknown day-rate roles. Set `exclude_security_clearance` to `true` to drop listings that state a clearance is required; it defaults to `false` when omitted. The CLI option `--no-exclude-security-clearance` disables the config setting for one run. Filters also apply when jobs come from a local JSON file.

The Document Reviewer runs by default (`review_documents: true`). It checks the CV and cover letter against the original CV and—when public profile content is readable—the LinkedIn profile, and flags material unsupported or contradictory claims. Missing qualifications or weaker role alignment are recorded as non-blocking notes; they do not prevent otherwise factually sound drafts from being saved. Public profile fetching is limited to HTTPS `linkedin.com/in/` pages, does not use login credentials or bypass access controls, and may be unavailable if LinkedIn requires sign-in. Unavailable profile content is explicitly marked as unverified; review still proceeds against the original CV. Blocking factual issues trigger one revision attempt followed by a final review. Documents are withheld only if material factual issues remain; the pipeline then continues to the next role and leaves the run resumable. Model commentary or planning text in a draft is rejected and retried rather than included in the document. Review findings, non-blocking notes, and LinkedIn verification status are saved in `agent_outputs/document_reviewer.json` and shown in the tracker. Set `review_linkedin_profile: false` or pass `--no-review-linkedin-profile` to skip fetching; set `review_documents: false` or pass `--no-review-documents` to skip document review.

CLI values override the file for that run, for example:

```bash
talent-agent run --search --keywords "Platform Engineer" --location "London" \
  --employment-type contract --min-day-rate 600
```

Repeat `--location` to search more than one place, for example `--location London --location Manchester`. The GitHub profile URL can be set in `config/search.json` as `github_profile_url` or overridden for one run with `--github-url`. The project default is empty; set the URL only if you want it included in generated application documents.

### Contract-focused profile

[`config/search.contract.json`](config/search.contract.json) is a contract-only profile with broader DevOps/Platform keywords, a seven-day window, a £600 day-rate floor, and all workplace arrangements. Use it for a weekly deep sweep:

```bash
talent-agent run --search --config config/search.contract.json
```

The run uses `JOB_SOURCE` from `.env` (`jobspy,reed` by default). Set `JOB_SOURCE` in `.env` if you want to add or remove a source.

`locations` is set to a single national search, with `allowed_location_terms` narrowing the results to London, the West Midlands, Manchester, Leeds, Bristol, Edinburgh, and remote listings. This avoids multiplying the query count across every city. The default [`config/search.json`](config/search.json) uses the same national-search strategy for mixed contract/permanent runs.

Sources now use their native contract filters where available: Reed sends `contract=true`, Adzuna sends `contract=1`, and the trailing `contract`/`permanent` word is removed from the keyword. Bare Reed/Adzuna amounts are inferred as day rates below £2,000 or annual salaries above £20,000. Listings with no description are flagged as `description_missing`, and duplicate listings from different sources are merged so the longest description is retained.

### Application fit and cross-run deduplication

`min_tech_overlap` (code default 60; the supplied configs use 55) and `role_family_gate` (default true) prevent strong compensation or seniority from carrying a poor technical fit into document generation. The gate recognises DevOps, Platform, SRE, Cloud, Infrastructure, Automation, MLOps, Build/Release, and Security/DevSecOps titles; set `role_family_gate: false` or pass `--no-role-family-gate` to disable it. Roles below `min_tech_overlap` are marked `filtered_tech_overlap`; raise or lower the threshold to tune the application pool.

`reapply_after_days` controls a cross-run ledger at `outputs/application_ledger.json`; the supplied configs use 14 days, while the code fallback is 30. Roles applied to within the cooldown are marked `previously_applied` and skip document generation. Pass `--ignore-ledger` to regenerate anyway, or `--reapply-after-days 0` to disable the cooldown for one run. Duplicate postings of the same company and title within a run are marked `duplicate_role` and applied to once.

`max_applications` (default null) caps document generation per run, highest score first; remaining eligible roles are marked `queued_max_applications`. The tracker now includes employment type, source, role family, day rate, IR35 status, contract length, start date, application status, previous-application date, and missing-description flag.

## Pipeline behavior

1. Researcher normalizes and deduplicates source listings into `raw_jobs.json`.
2. Employment type, workplace arrangement, and configured compensation filters are applied, then the Career Analyst returns a 0–100 match score, rationale, and contract details (rate, IR35, length, start date) per listing. Only scores at or above 70 are retained in `prioritized_jobs.json`.
3. The application gate, duplicate check, ledger cooldown, and `max_applications` cap select which qualified roles receive documents. CV Editor and Cover Letter Writer create one DOCX each per selected job in `applications/`. Documents contain no template labels, generated-document headings, or date placeholders. A configured GitHub profile URL is included in both documents. Prompts explicitly prohibit inventing candidate credentials and, for contract roles, inventing a rate, IR35 status or availability.
4. Document Reviewer checks factual support and role/client alignment against the original CV, available public LinkedIn text, and listing. It can request one revision and records final findings.
5. Summary Report Writer creates `tracker.html` and `tracker.csv`, with external job links, relative links to generated files, and document-review status.

Explicit models use JSON response mode for agent tasks that require structured output. Empty or invalid model responses are retried up to three times. If an explicitly selected reasoning-capable model reaches its output-token limit, the retry disables reasoning to reserve tokens for the requested output. If a run still stops on a model response, rerun it or select another OpenRouter model with `--model` or `OPENROUTER_MODEL`.

The pipeline requires a source of jobs. LinkedIn profile URLs are recorded as candidate context; the app does not fetch private profile data. Add candidate details and compensation preferences with CLI options or a candidate JSON file. Candidate CV and profile data are excluded from version control by `.gitignore`.

Runs save `researcher.json`, `career_analyst.json` (after each completed batch), `cv_editor.json`, `cover_letter_writer.json`, and `document_reviewer.json` under `outputs/YYYY-MM-DD/agent_outputs/`. The public LinkedIn profile text, when fetched, is cached in `linkedin_profile.json` for the run. To continue an interrupted run without repeating completed model work, pass its output directory to `--resume`, for example:

```bash
talent-agent run --resume outputs/2026-10-16
```

The saved run directory includes `run_state.json`, which records stage progress and verifies that the model, CV, candidate preferences, and raw listings still match. To resume with a different model, explicitly pass `--allow-model-change-on-resume` with `--model`; this discards saved model-generated outputs and reruns the model-backed stages from the saved listings, without repeating the external job search. Keep the saved files local; application-agent JSON includes generated CV and cover-letter text. For legacy runs without checkpoints, `--jobs outputs/2026-10-16/raw_jobs.json` still reruns analysis from the saved listings.

Application drafts are also tagged with a prompt version. When the prompts are improved, resuming a run regenerates drafts made with an older prompt while continuing to reuse other completed agent work.

## Candidate JSON (optional)

```json
{
  "name": "Candidate Name",
  "linkedin_url": "https://www.linkedin.com/in/example/",
  "github_url": "https://github.com/example",
  "target_compensation": 90000,
  "currency": "GBP",
  "minimum_match_score": 70,
  "summary": "Platform engineer focused on AWS and Kubernetes"
}
```

Run `talent-agent --help` or `talent-agent run --help` for all options.
