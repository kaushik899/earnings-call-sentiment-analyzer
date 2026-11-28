# Earnings Call Sentiment Analyzer

Does management sound nervous, and does the market punish it? This project reads 188 earnings call transcripts from 10 large tech companies (2016 to 2020), scores each call for confidence and hedging, and regresses those scores against the stock's move versus the NASDAQ in the days after the call.

**Live site:** open `docs/index.html` through any web server, or enable GitHub Pages on the `docs/` folder.

## What I found

| Test | Sample | Result |
|---|---|---|
| 5 day excess return on hedge words per 1,000 words | all 188 calls | coefficient −4.28% per hedge word per 1k, p < 0.001 (clustered by company; HC3 p = 0.001), R² = 0.047 |
| Worst 5 day drawdown on hedge density | 2019 core sample, 10 companies × 4 quarters = 40 calls | coefficient −4.10%, p < 0.001 (HC3 p = 0.001), **R² = 0.243** |
| Within-company quintile sort | all calls | each company's most hedged fifth of calls averaged **−2.3%** over 5 days vs the NASDAQ, its least hedged fifth **+3.5%** |
| Overall sentiment score (0 to 10) | all calls | no significant relationship (p = 0.66) |

The specific hedge vocabulary (challenging, headwinds, softness, uncertainty, cautious, normalization, elongated, mixed, choppy, transitory) carries more signal than a general positive/negative tone score.

**Caveat.** Hedge words and the price drop both respond to the same bad news, so this shows the market reacts to tone on the day; it is not proof of a tradeable forecast. With ten companies there are only ten clusters, so treat the p values as indicative.

## How it works

```
src/parse.py          splits StreetEvents transcripts into speaker turns: presentation vs Q&A, management vs analyst, with timestamps
src/score_lexicon.py  transparent engine that fills the full JSON schema (sentiment, tone mix, hedge count, guidance, capex tone,
                      Q&A defensiveness, top 3 cautious quotes with speaker and timestamp, specificity, narrative shift)
src/score_claude.py   Claude engine: sends each call with prompt/analyst_prompt.txt and caches the JSON
src/returns.py        times each call (after the close means the next day reacts) and measures returns vs the NASDAQ Composite
src/run_pipeline.py   runs everything and the regressions (OLS, clustered and HC3 standard errors)
src/export_site.py    writes the compact data the website reads
```

```bash
pip install -r requirements.txt
python src/run_pipeline.py                  # word-list engine, no API key needed
ANTHROPIC_API_KEY=... python src/run_pipeline.py --engine claude
python src/export_site.py
```

The website also runs the word-list engine in the browser: paste any transcript and get the JSON back.

## Data

Transcripts and daily prices come from the CC0 licensed [jlh-ibm/earnings_call](https://huggingface.co/datasets/jlh-ibm/earnings_call) dataset: AAPL, AMD, AMZN, ASML, CSCO, GOOGL, INTC, MSFT, MU, NVDA. 17 of the 188 transcripts are an abridged format with a summary instead of verbatim prepared remarks; their Q&A is verbatim and is still scored.

Built by Prashasth Kaushik Guda.
