# PriceScout: evidence of a working run

These screenshots come from one session of `python starter_client.py`. The client is connected to three MCP servers: the custom Firecrawl scraper (`starter_server.py`), SQLite, and the filesystem server. Claude is `claude-sonnet-5-5`; the model named in the instructions, `claude-sonnet-4-5-20250929`, was retired on 2026-11-30 and the Vocareum endpoint rejects it.

## 1. Scraping the four provider sites

Query:

```
scrape these sites: {'cloudrift': 'https://www.cloudrift.ai/inference', 'deepinfra': 'https://deepinfra.com/pricing', 'fireworks': 'https://fireworks.ai/pricing#serverless-pricing', 'groq': 'https://groq.com/pricing'}
```

The log line `Successfully scraped 4 out of 4 websites` confirms the result.

![Screenshot 1: scraping 4 out of 4 websites](evidence/screenshot1_scrape.png)

## 2. Comparing CloudRift and DeepInfra for DeepSeek V3

Query:

```
Compare cloudrift ai and deepinfra's costs for deepseek v3
```

Claude answers from the data saved by the first query (`extract_scraped_info` and `read_query`) and does not scrape the sites again.

![Screenshot 2: comparison answer](evidence/screenshot2_compare.png)

## 3. Pricing stored in SQLite

Query:

```
show data
```

These rows were extracted from the answers above by `DataExtractor` and written to the `pricing_plans` table through the SQLite MCP server.

![Screenshot 3: show data](evidence/screenshot3_show_data.png)
