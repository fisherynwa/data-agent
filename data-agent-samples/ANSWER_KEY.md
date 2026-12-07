# Sample data for data-agent

Upload a file and pick the schema shown. Every file was generated with known defects;
`ground_truth.json` lists the exact rows of each defect (0-based data rows: row N is line N+2 in the file or spreadsheet, after the header). "Got" is what the app returned
when these files were made (rules only, no LLM).

| File | Schema to pick | What's wrong | Expected | Got | Rows |
|---|---|---|---|---|---|
| `sales_clean.csv` | sales | No problems. | pass | pass | 1,000 |
| `sales_outliers.csv` | sales | 1% of quantity values are extreme (e.g. 50 instead of ~5). | warn | warn | 1,000 |
| `sales_missing_values.csv` | sales | 8% of unit_price cells are empty. | warn | warn | 1,000 |
| `sales_typos_and_ranges.csv` | sales | 2% region typos (e.g. 'NORTH', 'nort'); 2% discounts just above the 0.5 maximum. | warn | warn | 1,000 |
| `sales_duplicates.csv` | sales | 2% of rows are exact copies, so order_id is no longer unique. | fail | fail | 1,020 |
| `sales_missing_column.csv` | sales | The required discount column is missing. | fail | fail | 1,000 |
| `sales_heavy_missing.csv` | sales | 60% of product cells are empty. | fail | fail | 1,000 |
| `sales_messy.csv` | sales | Everything at once: outliers, empty cells, text in a number column ('tbd', '#REF!'), typos, duplicates. | fail | fail | 1,010 |
| `sales_outliers.xlsx` | sales | Same kind of data as sales_outliers.csv, as Excel. | warn | warn | 1,000 |
| `sales_clean.parquet` | sales | Clean data as Parquet. | pass | pass | 1,000 |
| `sensors_readings.csv` | None (generic checks) | A different domain, for the no-schema path: temperature spikes and 7% empty humidity. | warn | warn | 1,000 |
| `edge_semicolon.csv` | sales | Semicolon separators (European Excel export). Loads as a single column today, so the schema check fails. | (fails today) | fail | 300 |
| `edge_latin1.csv` | sales | Latin-1 encoding with accented product names. Fails to load today (encoding error). | (fails today) | error | 300 |

The two `edge_` files show loader gaps: semicolon separators and non-UTF-8 encodings.
They are here so you can test the fix once the loader handles them.
