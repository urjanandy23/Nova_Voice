# Nova Voice dashboard guide (Power BI or Tableau)

Build a four-chart dashboard from the two CSVs in this folder:

- `eval_results.csv` (47 rows): one row per tool-calling eval case, from a single pass of
  `llama3.2` via Ollama (`evals/results_ollama_llama3.2.md`).
- `latency_runs.csv` (15 rows): one row per run per design, from `benchmarks/results_ollama.csv`.

Both files are regenerated from the saved results by `python dashboard_data/export_dashboard_data.py`.

---

## 1. Column definitions

### eval_results.csv

| Column | Type | Meaning |
|---|---|---|
| `case_id` | Text | Case ID: `S01`–`S28` are single-turn cases, `M29`–`M47` are multi-turn cases |
| `case_text` | Text | The prompt (single-turn) or the multi-turn case name |
| `turn_type` | Text | `single` or `multi` |
| `expected_tool` | Text | The correct first tool: `set_reminder`, `list_reminders`, `cancel_reminder`, `search_web`, or `none` |
| `predicted_tool` | Text | The first tool the model called, or `none` |
| `correct` | Boolean (`true`/`false`) | `true` when `predicted_tool` = `expected_tool` |
| `latency_ms` | Decimal number (all empty) | **Always empty.** The eval never times its requests, so there is no per-case latency. Don't chart it. |

### latency_runs.csv

| Column | Type | Meaning |
|---|---|---|
| `run_id` | Text | ID of the benchmark run. The `naive_full_reply` and `sentence_streaming` rows for a prompt share a `run_id`: both come from the same sentence-mode generation |
| `prompt` | Text | The benchmark prompt (5 prompts, all from the "long" set) |
| `design` | Text | `naive_full_reply`, `sentence_streaming`, or `clause_streaming` |
| `metric` | Text | Always `time_to_first_chunk` |
| `value_seconds` | Decimal number | Seconds until the first speakable chunk was ready. For `naive_full_reply` this is the time to the full reply |
| `tool_called` | Whole number | Number of tool calls in that run (1 in every row) |

---

## 2. Loading the files

### Power BI Desktop
1. **Home → Get data → Text/CSV**, then pick `eval_results.csv`. Set *File origin* to **65001: Unicode (UTF-8)** and *Delimiter* to **Comma**, then click **Transform Data**.
2. In Power Query, set the column types to match the table above. Click the type icon in each column header:
   - `correct` → **True/False**
   - `latency_ms` → **Decimal Number** (every value stays null)
   - Everything else → **Text**
3. Click **Close & Apply**.
4. Repeat for `latency_runs.csv`, with `value_seconds` as **Decimal Number** and `tool_called` as **Whole Number**.
5. Don't create a relationship between the two tables. They share no key.

### Tableau Desktop
1. **Connect → To a File → Text file**, then pick `eval_results.csv`.
2. On the Data Source page, check the type icon above each column. Set `correct` to **Boolean** and `latency_ms` to **Number (decimal)**.
3. Add `latency_runs.csv` as its own source (**Data → New Data Source → Text file**). Check that `value_seconds` is **Number (decimal)**.
4. Add `eval_results.csv` a **second** time as a pivoted source for precision and recall:
   1. **Data → New Data Source**, then pick `eval_results.csv` again.
   2. Rename the source `eval_results_pivot`.
   3. Ctrl-click the `expected_tool` and `predicted_tool` column headers, then choose **Pivot**.
   4. Rename `Pivot Field Names` to `role` and `Pivot Field Values` to `tool`.

   This source has 94 rows, two per case. Use it **only** for precision and recall. Counts and accuracy come from the plain `eval_results` source.

---

## 3. Measures and calculated fields

### Power BI (DAX)

The tool appears in two columns, `expected_tool` and `predicted_tool`, so first create a tool list to put on the chart axis. Go to **Modeling → New table**:

```DAX
Tools =
DISTINCT (
    UNION (
        SELECTCOLUMNS ( eval_results, "tool", eval_results[expected_tool] ),
        SELECTCOLUMNS ( eval_results, "tool", eval_results[predicted_tool] )
    )
)
```

Leave `Tools` unrelated to `eval_results`. The measures below read the selected tool themselves. In the `eval_results` table, create these measures with **New measure**:

```DAX
Precision =
VAR t = SELECTEDVALUE ( Tools[tool] )
VAR predicted_as_t =
    CALCULATE ( COUNTROWS ( eval_results ), eval_results[predicted_tool] = t )
VAR correct_as_t =
    CALCULATE ( COUNTROWS ( eval_results ),
                eval_results[predicted_tool] = t, eval_results[correct] = TRUE () )
RETURN DIVIDE ( correct_as_t, predicted_as_t )

Recall =
VAR t = SELECTEDVALUE ( Tools[tool] )
VAR expected_t =
    CALCULATE ( COUNTROWS ( eval_results ), eval_results[expected_tool] = t )
VAR correct_t =
    CALCULATE ( COUNTROWS ( eval_results ),
                eval_results[expected_tool] = t, eval_results[correct] = TRUE () )
RETURN DIVIDE ( correct_t, expected_t )

Support =
VAR t = SELECTEDVALUE ( Tools[tool] )
RETURN CALCULATE ( COUNTROWS ( eval_results ), eval_results[expected_tool] = t )

Overall Accuracy =
DIVIDE (
    CALCULATE ( COUNTROWS ( eval_results ), eval_results[correct] = TRUE () ),
    COUNTROWS ( eval_results )
)
```

Format `Precision`, `Recall` and `Overall Accuracy` as percentages. A slicer on `eval_results[turn_type]` filters all four measures.

In the `latency_runs` table:

```DAX
Median Latency (s) = MEDIAN ( latency_runs[value_seconds] )

P95 Latency (s) =
-- Nearest-rank p95, same as src/metrics.py:65:
-- rank = max(1, ceil(0.95 * n)); p95 = the rank-th smallest value.
VAR n = COUNTROWS ( latency_runs )
VAR r = MAX ( 1, ROUNDUP ( 0.95 * n, 0 ) )
RETURN
    MAXX (
        TOPN ( r, latency_runs, latency_runs[value_seconds], ASC ),
        latency_runs[value_seconds]
    )
```

Don't use `PERCENTILE.INC` or `PERCENTILE.EXC`. They interpolate between values and won't match the repo. With n = 5, nearest-rank p95 is simply the largest value. That holds for any n ≤ 20.

### Tableau (calculated fields)

On the **plain `eval_results`** source:

```
// Overall Accuracy
SUM(IIF([correct], 1, 0)) / COUNT([case_id])
```

On the **`eval_results_pivot`** source (see section 2):

```
// Precision
SUM(IIF([role] = "predicted_tool" AND [correct], 1, 0))
/ SUM(IIF([role] = "predicted_tool", 1, 0))

// Recall
SUM(IIF([role] = "expected_tool" AND [correct], 1, 0))
/ SUM(IIF([role] = "expected_tool", 1, 0))

// Support
SUM(IIF([role] = "expected_tool", 1, 0))
```

When `correct` is true, `expected_tool` and `predicted_tool` are the same, so with `tool` in the view these match the definitions exactly:
- **Precision:** rows where `predicted_tool` = X and `correct` = true, divided by rows where `predicted_tool` = X.
- **Recall:** rows where `expected_tool` = X and `correct` = true, divided by rows where `expected_tool` = X.

On the **`latency_runs`** source:

```
// Median Latency (s)
MEDIAN([value_seconds])

// Rank Asc   (table calculation)
RANK_UNIQUE(SUM([value_seconds]), 'asc')

// P95 Latency (s)   (table calculation, nearest-rank as in src/metrics.py:65)
WINDOW_MAX(
    IF [Rank Asc] = MAX(1, CEILING(0.95 * SIZE()))
    THEN SUM([value_seconds]) END
)
```

To make the two table calculations compute per design:
1. Put `run_id` on **Detail**.
2. For both `Rank Asc` and `P95 Latency (s)`, choose **Edit Table Calculation → Specific Dimensions**.
3. Tick only `run_id`. That restarts the calculation for each `design`.

Don't use Tableau's built-in `PERCENTILE()` function or the reference line's *Percentile* option. Both interpolate.

### Expected values (check your build against these)

| Tool | Precision | Recall | Support |
|---|---|---|---|
| cancel_reminder | 1.00 | 0.80 | 5 |
| list_reminders | 0.80 | 1.00 | 4 |
| none | 0.67 | 0.10 | 20 |
| search_web | 0.42 | 1.00 | 10 |
| set_reminder | 0.64 | 0.88 | 8 |

**Accuracy:** 27/47 = 57.4% overall (single-turn 17/28 = 60.7%, multi-turn 10/19 = 52.6%).

| Design | Median (s) | P95 (s) |
|---|---|---|
| naive_full_reply | 20.72 | 28.79 |
| sentence_streaming | 16.02 | 21.22 |
| clause_streaming | 3.34 | 18.21 |

---

## 4. The four charts

### Chart 1: Precision and recall by tool
- **Power BI:** Clustered bar chart.
  - Y-axis: `Tools[tool]`. X-axis: `Precision`, `Recall`.
  - Tooltip: `Support`.
  - Slicer: `eval_results[turn_type]`.
- **Tableau** (`eval_results_pivot` source):
  - Rows: `tool`. Columns: `Measure Values`.
  - Filter `Measure Names` to `Precision` and `Recall`. Color: `Measure Names`.
  - Tooltip: `Support`. Filter or quick filter: `turn_type`.
- **Note:** split by turn type, some tools have as few as 1–3 expected cases:
  - single-turn: cancel 2, list 3, set 5, search 6, none 12
  - multi-turn: list 1, cancel 3, set 3, search 4, none 8

  Show `Support` next to the bars so tiny samples are visible.

### Chart 2: Confusion matrix heatmap
- **Power BI:** Matrix visual.
  1. Rows: `expected_tool`. Columns: `predicted_tool`. Values: Count of `case_id`.
  2. Under **Format → Cell elements**, turn on **Background color** (gradient).
  3. Turn on **Show items with no data** for both rows and columns.
- **Tableau** (plain `eval_results`):
  - Rows: `expected_tool`. Columns: `predicted_tool`. Mark type: **Square**.
  - Color: `CNT(case_id)`. Label: `CNT(case_id)`.
- Rows are expected and columns are predicted, the same layout as the saved report. Blank cells are 0. The diagonal holds the correct predictions. The biggest off-diagonal cell is `none → search_web` = 14.

### Chart 3: Web-search over-calling on no-tool cases
- Filter: `expected_tool` = `"none"` (20 cases).
- **Power BI:** Stacked bar chart.
  - Y-axis: `predicted_tool`. X-axis: Count of `case_id`. Legend: `turn_type`.
- **Tableau:**
  - Rows: `predicted_tool`. Columns: `CNT(case_id)`. Color: `turn_type`.
- Expected result:

  | predicted_tool | single | multi | total |
  |---|---|---|---|
  | search_web | 9 | 5 | 14 |
  | set_reminder | 2 | 1 | 3 |
  | none (correct) | 1 | 1 | 2 |
  | list_reminders | 0 | 1 | 1 |

- Suggested title: "Web search called in 14 of 20 no-tool cases (one eval pass)".

### Chart 4: Latency by design, with median and p95
- **Tableau** (`latency_runs`):
  1. Columns: `design`. Rows: `SUM(value_seconds)`. Detail: `run_id`. Mark type: **Circle**, giving one dot per run.
  2. Put `Median Latency (s)` and `P95 Latency (s)` on **Detail**.
  3. Add two reference lines (**Analytics → Reference Line**, Scope: **Per Pane**):
     - Value: `Median Latency (s)` (aggregation Average), label "Median".
     - Value: `P95 Latency (s)` (aggregation Maximum), label "p95".
- **Power BI:** Power BI has no per-category reference lines on a categorical axis. Use a **Line and clustered column chart**:
  - X-axis: `design`. Column Y-axis: `Median Latency (s)`. Line Y-axis: `P95 Latency (s)`.
  - Under **Format → Lines**, set the stroke width to 0 and turn markers on, so p95 shows as a marker above each column.
  - Add a table visual of `run_id`, `design`, `value_seconds` to show the 15 individual runs.
- Sort `design` in this order: `naive_full_reply`, `sentence_streaming`, `clause_streaming`.

---

## 5. Caveats to show on the dashboard

**Latency chart.** Put this as a subtitle or text box:

> n = 5 runs per design (5 prompts × 1 repeat, "long" prompt set only). Every run
> called a tool, so each time includes a web-search round trip. Timing is LLM-only:
> time until the first speakable text chunk is ready, not until audio plays (TTS was not
> measured in this run). `naive_full_reply` and `sentence_streaming` come from the same
> generation; `clause_streaming` is a separate generation of the same prompt.

With n = 5, p95 equals the slowest run. The clause-streaming p95 (18.21 s) comes from a single slow run.

**Eval charts.** Note that the results come from **one pass** of `llama3.2` (the model is non-deterministic), with prompt hash `31829de056`.

**`latency_ms`.** The `latency_ms` column in `eval_results.csv` is **empty in every row**. The eval script (`evals/tool_calling_eval.py`) never times its requests. Don't build a per-case latency visual from it.
