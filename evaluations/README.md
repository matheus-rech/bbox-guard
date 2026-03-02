# evaluations/

Drop evaluation runs here. Each subdirectory is one evaluation run.

## Directory structure

```
evaluations/
├── my-first-paper/
│   ├── source.pdf              ← the PDF you extracted from
│   ├── truth_boxes.json        ← ground-truth boxes (bbox-guard JSON format)
│   ├── pred_grobid.tei.xml     ← GROBID output (auto-detected)
│   ├── pred_nougat.json        ← Nougat output (auto-detected)
│   ├── pred_marker.json        ← Marker output (auto-detected)
│   └── thresholds.yml          ← (optional) run-specific thresholds
│
├── another-paper/
│   ├── paper.pdf
│   ├── ground_truth.json
│   └── pred.json
```

## Naming conventions

The workflow auto-discovers files by pattern:

| What         | Recognized names                                    |
|-------------|-----------------------------------------------------|
| **PDF**     | Any `*.pdf` file                                    |
| **Truth**   | Files starting with `truth`, `ground_truth`, or `gt` |
| **Config**  | Any `*.yml` or `*.yaml` file                         |
| **Predictions** | Everything else (auto-format-detected)          |

## How it triggers

- **Push** any new/changed file under `evaluations/` → auto-evaluates all runs
- **Pull request** touching `evaluations/` → evaluates + posts results as PR comment
- **Manual** → Actions tab → "bbox-guard evaluate" → fill in paths
- **Nightly** → re-evaluates everything at 03:00 BRT to catch environment drift
