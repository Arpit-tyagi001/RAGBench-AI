#RAGBench AI - v1

## In Scope (What v1 Does)
- **Inputs:** Local `.md`, `.pdf`, and `.txt` files.
- **Core Rule:** Every answer must cite exact `chunk_id`s from the retrieved text.
- **Refusal Rule:** If the retrieved text does not contain the answer, the model must refuse instead of guessing.
- **Reproducibility:** Every experiment run is saved in `runs/<run_id>/manifest.json` and never overwritten.

## Out of Scope (Not in v1)
- Live web scraping or external URL fetching.
- Image, audio, or video parsing.
- Real-time streaming ingestion.