from datetime import datetime, timezone
from pathlib import Path
import uuid
from app.schemas.manifest import PipelineConfig, RunManifest

def generate_run_id():
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:6]
    return f"{timestamp}_{short_id}"

def create_run(config: PipelineConfig,
               dataset_version: str,
               notes: str = "",
               base_dir: str = "runs",) ->tuple[RunManifest, Path]:
    run_id = generate_run_id()
    run_dir = Path(base_dir) / run_id

    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = RunManifest(run_id=run_id,dataset_version=dataset_version, config=config, notes=notes)

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return manifest, run_dir

def load_manifest(run_dir: str | Path) -> RunManifest:
    manifest_path = Path(run_dir) / "manifest.json"
    raw_json = manifest_path.read_text(encoding="utf-8")
    return RunManifest.model_validate_json(raw_json)