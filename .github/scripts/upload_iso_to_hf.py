import os
from pathlib import Path

from huggingface_hub import HfApi


token = os.environ.get("HF_TOKEN")
repo_id = os.environ.get("HF_DATASET_REPO")
iso_path = os.environ.get("ISO_PATH")

if not token:
    raise SystemExit("Set the HF_TOKEN repository secret.")
if not repo_id:
    raise SystemExit("Set the HF_DATASET_REPO repository variable (for example: username/dataset-name).")
if not iso_path:
    raise SystemExit("ISO_PATH was not provided by the workflow.")

iso_file = Path(iso_path)
if not iso_file.is_file():
    raise SystemExit(f"ISO file does not exist: {iso_file}")

HfApi(token=token).upload_file(
    path_or_fileobj=str(iso_file),
    path_in_repo=iso_file.name,
    repo_id=repo_id,
    repo_type="dataset",
    commit_message=f"Upload {iso_file.name}",
)

print(f"Uploaded {iso_file.name} to the Hugging Face dataset {repo_id}.")
