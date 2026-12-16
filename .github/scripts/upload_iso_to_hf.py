import os
from pathlib import Path

from huggingface_hub import HfApi


token = os.environ.get("HF_TOKEN")
repo_id = os.environ.get("HF_DATASET_REPO")
iso_dir = os.environ.get("PATH_ISO_ENV")
iso_name = os.environ.get("ISO_NAME")

if not token:
    raise SystemExit("Set the HF_TOKEN repository secret.")
if not repo_id:
    raise SystemExit("Set the HF_DATASET_REPO repository variable (for example: username/dataset-name).")
if not iso_dir:
    raise SystemExit("PATH_ISO_ENV was not provided by the workflow.")
if not iso_name:
    raise SystemExit("ISO_NAME was not provided by the workflow.")

iso_file = Path(iso_dir) / iso_name
if not iso_file.is_file():
    raise SystemExit(f"ISO file does not exist: {iso_file}")

repo_path = f"ISO_DUMP/{iso_file.name}"

HfApi(token=token).upload_file(
    path_or_fileobj=str(iso_file),
    path_in_repo=repo_path,
    repo_id=repo_id,
    repo_type="dataset",
    commit_message=f"Upload {repo_path}",
)

print(f"Uploaded {iso_file.name} to {repo_path} in the Hugging Face dataset {repo_id}.")
