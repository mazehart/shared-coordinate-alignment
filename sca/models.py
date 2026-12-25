"""Official model identifiers and configurable local snapshots; no automatic downloads."""
import os
from pathlib import Path
MODEL_ROOT=Path(os.environ.get("SCA_MODEL_ROOT",str(Path.home()/"models"))).expanduser()
MODEL_IDS={
 "llama-8b":"meta-llama/Llama-3.1-8B-Instruct",
 "qwen3-8b":"Qwen/Qwen3-8B",
 "glm4-9b":"zai-org/GLM-4-9B-0414",
 "olmo-7b":"allenai/Olmo-3-7B-Instruct",
 "qwen27b":"Qwen/Qwen3.6-27B",
}
OVERRIDE={"llama-8b":"PERSONA_MODEL","qwen27b":"PERSONA_JUDGE"}
def model_path(key):
 override=os.environ.get("SCA_"+key.upper().replace("-","_")+"_PATH") or os.environ.get(OVERRIDE.get(key,""))
 if override: return str(Path(override).expanduser())
 local=MODEL_ROOT/MODEL_IDS[key].split("/")[-1]
 if local.is_dir() or os.environ.get("SCA_MODEL_ROOT"): return str(local)
 try:
  from huggingface_hub import snapshot_download
  return snapshot_download(MODEL_IDS[key],local_files_only=True)
 except (ImportError, OSError, ValueError):
  return str(local)
SUBJECTS={k:model_path(k) for k in MODEL_IDS if k!="qwen27b"}
LLAMA=SUBJECTS["llama-8b"]
JUDGE=model_path("qwen27b")
def resolve(path):
 if os.path.isdir(path):return path
 return {v.split("/")[-1]:model_path(k) for k,v in MODEL_IDS.items()}.get(os.path.basename(path.rstrip("/")),path)
