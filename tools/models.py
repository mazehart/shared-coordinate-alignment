"""Local model resolution for the three SCA subject models and two judges."""
import os
from pathlib import Path
MODEL_ROOT=Path(os.environ.get("SCA_MODEL_ROOT", str(Path.home()/ "models"))).expanduser()
LLAMA=os.environ.get("PERSONA_MODEL",str(MODEL_ROOT/"Llama-3.1-8B-Instruct"))
JUDGE=os.environ.get("PERSONA_JUDGE",str(MODEL_ROOT/"Qwen3.6-27B"))
SUBJECTS={
 "llama-8b":LLAMA,
 "qwen3-8b":str(MODEL_ROOT/"Qwen3-8B"),
 "glm4-9b":str(MODEL_ROOT/"GLM-4-9B-0414"),
 "olmo-7b":str(MODEL_ROOT/"Olmo-3-7B-Instruct"),
}
def resolve(path):
 if os.path.isdir(path):return path
 return {"Llama-3.1-8B-Instruct":LLAMA,"Qwen3.6-27B":JUDGE}.get(os.path.basename(path.rstrip("/")),path)
