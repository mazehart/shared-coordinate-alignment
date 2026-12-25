'''Run draw 2 using the shared semantic implementation.'''
import os
from pathlib import Path
os.environ['SCA_SEED']='2'
source=Path(__file__).resolve().parent.parent/'semantic_shared.py'
exec(compile(source.read_bytes(),str(source),'exec'))
