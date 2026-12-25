'''Run draw 1 using the shared interference implementation.'''
import os
from pathlib import Path
os.environ['SCA_SEED']='1'
source=Path(__file__).resolve().parent.parent/'interference_shared.py'
exec(compile(source.read_bytes(),str(source),'exec'))
