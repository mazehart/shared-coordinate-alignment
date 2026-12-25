'''Run draw 1 using the shared role implementation.'''
import os
from pathlib import Path
os.environ['SCA_SEED']='1'
source=Path(__file__).resolve().parent.parent/'role_shared.py'
exec(compile(source.read_bytes(),str(source),'exec'))
