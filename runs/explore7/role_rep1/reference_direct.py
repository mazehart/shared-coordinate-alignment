from pathlib import Path
source=Path(__file__).resolve().parent.parent/'profile_reference_selected/reference_direct.py'
exec(compile(source.read_bytes(),str(source),'exec'))
