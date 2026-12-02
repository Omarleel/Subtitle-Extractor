from .models import Cue

def timestamp(ms: int) -> str:
    h,r=divmod(ms,3600000); m,r=divmod(r,60000); s,ms=divmod(r,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'

def render(cues: list[Cue]) -> str:
    blocks=[]; previous=0
    for c in cues:
        if c.start_ms<previous or c.end_ms<=c.start_ms or not c.text.strip():
            raise ValueError('Subtítulo vacío, intervalo inválido o superpuesto')
        text='\n'.join(line.strip() for line in c.text.splitlines() if line.strip())
        blocks.append(f'{len(blocks)+1}\n{timestamp(c.start_ms)} --> {timestamp(c.end_ms)}\n{text}')
        previous=c.end_ms
    return '\n\n'.join(blocks)+('\n' if blocks else '')
