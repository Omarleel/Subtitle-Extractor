from difflib import SequenceMatcher
from .models import Reading, Cue


def normalized(text: str) -> str:
    return ' '.join(text.split())

class Timeline:
    """Debounce transitions and backdate them to the first candidate observation.
    Keep original punctuation and line breaks; use fuzzy matching only for weaker OCR.
    """
    def __init__(self, confirmations=2, similarity=.96, exact=False):
        self.confirmations, self.similarity, self.exact = confirmations, similarity, exact
        self.active = Reading(); self.start = 0
        self.pending = None; self.count = 0; self.boundary = 0
        self.previous = None; self.cues = []

    def same(self, a, b):
        x,y=normalized(a.text),normalized(b.text)
        if x==y: return True
        return bool(x and y and min(len(x),len(y))>=12 and len(x.split())==len(y.split()) and min(a.confidence,b.confidence)<.85 and SequenceMatcher(None,x,y,autojunk=False).ratio()>=self.similarity)

    def close(self, end):
        if self.active.text and end>self.start:
            self.cues.append(Cue(self.start,end,self.active.text,self.active.confidence))

    def commit(self):
        self.close(self.boundary)
        self.active=self.pending; self.start=self.boundary
        self.pending=None; self.count=0

    def feed(self, ms, reading):
        if self.previous is not None and ms<self.previous:
            raise ValueError('PTS no monotónico')
        edge=ms if self.exact or self.previous is None else (self.previous+ms)//2
        if self.same(self.active,reading):
            self.pending=None; self.count=0
            if reading.confidence>self.active.confidence: self.active=reading
        else:
            if self.pending is not None and self.same(self.pending,reading):
                self.count+=1
                if reading.confidence>self.pending.confidence: self.pending=reading
            else:
                self.pending=reading; self.count=1; self.boundary=edge
            if self.count>=self.confirmations: self.commit()
        self.previous=ms

    def finish(self, end):
        # Unconfirmed final blank still closes at its observed boundary; a single
        # unconfirmed new text is intentionally treated as noise (unless confirmations=1).
        if self.pending is not None and not self.pending.text:
            self.commit()
        self.close(end)
        return list(self.cues)
