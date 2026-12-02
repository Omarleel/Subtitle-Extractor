import cv2
import numpy as np
from ..domain.models import Reading
from ..application.profiling import get_profiler

class PaddleRecognizer:
    def __init__(self,model,device):
        profiler = get_profiler()
        with profiler.span('import_runtime'):
            from paddleocr import PaddleOCR
        params=dict(use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,device=device,engine='paddle_static')
        if model=='english':
            params.update(text_detection_model_name='PP-OCRv5_mobile_det',text_recognition_model_name='en_PP-OCRv5_mobile_rec')
        else:
            params.update(text_detection_model_name=f'PP-OCRv6_{model}_det',text_recognition_model_name=f'PP-OCRv6_{model}_rec')
        with profiler.span('initialize_pipeline'):
            self.pipeline=PaddleOCR(**params)
        self.last_key=None; self.last_read=Reading()

    def recognize(self,pixels):
        profiler = get_profiler()
        with profiler.span('cache_key'):
            # Keep one immutable ROI: bytes equality is exact and avoids hashing
            # every pixel. It also remains correct if the caller reuses a buffer.
            key=(pixels.shape,pixels.tobytes())
        if key==self.last_key:
            profiler.increment('ocr.cache_hits')
            return self.last_read
        profiler.increment('ocr.cache_misses')
        with profiler.span('preprocess'):
            h,w=pixels.shape[:2]
            if h<100 and w<1920:
                scale=min(2,1920/w); pixels=cv2.resize(pixels,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            pixels=cv2.copyMakeBorder(pixels,8,8,8,8,cv2.BORDER_CONSTANT,value=(0,0,0))
        lines=[]
        profiler.increment('ocr.inferences')
        with profiler.span('predict_setup'):
            results=self.pipeline.predict(pixels)
        # Paddle can defer inference until next(); do not time only predict().
        for result in profiler.iterate('predict_next', results):
            with profiler.span('parse_result'):
                for text,score,poly in zip(result['rec_texts'],result['rec_scores'],result['rec_polys']):
                    text=' '.join(str(text).split()); score=float(score)
                    if not text or score<.25: continue
                    pts=np.asarray(poly); x=float(pts[:,0].min()); y=float(pts[:,1].mean()); height=float(np.ptp(pts[:,1]));
                    lines.append((x,y,max(1,height),text,score))
        with profiler.span('assemble_reading'):
            rows=[]
            for item in sorted(lines,key=lambda t:t[1]):
                if rows and abs(item[1]-rows[-1][0][1])<=.55*max(item[2],rows[-1][0][2]): rows[-1].append(item)
                else: rows.append([item])
            text='\n'.join(' '.join(item[3] for item in sorted(row,key=lambda t:t[0])) for row in rows)
            confidence=sum(t[4]*len(t[3]) for t in lines)/sum(len(t[3]) for t in lines) if lines else 0.
            self.last_key=key; self.last_read=Reading(text,confidence)
        return self.last_read

class PaddleFactory:
    def __init__(self): self.key=None; self.instance=None
    def create(self,model,device):
        profiler = get_profiler()
        if self.key!=(model,device):
            profiler.increment('model.cache_misses')
            self.instance=None; self.key=None
            self.instance=PaddleRecognizer(model,device); self.key=(model,device)
        else:
            profiler.increment('model.cache_hits')
        return self.instance
