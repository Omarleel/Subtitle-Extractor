from pathlib import Path
import math
import av
import cv2
from ..domain.models import VideoInfo, Region
from ..application.ports import Frame
from ..application.profiling import get_profiler

class PyAVVideo:
    @staticmethod
    def _origin(s):
        return float((s.start_time or 0)*s.time_base)

    def info(self,path:Path):
        with av.open(str(path)) as c:
            s=c.streams.video[0]
            duration=float(s.duration*s.time_base) if s.duration is not None else float((c.duration or 0)/av.time_base)
            fps=float(s.average_rate or 0)
            if duration<=0: raise ValueError('El video no declara duración válida')
            return VideoInfo(s.codec_context.width,s.codec_context.height,duration,fps)

    def frames(self,path,region:Region,interval_ms:int,*,start_ms:int=0):
        if start_ms < 0:
            raise ValueError('El inicio no puede ser negativo')
        profiler = get_profiler()
        with profiler.span('open'):
            c=av.open(str(path))
        try:
            s=c.streams.video[0]; origin=self._origin(s)
            # Parallel frame decoding preserves presentation order and pixels.
            # Bound threads to avoid starving OCR preprocessing on the CPU.
            s.thread_type='AUTO'
            s.codec_context.thread_count=4
            if start_ms:
                with profiler.span('seek'):
                    c.seek(int((start_ms/1000+origin)/float(s.time_base)),stream=s,backward=True,any_frame=False)
            step=1000/float(s.average_rate or 25); last=None; next_due=0; pending=None; final_frame=None; final_duration=step
            for f in profiler.iterate('decode_next', c.decode(s)):
                profiler.increment('frames.decoded')
                if f.pts is None:
                    profiler.increment('frames.invalid_pts')
                    continue
                ms=max(0,round((float(f.pts*f.time_base)-origin)*1000))
                if ms < start_ms:
                    continue
                if last is not None and ms<=last:
                    profiler.increment('frames.non_monotonic_pts')
                    continue
                last=ms; final_frame=f; final_duration=float(f.duration*f.time_base)*1000 if getattr(f,"duration",0) else step
                # Emit previous selected frame with the next real frame boundary.
                if pending is not None:
                    profiler.increment('frames.selected')
                    yield Frame(pending[0],ms,pending[1]); pending=None
                if interval_ms and ms<next_due:
                    profiler.increment('frames.skipped_interval')
                    continue
                if interval_ms: next_due=(ms//interval_ms+1)*interval_ms
                pending=(ms,self._pixels(f,region,profiler))
            if pending is not None:
                profiler.increment('frames.selected')
                yield Frame(pending[0],pending[0]+max(1,round(final_duration)),pending[1])
            elif final_frame is not None:
                pixels=self._pixels(final_frame,region,profiler)
                profiler.increment('frames.selected')
                yield Frame(last,last+max(1,round(final_duration)),pixels)
        finally:
            with profiler.span('close'):
                c.close()

    @staticmethod
    def _pixels(frame,region,profiler):
        with profiler.span('to_bgr'):
            im=frame.to_ndarray(format='bgr24')
        with profiler.span('crop'):
            h,w=im.shape[:2]
            x0=int(region.x*w); y0=int(region.y*h); x1=min(w,math.ceil((region.x+region.w)*w)); y1=min(h,math.ceil((region.y+region.h)*h))
            return im[y0:y1,x0:x1].copy()

    def preview(self,path,seconds):
        with av.open(str(path)) as c:
            s=c.streams.video[0]; origin=self._origin(s)
            target=max(0,seconds)
            c.seek(int((target+origin)/float(s.time_base)),stream=s,backward=True,any_frame=False)
            chosen=None; actual=0
            for f in c.decode(s):
                if f.pts is None: continue
                actual=max(0,float(f.pts*f.time_base)-origin); chosen=f
                if actual>=target: break
            if chosen is None: raise ValueError('No hay fotograma en este punto')
            im=chosen.to_ndarray(format='bgr24'); h,w=im.shape[:2]
            if w>1280: im=cv2.resize(im,(1280,max(1,round(h*1280/w))),interpolation=cv2.INTER_AREA)
            ok,jpg=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,88])
            if not ok: raise ValueError('No se pudo generar vista previa')
            return jpg.tobytes(),actual
