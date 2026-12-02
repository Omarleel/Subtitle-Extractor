from dataclasses import asdict
import hashlib
from pathlib import Path
from uuid import uuid4
import os, re
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from ..application.autocorrect import AutocorrectSubtitles
from ..domain.cleanup import SUPPORTED_LANGUAGES
from ..domain.models import Region, Options, Cue
from ..domain.srt import render
from .projects import ProjectStore

class RegionBody(BaseModel):
    x:float; y:float; w:float; h:float
class JobBody(BaseModel):
    video_id:str; region:RegionBody
    profile:bool|None=None
    interval_ms:int=Field(100,ge=0,le=1000)
    confirmations:int=Field(2,ge=1,le=5)
    min_confidence:float=Field(.5,ge=0,le=1)
    similarity:float=Field(.96,ge=.8,le=1)
    model:str='small'; device:str='cpu'
    offset_ms:int=Field(0,ge=-60000,le=60000)
    target_language:str='auto'
    autocorrect:bool=False
    color_mode:str='off'
    color_hex:str=''
    color_tolerance:int=Field(36,ge=15,le=80)
class CueBody(BaseModel):
    start_ms:int=Field(ge=0); end_ms:int=Field(ge=0); text:str; confidence:float=1
class ExportBody(BaseModel):
    cues:list[CueBody]
class AutocorrectBody(BaseModel):
    cues:list[CueBody]
    target_language:str='auto'
    use_model:bool=True
class SampleColorBody(BaseModel):
    region:RegionBody
    t:float|None=Field(None,ge=0)
    target_language:str='auto'
    model:str='small'; device:str='cpu'
    color_tolerance:int=Field(36,ge=15,le=80)
class ProjectOptionsBody(BaseModel):
    interval_ms:int=Field(100,ge=0,le=1000)
    confirmations:int=Field(2,ge=1,le=5)
    min_confidence:float=Field(.5,ge=0,le=1)
    similarity:float=Field(.96,ge=.8,le=1)
    model:str='small'; device:str='cpu'
    offset_ms:int=Field(0,ge=-60000,le=60000)
    target_language:str='auto'
    autocorrect:bool=False
    color_mode:str='off'
    color_hex:str=''
    color_tolerance:int=Field(36,ge=15,le=80)
class ProjectBody(BaseModel):
    region:RegionBody|None=None
    options:ProjectOptionsBody|None=None
    cues:list[CueBody]|None=None

def build_api(reader,jobs,root:Path,corrector=None,color_sampler=None,ocr_factory=None):
    root.mkdir(parents=True,exist_ok=True)
    store=ProjectStore(root)
    active_corrector=corrector or AutocorrectSubtitles()
    app=FastAPI(title='Subtitle Extractor',version='0.1.0')
    def get_video(key):
        if not re.fullmatch('[a-f0-9]{32}',key): raise HTTPException(404,'Video no encontrado')
        path=root/key
        if not path.is_file(): raise HTTPException(404,'Video no encontrado')
        return path
    @app.get('/api/health')
    def health(): return {'ok':True}
    @app.get('/api/languages')
    def languages():
        return [{'code':code,'label':label} for code,label in SUPPORTED_LANGUAGES.items()]
    @app.get('/api/videos')
    def list_videos():
        return store.list_videos(reader,jobs)
    @app.post('/api/videos')
    def upload(file:UploadFile=File(...)):
        temp_path=root/f'.upload-{uuid4().hex}'
        limit=int(os.getenv('MAX_VIDEO_BYTES',str(20*1024**3)))
        digest=hashlib.sha256()
        try:
            with temp_path.open('wb') as f:
                size=0
                while chunk:=file.file.read(1024*1024):
                    size+=len(chunk)
                    if size>limit: raise HTTPException(413,'Video demasiado grande')
                    digest.update(chunk)
                    f.write(chunk)
            return store.register_upload(temp_path,file.filename or 'video',digest.hexdigest(),size,reader)
        except HTTPException: temp_path.unlink(missing_ok=True); raise
        except Exception as exc: temp_path.unlink(missing_ok=True); raise HTTPException(422,f'Video no válido: {exc}') from exc
        finally: file.file.close()
    @app.get('/api/videos/{key}/frame')
    def preview(key:str,t:float=Query(0,ge=0)):
        path=get_video(key)
        try:
            jpg,actual=reader.preview(path,t)
            return Response(jpg,media_type='image/jpeg',headers={'X-Frame-Time':str(actual),'Cache-Control':'no-store'})
        except Exception as exc: raise HTTPException(422,str(exc)) from exc
    @app.get('/api/videos/{key}/media')
    def media(key:str):
        path=get_video(key)
        return FileResponse(path)
    @app.get('/api/videos/{key}/project')
    def get_project(key:str):
        get_video(key)
        try: return JSONResponse(store.get_project(key,reader,jobs),headers={'Cache-Control':'no-store'})
        except FileNotFoundError: raise HTTPException(404,'Video no encontrado')
    @app.put('/api/videos/{key}/project')
    @app.post('/api/videos/{key}/project')
    def save_project(key:str,body:ProjectBody):
        get_video(key)
        try:
            region=asdict(Region(**body.region.model_dump())) if body.region is not None else None
            options=body.options.model_dump() if body.options is not None else None
            if options is not None:
                ocr_opts={k:v for k,v in options.items() if k!='autocorrect'}
                Options(region=Region(**(region or {'x':0,'y':0,'w':1,'h':1})),**ocr_opts)
            cues=[c.model_dump() for c in body.cues] if body.cues is not None else None
            store.save_project(key,reader,region=region,options=options,cues=cues)
            return {'ok':True}
        except ValueError as exc: raise HTTPException(422,str(exc)) from exc
        except FileNotFoundError: raise HTTPException(404,'Video no encontrado')
    @app.post('/api/videos/{key}/sample-color')
    def sample_color(key:str,body:SampleColorBody):
        path=get_video(key)
        if color_sampler is None:
            raise HTTPException(501,'Muestreo de color no configurado')
        try:
            region=Region(**body.region.model_dump())
            if body.target_language not in SUPPORTED_LANGUAGES:
                raise ValueError(f'Idioma no soportado: {body.target_language}')
            recognizer=ocr_factory.create(body.model,body.device) if (ocr_factory is not None and body.target_language!='auto') else None
            focus_ms=round(body.t*1000) if body.t is not None else None
            detected=color_sampler.detect(
                reader,
                path,
                region,
                target_language=body.target_language,
                recognizer=recognizer,
                focus_ms=focus_ms,
                tolerance=body.color_tolerance,
            )
            if detected is None:
                raise HTTPException(422,'No se detectó texto con contraste suficiente en la ROI')
            return {'hex':detected['hex'],'candidates':detected['candidates']}
        except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    @app.delete('/api/videos/{key}')
    def delete(key:str):
        get_video(key)
        if jobs is not None and jobs.active_for(key): raise HTTPException(409,'El video está en uso')
        store.delete(key); return {'ok':True}
    @app.post('/api/jobs',status_code=202)
    def start(body:JobBody):
        path=get_video(body.video_id)
        try: opts=Options(region=Region(**body.region.model_dump()),**body.model_dump(exclude={'region','video_id','profile','autocorrect'}))
        except ValueError as exc: raise HTTPException(422,str(exc)) from exc
        opt_dict=body.model_dump(exclude={'region','video_id','profile'})
        store.save_project(body.video_id,reader,region=body.region.model_dump(),options=opt_dict)
        post_process=(lambda cues:active_corrector.run(cues,body.target_language)) if body.autocorrect else None
        return {'id':jobs.start(path,opts,body.video_id,profile=body.profile,post_process=post_process,on_complete=lambda cues:store.save_project(body.video_id,reader,cues=cues))}
    @app.post('/api/autocorrect')
    def autocorrect(body:AutocorrectBody):
        try:
            result=active_corrector.run_with_plan([Cue(**c.model_dump()) for c in body.cues],body.target_language,use_model=body.use_model)
            return {
                'cues':[asdict(c) for c in result.cues],
                'plan':[asdict(p) for p in result.plan],
                'stats':result.stats,
            }
        except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    @app.get('/api/jobs/{key}')
    def status(key:str):
        try: return jobs.get(key)
        except KeyError: raise HTTPException(404,'Trabajo no encontrado')
    @app.get('/api/jobs/{key}/profile')
    def profile(key:str):
        try: report=jobs.get_profile(key)
        except KeyError: raise HTTPException(404,'Trabajo no encontrado')
        except ValueError as exc: raise HTTPException(409,str(exc)) from exc
        return JSONResponse(report,headers={'Cache-Control':'no-store'})
    @app.post('/api/jobs/{key}/cancel')
    def cancel(key:str):
        try: jobs.cancel(key); return {'ok':True}
        except KeyError: raise HTTPException(404,'Trabajo no encontrado')
    @app.post('/api/export')
    def export(body:ExportBody):
        try: content=render([Cue(**c.model_dump()) for c in body.cues])
        except ValueError as exc: raise HTTPException(422,str(exc)) from exc
        return Response(content,media_type='application/x-subrip; charset=utf-8',headers={'Content-Disposition':'attachment; filename="subtitles.srt"'})
    return app
