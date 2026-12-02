export type Region={x:number;y:number;w:number;h:number};
export type Video={id:string;name:string;width:number;height:number;duration:number;fps:number;reused?:boolean};
export type VideoSummary=Video&{cues_count:number;updated_at:string;active_job_id:string|null};
export type Cue={start_ms:number;end_ms:number;text:string;confidence:number};
export type Job={id:string;status:'queued'|'running'|'completed'|'failed'|'cancelled';progress:number;message:string;frames:number;cues:Cue[]};
export type ProjectOptions={
  interval_ms:number;
  confirmations:number;
  min_confidence:number;
  similarity:number;
  model:string;
  device:string;
  offset_ms:number;
  target_language:string;
  autocorrect:boolean;
  color_mode:'off'|'auto'|'manual';
  color_hex:string;
  color_tolerance:number;
};
export type ColorCandidate={hex:string;chroma:number;frames:number};
export type SampleColorResponse={hex:string;candidates:ColorCandidate[]};
export type LanguageOption={code:string;label:string};
export type AutocorrectChange={
  kind:'dropped'|'modified'|'consolidated'|'unchanged';
  reason:string;
  source_indices:number[];
  start_ms:number;
  end_ms:number;
  before_texts:string[];
  after_text:string|null;
  confidence:number;
};
export type AutocorrectStats={before:number;after:number;modified:number;consolidated:number;dropped:number;unchanged:number};
export type AutocorrectResponse={cues:Cue[];plan:AutocorrectChange[];stats:AutocorrectStats};
export type Project={video:Video;region:Region;options:ProjectOptions;cues:Cue[];updated_at:string;active_job:Job|null};

export async function request<T>(path:string,init?:RequestInit):Promise<T>{
  const r=await fetch('/api'+path,init);
  if(!r.ok){
    const data=await r.json().catch(()=>({detail:r.statusText}));
    throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail));
  }
  return r.json();
}
export function post<T>(path:string,data:unknown){
  return request<T>(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
}
export function listLanguages(){
  return request<LanguageOption[]>('/languages');
}
export function autocorrectCues(cues:Cue[],target_language:string,use_model=true){
  return post<AutocorrectResponse>('/autocorrect',{cues,target_language,use_model});
}
export function sampleVideoColor(
  id:string,
  data:{region:Region;t?:number;target_language:string;model:string;device:string;color_tolerance:number},
){
  return post<SampleColorResponse>(`/videos/${id}/sample-color`,data);
}
export function listVideos(){
  return request<VideoSummary[]>('/videos');
}
export function loadProject(id:string){
  return request<Project>(`/videos/${id}/project`);
}
export function saveProject(id:string,data:Partial<{region:Region;options:ProjectOptions;cues:Cue[]}>,keepalive=false){
  if(keepalive){
    return fetch(`/api/videos/${id}/project`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),keepalive:true});
  }
  return request<{ok:boolean}>(`/videos/${id}/project`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
}
export function deleteVideo(id:string){
  return request<{ok:boolean}>(`/videos/${id}`,{method:'DELETE'});
}
export function upload(file:File,onProgress:(n:number)=>void):Promise<Video>{
  return new Promise((resolve,reject)=>{
    const x=new XMLHttpRequest();
    x.open('POST','/api/videos');
    x.upload.onprogress=e=>{if(e.lengthComputable)onProgress(e.loaded/e.total);};
    x.onerror=()=>reject(Error('No se pudo conectar al backend'));
    x.onload=()=>{
      try{
        const j=JSON.parse(x.responseText);
        if(x.status>=200&&x.status<300)resolve(j);
        else reject(Error(j.detail||'Error al importar'));
      }catch{reject(Error('Respuesta inválida'));}
    };
    const form=new FormData();
    form.append('file',file);
    x.send(form);
  });
}
export async function download(cues:Cue[],name:string){
  const r=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cues})});
  if(!r.ok){
    const j=await r.json();
    throw Error(typeof j.detail==='string'?j.detail:JSON.stringify(j.detail));
  }
  const u=URL.createObjectURL(await r.blob());
  const a=document.createElement('a');
  a.href=u;
  a.download=name.replace(/\.[^.]+$/,'')+'.srt';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(u),1000);
}
