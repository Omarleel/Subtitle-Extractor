import React,{useCallback,useEffect,useMemo,useRef,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {
  autocorrectCues,
  deleteVideo,
  download,
  listLanguages,
  listVideos,
  loadProject,
  post,
  request,
  sampleVideoColor,
  saveProject,
  upload,
  type AutocorrectChange,
  type AutocorrectStats,
  type ColorCandidate,
  type Cue,
  type Job,
  type LanguageOption,
  type ProjectOptions,
  type Region,
  type Video,
  type VideoSummary,
} from './api';
import './style.css';

const LAST_VIDEO_KEY='subextract:lastVideoId';
const defaultRegion:Region={x:.08,y:.68,w:.84,h:.28};
const defaultLanguages:LanguageOption[]=[
  {code:'auto',label:'Sin filtro (todos los idiomas)'},
  {code:'en',label:'Inglés'},
  {code:'es',label:'Español'},
  {code:'ja',label:'Japonés'},
  {code:'zh',label:'Chino'},
  {code:'ko',label:'Coreano'},
  {code:'fr',label:'Francés'},
  {code:'de',label:'Alemán'},
  {code:'pt',label:'Portugués'},
  {code:'it',label:'Italiano'},
];
const defaultOptions:ProjectOptions={
  interval_ms:100,
  confirmations:2,
  min_confidence:.5,
  similarity:.96,
  model:'small',
  device:'cpu',
  offset_ms:0,
  target_language:'auto',
  autocorrect:false,
  color_mode:'off',
  color_hex:'',
  color_tolerance:36,
};

const fmt=(ms:number)=>{
  const n=Math.max(0,Math.round(ms));
  return `${String(Math.floor(n/3600000)).padStart(2,'0')}:${String(Math.floor(n/60000)%60).padStart(2,'0')}:${String(Math.floor(n/1000)%60).padStart(2,'0')}.${String(n%1000).padStart(3,'0')}`;
};
const parse=(s:string)=>{
  const m=s.match(/^(\d+):([0-5]\d):([0-5]\d)[.,](\d{3})$/);
  return m?Number(m[1])*3600000+Number(m[2])*60000+Number(m[3])*1000+Number(m[4]):NaN;
};
const visibleMs=(c:Cue)=>c.end_ms>c.start_ms?c.start_ms+Math.min(250,Math.floor((c.end_ms-c.start_ms)/2)):c.start_ms;

function locateCueAtMs(list:Cue[],ms:number):{active:number|null;anchor:number}{
  if(!list.length)return{active:null,anchor:-1};
  let lo=0,hi=list.length-1,candidate=list.length-1;
  while(lo<=hi){
    const mid=(lo+hi)>>1;
    const c=list[mid];
    if(ms>=c.start_ms&&ms<c.end_ms)return{active:mid,anchor:mid};
    if(ms<c.start_ms){
      candidate=mid;
      hi=mid-1;
    }else{
      lo=mid+1;
    }
  }
  if(lo>0&&ms===list[lo-1].end_ms)return{active:lo-1,anchor:lo-1};
  return{active:null,anchor:Math.min(candidate,list.length-1)};
}

function TimeInput({
  ms,
  label,
  onChange,
  onFocusSeek,
}:{
  ms:number;
  label:string;
  onChange:(v:number)=>void;
  onFocusSeek:()=>void;
}){
  const [value,setValue]=useState(fmt(ms));
  useEffect(()=>setValue(fmt(ms)),[ms]);
  return (
    <input
      aria-label={label}
      className="time"
      value={value}
      onFocus={onFocusSeek}
      onClick={onFocusSeek}
      onChange={e=>setValue(e.target.value)}
      onBlur={()=>{
        const t=parse(value);
        if(Number.isFinite(t))onChange(t);
        else setValue(fmt(ms));
      }}
    />
  );
}

function App(){
  const [savedVideos,setSavedVideos]=useState<VideoSummary[]>([]);
  const [video,setVideo]=useState<Video|null>(null);
  const [region,setRegion]=useState<Region>(defaultRegion);
  const [time,setTime]=useState(0);
  const [frame,setFrame]=useState('');
  const [actual,setActual]=useState(0);
  const [job,setJob]=useState<Job|null>(null);
  const [cues,setCues]=useState<Cue[]>([]);
  const [error,setError]=useState('');
  const [notice,setNotice]=useState('');
  const [saveState,setSaveState]=useState<'idle'|'saving'|'saved'>('idle');
  const [uploading,setUploading]=useState(false);
  const [uploadPct,setUploadPct]=useState(0);
  const [starting,setStarting]=useState(false);
  const [interval,setIntervalMs]=useState(defaultOptions.interval_ms);
  const [confirmations,setConfirmations]=useState(defaultOptions.confirmations);
  const [confidence,setConfidence]=useState(defaultOptions.min_confidence);
  const [similarity,setSimilarity]=useState(defaultOptions.similarity);
  const [model,setModel]=useState(defaultOptions.model);
  const [device,setDevice]=useState(defaultOptions.device);
  const [offset,setOffset]=useState(defaultOptions.offset_ms);
  const [targetLanguage,setTargetLanguage]=useState(defaultOptions.target_language);
  const [autocorrectOnFinish,setAutocorrectOnFinish]=useState(defaultOptions.autocorrect);
  const [colorMode,setColorMode]=useState<'off'|'auto'|'manual'>(defaultOptions.color_mode);
  const [colorHex,setColorHex]=useState(defaultOptions.color_hex);
  const [colorTolerance,setColorTolerance]=useState(defaultOptions.color_tolerance);
  const [colorCandidates,setColorCandidates]=useState<ColorCandidate[]>([]);
  const [samplingColor,setSamplingColor]=useState(false);
  const [languages,setLanguages]=useState<LanguageOption[]>(defaultLanguages);
  const [autocorrecting,setAutocorrecting]=useState(false);
  const [reviewInModal,setReviewInModal]=useState(false);
  const [undoCues,setUndoCues]=useState<Cue[]|null>(null);
  const [lastPlan,setLastPlan]=useState<{plan:AutocorrectChange[];stats:AutocorrectStats}|null>(null);
  const [planModal,setPlanModal]=useState<{
    open:boolean;
    mode:'preview'|'inspect';
    snapshot:Cue[];
    plan:AutocorrectChange[];
    stats:AutocorrectStats;
    selected:boolean[];
    scrollTop:number;
    focusPlanIdx:number|null;
  }|null>(null);
  const [planFilter,setPlanFilter]=useState<'changes'|'modified'|'consolidated'|'dropped'|'all'>('changes');
  const [frameTick,setFrameTick]=useState(0);
  const [previewing,setPreviewing]=useState(false);
  const [playing,setPlaying]=useState(false);
  const [localUrl,setLocalUrl]=useState('');
  const [playable,setPlayable]=useState(true);
  const [activeCue,setActiveCue]=useState<number|null>(null);
  const [search,setSearch]=useState('');
  const [showConfig,setShowConfig]=useState(true);

  const drag=useRef<{x:number;y:number}|null>(null);
  const player=useRef<HTMLVideoElement>(null);
  const modalListRef=useRef<HTMLDivElement>(null);
  const cueListRef=useRef<HTMLDivElement>(null);
  const cueCardRefs=useRef<Map<number,HTMLDivElement>>(new Map());
  const cueTextareaRefs=useRef<Map<number,HTMLTextAreaElement>>(new Map());
  const lastScrollAnchorRef=useRef<number>(-1);
  const cuesRef=useRef<Cue[]>(cues);
  cuesRef.current=cues;
  const activeCueRef=useRef<number|null>(activeCue);
  activeCueRef.current=activeCue;
  const hydratedVideoId=useRef<string|null>(null);
  const dirtyRef=useRef(false);
  const latestPayloadRef=useRef<{id:string;region:Region;options:ProjectOptions;cues:Cue[]}|null>(null);

  const busy=starting||autocorrecting||samplingColor||job?.status==='queued'||job?.status==='running';
  const currentOptions:ProjectOptions=useMemo(()=>({
    interval_ms:interval,
    confirmations,
    min_confidence:confidence,
    similarity,
    model,
    device,
    offset_ms:offset,
    target_language:targetLanguage,
    autocorrect:autocorrectOnFinish,
    color_mode:colorMode,
    color_hex:colorHex,
    color_tolerance:colorTolerance,
  }),[interval,confirmations,confidence,similarity,model,device,offset,targetLanguage,autocorrectOnFinish,colorMode,colorHex,colorTolerance]);

  const refreshSaved=useCallback(async()=>{
    try{
      const items=await listVideos();
      setSavedVideos(items);
      return items;
    }catch{
      return [];
    }
  },[]);

  const openSavedVideo=useCallback(async(id:string,overrideUrl?:string)=>{
    if(dirtyRef.current&&latestPayloadRef.current){
      const pending=latestPayloadRef.current;
      dirtyRef.current=false;
      void saveProject(pending.id,{region:pending.region,options:pending.options,cues:pending.cues});
    }
    setError('');
    setPlaying(false);
    const project=await loadProject(id);
    hydratedVideoId.current=null;
    dirtyRef.current=false;
    setVideo(project.video);
    setRegion(project.region);
    setIntervalMs(project.options.interval_ms);
    setConfirmations(project.options.confirmations);
    setConfidence(project.options.min_confidence);
    setSimilarity(project.options.similarity);
    setModel(project.options.model);
    setDevice(project.options.device);
    setOffset(project.options.offset_ms);
    setTargetLanguage(project.options.target_language||'auto');
    setAutocorrectOnFinish(Boolean(project.options.autocorrect));
    setColorMode(project.options.color_mode||'off');
    setColorHex(project.options.color_hex||'');
    setColorTolerance(project.options.color_tolerance||36);
    setColorCandidates([]);
    setCues(project.cues);
    setUndoCues(null);
    setLastPlan(null);
    setPlanModal(null);
    setJob(project.active_job);
    setShowConfig(project.cues.length===0);
    setActiveCue(null);
    lastScrollAnchorRef.current=-1;
    setSearch('');
    setTime(0);
    setActual(0);
    setFrame('');
    setPlayable(true);
    setSaveState('idle');
    setLocalUrl(overrideUrl||`/api/videos/${id}/media`);
    localStorage.setItem(LAST_VIDEO_KEY,id);
    window.setTimeout(()=>{hydratedVideoId.current=id;},0);
  },[]);

  useEffect(()=>{
    let cancelled=false;
    void listLanguages().then(items=>{if(!cancelled&&items.length)setLanguages(items);}).catch(()=>{});
    (async()=>{
      const items=await refreshSaved();
      if(cancelled||!items.length)return;
      const preferred=localStorage.getItem(LAST_VIDEO_KEY);
      const target=items.find(v=>v.id===preferred)?.id||items[0].id;
      try{
        await openSavedVideo(target);
      }catch(e){
        if(!cancelled)setError(String(e));
      }
    })();
    return()=>{cancelled=true;};
  },[openSavedVideo,refreshSaved]);

  useEffect(()=>{
    if(!video)return;
    const abort=new AbortController();
    let url='';
    const timer=window.setTimeout(async()=>{
      setPreviewing(true);
      try{
        const r=await fetch(`/api/videos/${video.id}/frame?t=${time}`,{signal:abort.signal});
        if(!r.ok)throw Error('Vista previa no disponible');
        const blob=await r.blob();
        if(abort.signal.aborted)return;
        url=URL.createObjectURL(blob);
        setFrame(url);
        setActual(Number(r.headers.get('X-Frame-Time')||time));
      }catch(e){
        if(!abort.signal.aborted)setError(String(e));
      }finally{
        if(!abort.signal.aborted)setPreviewing(false);
      }
    },35);
    return()=>{clearTimeout(timer);abort.abort();if(url)URL.revokeObjectURL(url);};
  },[video,time,frameTick]);

  useEffect(()=>()=>{
    if(localUrl&&localUrl.startsWith('blob:'))URL.revokeObjectURL(localUrl);
  },[localUrl]);

  useEffect(()=>{
    if(!job||!['queued','running'].includes(job.status))return;
    let active=true;
    let handle:number;
    async function poll(){
      try{
        const next=await request<Job>(`/jobs/${job!.id}`);
        if(!active)return;
        setJob(next);
        if(next.status==='completed'){
          setCues(next.cues);
          setShowConfig(false);
          setSaveState('saved');
          void refreshSaved();
        }
        if(next.status==='failed')setError(next.message);
        if(['queued','running'].includes(next.status))handle=window.setTimeout(poll,850);
      }catch(e){
        if(active){setError(String(e));handle=window.setTimeout(poll,2000);}
      }
    }
    handle=window.setTimeout(poll,600);
    return()=>{active=false;clearTimeout(handle);};
  },[job?.id,job?.status,refreshSaved]);

  useEffect(()=>{
    if(!video||hydratedVideoId.current!==video.id)return;
    latestPayloadRef.current={id:video.id,region,options:currentOptions,cues};
    dirtyRef.current=true;
    setSaveState('saving');
    const timer=window.setTimeout(async()=>{
      try{
        await saveProject(video.id,{region,options:currentOptions,cues});
        dirtyRef.current=false;
        setSaveState('saved');
        setSavedVideos(prev=>prev.map(v=>v.id===video.id?{...v,cues_count:cues.length}:v));
      }catch(e){
        setSaveState('idle');
        setError(String(e));
      }
    },400);
    return()=>clearTimeout(timer);
  },[video,region,currentOptions,cues]);

  useEffect(()=>{
    const flush=()=>{
      if(dirtyRef.current&&latestPayloadRef.current){
        const p=latestPayloadRef.current;
        void saveProject(p.id,{region:p.region,options:p.options,cues:p.cues},true);
        dirtyRef.current=false;
      }
    };
    window.addEventListener('pagehide',flush);
    return()=>window.removeEventListener('pagehide',flush);
  },[]);

  async function choose(file?:File){
    if(!file||busy)return;
    setError('');
    setNotice('');
    setUploading(true);
    setUploadPct(0);
    setPlaying(false);
    const blobUrl=URL.createObjectURL(file);
    try{
      const v=await upload(file,setUploadPct);
      await openSavedVideo(v.id,blobUrl);
      if(v.reused){
        setNotice(`Video ya existente (${v.name}): se reutilizó la copia sin duplicar en disco.`);
      }
      await refreshSaved();
    }catch(e){
      URL.revokeObjectURL(blobUrl);
      setError(String(e));
    }finally{
      setUploading(false);
    }
  }

  async function removeSaved(id:string){
    if(busy)return;
    setError('');
    try{
      await deleteVideo(id);
      const items=await refreshSaved();
      if(video?.id===id){
        hydratedVideoId.current=null;
        dirtyRef.current=false;
        localStorage.removeItem(LAST_VIDEO_KEY);
        if(items.length>0){
          await openSavedVideo(items[0].id);
        }else{
          setVideo(null);
          setCues([]);
          setJob(null);
          setFrame('');
          setLocalUrl('');
        }
      }
    }catch(e){
      setError(String(e));
    }
  }

  function point(e:React.PointerEvent<HTMLDivElement>){
    const r=e.currentTarget.getBoundingClientRect();
    return{
      x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),
      y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height)),
    };
  }
  function move(e:React.PointerEvent<HTMLDivElement>){
    if(!drag.current)return;
    const p=point(e),a=drag.current;
    const w=Math.abs(a.x-p.x),h=Math.abs(a.y-p.y);
    if(w>.003&&h>.003)setRegion({x:Math.min(a.x,p.x),y:Math.min(a.y,p.y),w,h});
  }

  async function start(){
    if(!video||busy)return;
    setStarting(true);
    setError('');
    setNotice('');
    setCues([]);
    setPlaying(false);
    try{
      const {id}=await post<{id:string}>('/jobs',{
        video_id:video.id,
        region,
        ...currentOptions,
      });
      setJob({id,status:'queued',progress:0,message:'En cola',frames:0,cues:[]});
    }catch(e){
      setError(String(e));
    }finally{
      setStarting(false);
    }
  }

  useEffect(()=>{
    if(!planModal?.open)return;
    const savedTop=planModal.scrollTop;
    const id=window.requestAnimationFrame(()=>{
      if(modalListRef.current)modalListRef.current.scrollTop=savedTop;
    });
    return()=>window.cancelAnimationFrame(id);
  },[planModal?.open,planModal?.scrollTop]);

  const scrollCueInPanel=useCallback((idx:number)=>{
    const list=cueListRef.current;
    const card=cueCardRefs.current.get(idx);
    if(!list||!card)return;
    const listRect=list.getBoundingClientRect();
    const cardRect=card.getBoundingClientRect();
    const cardTop=cardRect.top-listRect.top+list.scrollTop;
    const cardBottom=cardTop+cardRect.height;
    const viewTop=list.scrollTop;
    const viewBottom=viewTop+list.clientHeight;
    if(cardTop<viewTop+24||cardBottom>viewBottom-36){
      list.scrollTop=Math.max(0,cardTop-list.clientHeight*0.28);
    }
  },[]);

  const syncActiveCueFromMs=useCallback((ms:number)=>{
    const currentCues=cuesRef.current;
    if(!currentCues.length)return;
    const {active,anchor}=locateCueAtMs(currentCues,ms);
    if(active!==activeCueRef.current){
      activeCueRef.current=active;
      setActiveCue(active);
    }
    const targetScroll=active!==null?active:anchor;
    if(targetScroll>=0&&targetScroll!==lastScrollAnchorRef.current){
      lastScrollAnchorRef.current=targetScroll;
      scrollCueInPanel(targetScroll);
    }
  },[scrollCueInPanel]);

  useEffect(()=>{
    if(!playing||!playable)return;
    let raf=0;
    let lastTimeUi=-1;
    const tick=()=>{
      const el=player.current;
      if(el){
        const t=el.currentTime;
        if(Math.abs(t-lastTimeUi)>=0.04){
          lastTimeUi=t;
          setActual(t);
        }
        syncActiveCueFromMs(Math.round(t*1000));
      }
      raf=window.requestAnimationFrame(tick);
    };
    raf=window.requestAnimationFrame(tick);
    return()=>window.cancelAnimationFrame(raf);
  },[playing,playable,syncActiveCueFromMs]);

  async function detectSubtitleColor(){
    if(!video||busy)return;
    setSamplingColor(true);
    setError('');
    try{
      const res=await sampleVideoColor(video.id,{
        region,
        t:playing?actual:time,
        target_language:targetLanguage,
        model,
        device,
        color_tolerance:colorTolerance,
      });
      setColorHex(res.hex);
      setColorCandidates(res.candidates);
      setNotice(`Color objetivo muestreado: ${res.hex}`);
    }catch(e){
      setError(String(e));
    }finally{
      setSamplingColor(false);
    }
  }

  function jump(ms:number){
    const target=Math.min(Math.max(0,ms/1000),Math.max(0,(video?.duration||0)-.001));
    if(playing){
      setPlaying(false);
      setTime(target);
      setFrameTick(n=>n+1);
      return;
    }
    if(Math.abs(time-target)>.0005){
      setTime(target);
    }else if(!frame||Math.abs(actual-target)>.08){
      setFrameTick(n=>n+1);
    }
  }

  function focusCue(index:number,ms:number){
    setActiveCue(index);
    jump(ms);
  }

  function edit(i:number,patch:Partial<Cue>){
    setCues(old=>old.map((c,j)=>j===i?{...c,...patch}:c));
  }

  function buildCuesFromPlan(snapshot:Cue[],plan:AutocorrectChange[],selected:boolean[]):Cue[]{
    const result:Cue[]=[];
    plan.forEach((item,idx)=>{
      if(selected[idx]){
        if(item.kind!=='dropped'&&item.after_text&&item.end_ms>item.start_ms){
          result.push({
            start_ms:item.start_ms,
            end_ms:item.end_ms,
            text:item.after_text,
            confidence:item.confidence,
          });
        }
      }else{
        for(const srcIdx of item.source_indices){
          const orig=snapshot[srcIdx-1];
          if(orig)result.push(orig);
        }
      }
    });
    return result;
  }

  function commitPlan(snapshot:Cue[],plan:AutocorrectChange[],stats:AutocorrectStats,selected:boolean[]){
    const next=buildCuesFromPlan(snapshot,plan,selected);
    setUndoCues(snapshot);
    setLastPlan({plan,stats});
    setCues(next);
    setActiveCue(null);
    const diff=snapshot.length-next.length;
    const langLabel=languages.find(l=>l.code===targetLanguage)?.label||targetLanguage;
    setNotice(
      diff>0
        ?`Autocorrección (${langLabel}) aplicada: ${snapshot.length} → ${next.length} entradas (${diff} descartadas/consolidadas).`
        :`Autocorrección (${langLabel}) aplicada sobre ${next.length} entradas.`,
    );
  }

  async function runAutocorrect(){
    if(!cues.length||busy)return;
    setAutocorrecting(true);
    setError('');
    setNotice('');
    const snapshot=cues;
    try{
      const {plan,stats}=await autocorrectCues(snapshot,targetLanguage,true);
      const selected=plan.map(()=>true);
      if(reviewInModal){
        setPlanFilter(stats.modified+stats.consolidated+stats.dropped>0?'changes':'all');
        setPlanModal({open:true,mode:'preview',snapshot,plan,stats,selected,scrollTop:0,focusPlanIdx:null});
      }else{
        commitPlan(snapshot,plan,stats,selected);
      }
    }catch(e){
      setError(String(e));
    }finally{
      setAutocorrecting(false);
    }
  }

  function inspectPlanItemFrame(item:AutocorrectChange,planIdx:number){
    const scrollTop=modalListRef.current?.scrollTop??0;
    const mode=planModal?.mode||'inspect';
    setPlanModal(prev=>prev?{...prev,open:false,scrollTop,focusPlanIdx:planIdx}:null);
    setSearch('');
    const targetMs=visibleMs({start_ms:item.start_ms,end_ms:item.end_ms,text:'',confidence:1});
    jump(targetMs);

    let cueIdx:number|null=null;
    if(mode==='preview'){
      const candidate=(item.source_indices[0]??1)-1;
      if(candidate>=0&&candidate<cues.length)cueIdx=candidate;
    }else if(item.kind!=='dropped'){
      const exact=cues.findIndex(c=>c.start_ms===item.start_ms&&c.end_ms===item.end_ms);
      if(exact!==-1){
        cueIdx=exact;
      }else{
        const byMid=cues.findIndex(c=>targetMs>=c.start_ms&&targetMs<=c.end_ms);
        cueIdx=byMid!==-1?byMid:null;
      }
    }else{
      const nearest=cues.findIndex(c=>c.end_ms>=item.start_ms);
      cueIdx=nearest!==-1?nearest:(cues.length?cues.length-1:null);
    }

    setActiveCue(cueIdx);
    if(cueIdx!==null){
      window.setTimeout(()=>{
        const card=cueCardRefs.current.get(cueIdx!);
        card?.scrollIntoView({block:'center',behavior:'smooth'});
        const input=cueTextareaRefs.current.get(cueIdx!);
        input?.focus({preventScroll:true});
      },0);
    }
  }

  const invalid=cues.some((c,i)=>!c.text.trim()||c.end_ms<=c.start_ms||c.start_ms<0||(i>0&&c.start_ms<cues[i-1].end_ms));
  const filteredCues=useMemo(()=>{
    const q=search.trim().toLowerCase();
    return cues.map((cue,index)=>({cue,index})).filter(({cue})=>!q||cue.text.toLowerCase().includes(q));
  },[cues,search]);

  return (
    <main className="mx-auto max-w-[1600px] px-4 py-5 lg:px-7">
      <header className="mb-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="eyebrow">HERRAMIENTA LOCAL / OCR DE VIDEO</div>
          <h1 className="text-2xl lg:text-3xl font-semibold tracking-tight">
            Subtitle Extractor<span className="text-cyan-400">.</span>
          </h1>
          <p className="muted text-xs mt-0.5">
            Subtítulos incrustados → SRT · Revisión sincronizada y guardado automático
            {video&&saveState!=='idle'&&<span className="ml-2 text-cyan-300">· {saveState==='saving'?'Guardando…':'Guardado'}</span>}
          </p>
        </div>
        <label className={`primary cursor-pointer ${busy||uploading?'opacity-50 pointer-events-none':''}`}>
          {uploading?`Importando ${Math.round(uploadPct*100)}%`:'＋ Importar video'}
          <input
            className="sr-only"
            type="file"
            accept="video/*,.mkv,.avi,.mov,.ts,.m4v,.webm,.mp4"
            disabled={!!busy||uploading}
            onChange={e=>{void choose(e.target.files?.[0]);e.target.value='';}}
          />
        </label>
      </header>

      {savedVideos.length>0&&(
        <section className="mb-4 flex flex-wrap items-center gap-2">
          <span className="muted text-xs mr-1">Videos guardados:</span>
          {savedVideos.map(item=>(
            <div key={item.id} className={`video-pill ${video?.id===item.id?'active':''}`}>
              <button
                type="button"
                className="text-left hover:underline disabled:no-underline"
                disabled={!!busy||uploading||video?.id===item.id}
                onClick={()=>void openSavedVideo(item.id).catch(e=>setError(String(e)))}
                title={`${item.name} (${fmt(item.duration*1000)})`}
              >
                <span className="max-w-[220px] truncate inline-block align-bottom">{item.name}</span>
                <span className="muted ml-1.5 text-[11px]">· {item.cues_count} srt</span>
              </button>
              <button
                type="button"
                className="muted hover:text-rose-300 px-1 text-sm leading-none"
                disabled={!!busy||uploading}
                onClick={()=>void removeSaved(item.id)}
                title="Eliminar video guardado"
                aria-label={`Eliminar ${item.name}`}
              >
                ×
              </button>
            </div>
          ))}
        </section>
      )}

      {error&&<div role="alert" className="alert mb-4">{error}<button onClick={()=>setError('')}>Cerrar</button></div>}
      {notice&&<div role="status" className="notice mb-4">{notice}<button onClick={()=>setNotice('')}>Cerrar</button></div>}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.08fr)_minmax(420px,0.92fr)] items-start">
        <div className="space-y-4 lg:sticky lg:top-4">
          <section className="panel p-4">
            <div className="flex items-center justify-between gap-3 mb-3">
              <div className="min-w-0">
                <h2>01 / Área de extracción</h2>
                <p className="muted text-xs truncate">
                  {video?`${video.name} · ${video.width} × ${video.height} · ${video.fps.toFixed(2)} fps`:'Importa un video para comenzar'}
                </p>
              </div>
              {video&&<button className="secondary" disabled={!!busy} onClick={()=>setRegion(defaultRegion)}>Restablecer ROI</button>}
            </div>

            {video?(
              <>
                <div className="relative overflow-hidden rounded-lg bg-black max-h-[52vh] mx-auto" style={{aspectRatio:video.width/video.height}}>
                  {playing&&localUrl&&playable?(
                    <video
                      ref={player}
                      src={localUrl}
                      autoPlay
                      controls
                      className="absolute inset-0 h-full w-full object-contain"
                      onLoadedMetadata={e=>{e.currentTarget.currentTime=time;}}
                      onTimeUpdate={e=>{
                        const t=e.currentTarget.currentTime;
                        setActual(t);
                        syncActiveCueFromMs(Math.round(t*1000));
                      }}
                      onError={()=>{setPlayable(false);setPlaying(false);setError('El navegador no reproduce este formato. Usa la vista por fotogramas.');}}
                    />
                  ):(
                    <div
                      className="absolute inset-0 touch-none select-none"
                      style={{cursor:busy?'default':'crosshair'}}
                      onPointerDown={e=>{if(busy)return;drag.current=point(e);e.currentTarget.setPointerCapture(e.pointerId);}}
                      onPointerMove={move}
                      onPointerUp={e=>{move(e);drag.current=null;}}
                      onPointerCancel={()=>{drag.current=null;}}
                    >
                      {frame&&<img draggable={false} src={frame} className="h-full w-full object-fill" alt="Fotograma para seleccionar región"/>}
                      <div className="roi" style={{left:`${region.x*100}%`,top:`${region.y*100}%`,width:`${region.w*100}%`,height:`${region.h*100}%`}}>
                        <span>OCR ROI</span>
                      </div>
                      {previewing&&<div className="absolute top-3 right-3 text-xs bg-black/80 p-2 rounded">Cargando…</div>}
                    </div>
                  )}
                </div>
                <div className="flex gap-3 items-center mt-3">
                  <button
                    className="secondary"
                    onClick={()=>{
                      if(playing){
                        setTime(player.current?.currentTime||actual);
                        setPlaying(false);
                      }else setPlaying(true);
                    }}
                    disabled={!playable||!!busy}
                  >
                    {playing?'Fijar fotograma':'▶ Reproducir'}
                  </button>
                  <input
                    aria-label="Posición en video"
                    type="range"
                    min={0}
                    max={Math.max(0,video.duration-.001)}
                    step={.04}
                    value={playing?actual:time}
                    onChange={e=>{
                      const t=Number(e.target.value);
                      setPlaying(false);
                      setTime(t);
                      syncActiveCueFromMs(Math.round(t*1000));
                    }}
                    className="flex-1 min-w-0"
                  />
                  <span className="font-mono text-xs whitespace-nowrap">{fmt(actual*1000)} / {fmt(video.duration*1000)}</span>
                </div>
                <p className="muted text-xs mt-2">
                  Arrastra sobre el fotograma para definir el rectángulo. ROI: {Math.round(region.x*100)}%, {Math.round(region.y*100)}% · {Math.round(region.w*100)} × {Math.round(region.h*100)}%.
                </p>
              </>
            ):(
              <div className="aspect-video rounded-lg border border-dashed border-slate-700 grid place-items-center text-slate-400">
                Selecciona un archivo de video
              </div>
            )}
          </section>

          <aside className="panel p-4">
            <div className="flex items-center justify-between gap-3">
              <h2>02 / Configuración</h2>
              <div className="flex items-center gap-2">
                {!showConfig&&<span className="muted text-xs">{model} · {device==='gpu:0'?'GPU':'CPU'} · {interval} ms</span>}
                <button type="button" className="secondary !py-1 !px-2.5 text-xs" onClick={()=>setShowConfig(v=>!v)}>
                  {showConfig?'Ocultar':'Mostrar'}
                </button>
              </div>
            </div>

            {showConfig&&(
              <div className="fields mt-3">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <label>
                    Modelo OCR
                    <select disabled={!!busy} value={model} onChange={e=>setModel(e.target.value)}>
                      <option value="small">PP-OCRv6 Small · equilibrado</option>
                      <option value="medium">PP-OCRv6 Medium · precisión</option>
                      <option value="english">PP-OCRv5 · inglés específico</option>
                    </select>
                  </label>
                  <label>
                    Dispositivo
                    <select disabled={!!busy} value={device} onChange={e=>setDevice(e.target.value)}>
                      <option value="cpu">CPU</option>
                      <option value="gpu:0">GPU NVIDIA (CUDA)</option>
                    </select>
                  </label>
                  <label>
                    Muestreo temporal
                    <select disabled={!!busy} value={interval} onChange={e=>setIntervalMs(Number(e.target.value))}>
                      <option value={0}>Cada fotograma · máxima</option>
                      <option value={50}>50 ms · alta precisión</option>
                      <option value={100}>100 ms · equilibrado</option>
                      <option value={200}>200 ms · rápido</option>
                      <option value={500}>500 ms · borrador</option>
                    </select>
                  </label>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <label>Confirmaciones<input disabled={!!busy} type="number" min={1} max={5} value={confirmations} onChange={e=>setConfirmations(Number(e.target.value))}/></label>
                  <label>Confianza mín.<input disabled={!!busy} type="number" min={0} max={1} step={.05} value={confidence} onChange={e=>setConfidence(Number(e.target.value))}/></label>
                  <label>Similitud<input disabled={!!busy} type="number" min={.8} max={1} step={.01} value={similarity} onChange={e=>setSimilarity(Number(e.target.value))}/></label>
                  <label>Desfase (ms)<input disabled={!!busy} type="number" min={-60000} max={60000} step={10} value={offset} onChange={e=>setOffset(Number(e.target.value))}/></label>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                  <label>
                    Idioma objetivo (filtro opcional)
                    <select disabled={!!busy} value={targetLanguage} onChange={e=>setTargetLanguage(e.target.value)}>
                      {languages.map(lang=>(
                        <option key={lang.code} value={lang.code}>{lang.label}</option>
                      ))}
                    </select>
                  </label>
                  <label className="!flex !flex-row items-center gap-2 py-2 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      className="!w-4 !h-4 accent-cyan-400"
                      disabled={!!busy}
                      checked={autocorrectOnFinish}
                      onChange={e=>setAutocorrectOnFinish(e.target.checked)}
                    />
                    <span>Autocorregir al finalizar (IA liviana)</span>
                  </label>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#0e1117] p-3 space-y-2.5">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                    <label>
                      Filtro de color OCR
                      <select
                        disabled={!!busy}
                        value={colorMode}
                        onChange={e=>{
                          const next=e.target.value as 'off'|'auto'|'manual';
                          setColorMode(next);
                          if(next==='manual'&&!colorHex)setColorHex('#f2ec5b');
                        }}
                      >
                        <option value="off">Desactivado (imagen original)</option>
                        <option value="auto">Automático (muestrear subtítulo)</option>
                        <option value="manual">Color específico</option>
                      </select>
                    </label>
                    {colorMode!=='off'&&(
                      <label>
                        Tolerancia de color ({colorTolerance})
                        <input
                          type="range"
                          min={18}
                          max={65}
                          step={2}
                          disabled={!!busy}
                          value={colorTolerance}
                          onChange={e=>setColorTolerance(Number(e.target.value))}
                        />
                      </label>
                    )}
                  </div>
                  {colorMode!=='off'&&(
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <button
                        type="button"
                        className="secondary !py-1.5 !px-2.5 text-xs"
                        disabled={!video||!!busy}
                        onClick={()=>void detectSubtitleColor()}
                      >
                        {samplingColor?'Muestreando…':'🎯 Muestrear color'}
                      </button>
                      {colorMode==='manual'&&(
                        <label className="!flex !flex-row items-center gap-1.5 cursor-pointer">
                          <input
                            type="color"
                            aria-label="Color objetivo"
                            className="!w-8 !h-7 !p-0.5 cursor-pointer"
                            disabled={!!busy}
                            value={colorHex||'#f2ec5b'}
                            onChange={e=>setColorHex(e.target.value)}
                          />
                          <span className="font-mono text-slate-300">{colorHex||'#f2ec5b'}</span>
                        </label>
                      )}
                      {colorMode==='auto'&&colorHex&&(
                        <span className="inline-flex items-center gap-1.5 text-slate-300">
                          <span className="inline-block w-4 h-4 rounded border border-slate-600" style={{background:colorHex}}/>
                          <span className="font-mono">{colorHex}</span>
                        </span>
                      )}
                      {colorCandidates.length>1&&(
                        <div className="flex items-center gap-1 ml-auto">
                          <span className="muted text-[11px]">Candidatos:</span>
                          {colorCandidates.map(cand=>(
                            <button
                              key={cand.hex}
                              type="button"
                              className="w-5 h-5 rounded border border-slate-600 hover:scale-110 transition-transform"
                              style={{background:cand.hex}}
                              title={`Usar ${cand.hex} (${cand.frames} muestras)`}
                              onClick={()=>{
                                setColorHex(cand.hex);
                                setColorMode('manual');
                              }}
                            />
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
                <div className="flex gap-2">
                  <button className="primary flex-1" disabled={!video||!!busy||uploading} onClick={()=>void start()}>
                    Iniciar extracción
                  </button>
                  {busy&&job&&(
                    <button className="secondary" onClick={()=>void post(`/jobs/${job.id}/cancel`,{}).catch(e=>setError(String(e)))}>
                      Cancelar
                    </button>
                  )}
                </div>
              </div>
            )}

            {job&&(
              <div className="mt-3 border-t border-slate-800 pt-3">
                <div className="flex justify-between text-xs">
                  <span>{job.status}</span>
                  <span>{Math.round(job.progress*100)}%</span>
                </div>
                <div className="progress mt-1.5"><div style={{width:`${job.progress*100}%`}}/></div>
                <p className="muted mt-1.5 text-xs break-words">{job.message} · {job.frames} muestras</p>
              </div>
            )}
          </aside>
        </div>

        <section className="panel p-4 flex flex-col lg:h-[calc(100vh-125px)] lg:min-h-[540px]">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
            <div>
              <h2>03 / Revisión de subtítulos <span className="muted font-normal">· {cues.length}</span></h2>
              <p className="muted text-xs">Haz clic en cualquier campo para ir al instante del video.</p>
            </div>
            <div className="flex gap-2">
              <button
                className="secondary"
                disabled={!video||!!busy}
                onClick={()=>{
                  const s=cues.at(-1)?.end_ms||Math.round(actual*1000);
                  const next=[...cues,{start_ms:s,end_ms:s+1000,text:'',confidence:1}];
                  setCues(next);
                  setActiveCue(next.length-1);
                  jump(s);
                }}
              >
                ＋ Añadir
              </button>
              <button
                className="primary"
                disabled={!cues.length||invalid||!!busy}
                onClick={()=>void download(cues,video?.name||'subtitles').catch(e=>setError(String(e)))}
              >
                ↓ Exportar SRT
              </button>
            </div>
          </div>

          {cues.length>0&&(
            <div className="pt-3 pb-2 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="Idioma objetivo para limpiar y autocorregir"
                  className="flex-1 min-w-[180px]"
                  disabled={!!busy}
                  value={targetLanguage}
                  onChange={e=>setTargetLanguage(e.target.value)}
                >
                  {languages.map(lang=>(
                    <option key={lang.code} value={lang.code}>Idioma: {lang.label}</option>
                  ))}
                </select>
                <button
                  type="button"
                  className="secondary"
                  disabled={!cues.length||!!busy}
                  onClick={()=>void runAutocorrect()}
                  title="Limpia basura OCR, descarta otros idiomas si hay idioma objetivo, corrige errores y consolida duplicados"
                >
                  {autocorrecting?'Corrigiendo…':'✨ Autocorregir'}
                </button>
                <label className="inline-flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer select-none px-1">
                  <input
                    type="checkbox"
                    className="!w-3.5 !h-3.5 accent-cyan-400"
                    disabled={!!busy}
                    checked={reviewInModal}
                    onChange={e=>setReviewInModal(e.target.checked)}
                  />
                  <span>Revisar en modal</span>
                </label>
                {planModal&&!planModal.open&&(
                  <button
                    type="button"
                    className="primary !py-1.5 !px-3 text-xs"
                    disabled={!!busy}
                    onClick={()=>setPlanModal(prev=>prev?{...prev,open:true}:null)}
                  >
                    📋 Volver al plan
                  </button>
                )}
                {lastPlan&&!(planModal&&!planModal.open)&&(
                  <button
                    type="button"
                    className="secondary"
                    disabled={!!busy}
                    onClick={()=>{
                      const {plan,stats}=lastPlan;
                      setPlanFilter(stats.modified+stats.consolidated+stats.dropped>0?'changes':'all');
                      setPlanModal({open:true,mode:'inspect',snapshot:undoCues||cues,plan,stats,selected:plan.map(()=>true),scrollTop:0,focusPlanIdx:null});
                    }}
                  >
                    📋 Ver plan ({lastPlan.stats.modified+lastPlan.stats.consolidated+lastPlan.stats.dropped})
                  </button>
                )}
                {undoCues&&(
                  <button
                    type="button"
                    className="secondary"
                    disabled={!!busy}
                    onClick={()=>{
                      setCues(undoCues);
                      setUndoCues(null);
                      setNotice('Se restauraron los subtítulos previos a la autocorrección.');
                    }}
                  >
                    ↶ Deshacer
                  </button>
                )}
              </div>
              <input
                type="search"
                aria-label="Buscar subtítulos"
                placeholder="Filtrar texto…"
                value={search}
                onChange={e=>setSearch(e.target.value)}
              />
            </div>
          )}

          {invalid&&<p className="text-amber-300 text-xs mb-2">Corrige intervalos superpuestos, tiempos invertidos o textos vacíos antes de exportar.</p>}

          {cues.length?(
            <div ref={cueListRef} className="flex-1 overflow-y-auto pr-1 space-y-2.5 mt-1">
              {filteredCues.map(({cue:c,index:i})=>(
                <div
                  key={i}
                  ref={el=>{
                    if(el)cueCardRefs.current.set(i,el);
                    else cueCardRefs.current.delete(i);
                  }}
                  className={`cue-card ${activeCue===i?'active':''}`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        className="text-cyan-400 font-semibold text-xs px-1.5 py-0.5 rounded bg-cyan-950/50 hover:bg-cyan-900/60"
                        onClick={()=>focusCue(i,visibleMs(c))}
                      >
                        #{i+1}
                      </button>
                      <TimeInput
                        ms={c.start_ms}
                        label={`Inicio #${i+1}`}
                        onFocusSeek={()=>focusCue(i,c.start_ms)}
                        onChange={start_ms=>edit(i,{start_ms})}
                      />
                      <span className="muted text-xs">→</span>
                      <TimeInput
                        ms={c.end_ms}
                        label={`Fin #${i+1}`}
                        onFocusSeek={()=>focusCue(i,c.end_ms)}
                        onChange={end_ms=>edit(i,{end_ms})}
                      />
                    </div>
                    <div className="flex items-center gap-2">
                      <span className={`text-xs ${c.confidence<.8?'text-amber-300':'text-slate-400'}`}>
                        {Math.round(c.confidence*100)}%
                      </span>
                      <button
                        type="button"
                        className="secondary !py-1 !px-2 text-xs"
                        onClick={()=>{
                          setCues(cues.filter((_,j)=>j!==i));
                          if(activeCue===i)setActiveCue(null);
                        }}
                        aria-label={`Eliminar subtítulo ${i+1}`}
                      >
                        ×
                      </button>
                    </div>
                  </div>
                  <textarea
                    ref={el=>{
                      if(el)cueTextareaRefs.current.set(i,el);
                      else cueTextareaRefs.current.delete(i);
                    }}
                    aria-label={`Transcripción #${i+1}`}
                    rows={Math.max(1,c.text.split('\n').length)}
                    value={c.text}
                    onFocus={()=>focusCue(i,visibleMs(c))}
                    onClick={()=>focusCue(i,visibleMs(c))}
                    onChange={e=>edit(i,{text:e.target.value})}
                  />
                </div>
              ))}
              {!filteredCues.length&&<div className="muted text-center py-8 text-sm">Sin coincidencias para «{search}».</div>}
            </div>
          ):(
            <div className="muted text-center py-12 flex-1 grid place-items-center">
              {job?.status==='completed'?'No se detectaron subtítulos. Prueba con otra región o confianza.':'Los subtítulos detectados aparecerán aquí.'}
            </div>
          )}
        </section>
      </div>

      <footer className="muted text-xs mt-4">
        Procesamiento local · Los videos y correcciones se conservan automáticamente en el backend para retomar la edición.
      </footer>

      {planModal&&planModal.open&&(()=>{
        const {mode,snapshot,plan,stats,selected,focusPlanIdx}=planModal;
        const changesCount=stats.modified+stats.consolidated+stats.dropped;
        const visiblePlan=plan
          .map((item,idx)=>({item,idx}))
          .filter(({item})=>{
            if(planFilter==='all')return true;
            if(planFilter==='changes')return item.kind!=='unchanged';
            return item.kind===planFilter;
          });
        const badgeLabel=(kind:AutocorrectChange['kind'])=>
          kind==='modified'?'Corrección':kind==='consolidated'?'Consolidado':kind==='dropped'?'Eliminado':'Sin cambios';
        const formatRange=(indices:number[])=>
          indices.length>1?`#${indices[0]}–#${indices[indices.length-1]}`:`#${indices[0]}`;
        return (
          <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="plan-modal-title">
            <div className="modal-panel">
              <div className="flex flex-wrap items-center justify-between gap-3 p-4 border-b border-slate-800">
                <div>
                  <h2 id="plan-modal-title">
                    {mode==='preview'?'Plan de autocorrección (revisión previa)':'Plan de cambios aplicado'}
                  </h2>
                  <p className="muted text-xs mt-0.5">
                    {stats.before} entradas → {stats.after} · {stats.modified} corregidas · {stats.consolidated} consolidadas · {stats.dropped} eliminadas
                  </p>
                </div>
                <button type="button" className="secondary !py-1 !px-2.5 text-xs" onClick={()=>setPlanModal(null)}>
                  Cerrar
                </button>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-slate-800 bg-[#0e1117]">
                <div className="flex flex-wrap gap-1.5 text-xs">
                  {([
                    ['changes',`Cambios (${changesCount})`],
                    ['modified',`Correcciones (${stats.modified})`],
                    ['consolidated',`Consolidados (${stats.consolidated})`],
                    ['dropped',`Eliminados (${stats.dropped})`],
                    ['all',`Todos (${plan.length})`],
                  ] as const).map(([key,label])=>(
                    <button
                      key={key}
                      type="button"
                      className={`px-2.5 py-1 rounded border text-xs ${planFilter===key?'border-cyan-400 bg-cyan-950/60 text-cyan-200':'border-slate-700 bg-slate-900 text-slate-300'}`}
                      onClick={()=>setPlanFilter(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                {mode==='preview'&&(
                  <div className="flex gap-2 text-xs">
                    <button
                      type="button"
                      className="secondary !py-1 !px-2 text-xs"
                      onClick={()=>setPlanModal({...planModal,selected:plan.map(()=>true)})}
                    >
                      Seleccionar todos
                    </button>
                    <button
                      type="button"
                      className="secondary !py-1 !px-2 text-xs"
                      onClick={()=>setPlanModal({...planModal,selected:plan.map(()=>false)})}
                    >
                      Deseleccionar todos
                    </button>
                  </div>
                )}
              </div>

              <div ref={modalListRef} className="flex-1 overflow-y-auto p-4 space-y-2.5">
                {visiblePlan.length?visiblePlan.map(({item,idx})=>(
                  <div key={idx} className={`cue-card ${focusPlanIdx===idx?'active':''}`}>
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <div className="flex flex-wrap items-center gap-2">
                        {mode==='preview'&&item.kind!=='unchanged'&&(
                          <input
                            type="checkbox"
                            className="!w-4 !h-4 accent-cyan-400 cursor-pointer"
                            aria-label={`Aplicar cambio ${formatRange(item.source_indices)}`}
                            checked={selected[idx]}
                            onChange={e=>{
                              const next=[...selected];
                              next[idx]=e.target.checked;
                              setPlanModal({...planModal,selected:next});
                            }}
                          />
                        )}
                        <span className={`badge badge-${item.kind}`}>{badgeLabel(item.kind)}</span>
                        <span className="text-cyan-300 font-semibold text-xs">{formatRange(item.source_indices)}</span>
                        <span className="font-mono text-xs muted">{fmt(item.start_ms)} → {fmt(item.end_ms)}</span>
                      </div>
                      <button
                        type="button"
                        className="secondary !py-1 !px-2 text-xs"
                        onClick={()=>inspectPlanItemFrame(item,idx)}
                      >
                        Ver frame
                      </button>
                    </div>
                    <p className="text-xs text-cyan-200/90 mb-2">
                      <strong>Plan:</strong> {item.reason}
                    </p>
                    <div className="grid gap-2 sm:grid-cols-2 text-xs">
                      <div className="rounded bg-[#0b0e14] border border-slate-800 p-2">
                        <div className="muted text-[11px] mb-1">
                          Antes {item.before_texts.length>1?`(${item.before_texts.length} bloques)`:''}
                        </div>
                        <pre className="whitespace-pre-wrap font-sans text-slate-300">{item.before_texts[0]}</pre>
                        {item.before_texts.length>1&&(
                          <div className="muted text-[11px] mt-1">+{item.before_texts.length-1} variantes consecutivas</div>
                        )}
                      </div>
                      <div className="rounded bg-[#0b0e14] border border-slate-800 p-2">
                        <div className="muted text-[11px] mb-1">Después</div>
                        {item.after_text?(
                          <pre className="whitespace-pre-wrap font-sans text-emerald-200">{item.after_text}</pre>
                        ):(
                          <span className="text-rose-300 italic">Entrada descartada</span>
                        )}
                      </div>
                    </div>
                  </div>
                )):(
                  <div className="muted text-center py-8 text-sm">No hay elementos en esta categoría.</div>
                )}
              </div>

              <div className="flex justify-end gap-2 p-4 border-t border-slate-800">
                {mode==='preview'?(
                  <>
                    <button type="button" className="secondary" onClick={()=>setPlanModal(null)}>Cancelar</button>
                    <button
                      type="button"
                      className="primary"
                      onClick={()=>{
                        commitPlan(snapshot,plan,stats,selected);
                        setPlanModal(null);
                      }}
                    >
                      Aplicar cambios seleccionados
                    </button>
                  </>
                ):(
                  <button type="button" className="primary" onClick={()=>setPlanModal(null)}>Cerrar</button>
                )}
              </div>
            </div>
          </div>
        );
      })()}
    </main>
  );
}

createRoot(document.getElementById('root')!).render(<App/>);
