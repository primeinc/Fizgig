/* Saved Studio and Sequence renders. Read-only history, with explicit reruns through the native scheduler. */
"use strict";
(() => {
  const PER_PAGE=80, state={items:[],total:0,fetching:false,requested:0,openProjects:new Set()};
  const out=path=>"/api/studio/output?path="+encodeURIComponent(path)+"&t="+encodeURIComponent(TOKEN);
  const done=j=>!["assembly","studio_saved"].includes(j.kind)&&["done","failed","removed"].includes(j.status);
  const video=p=>/\.mp4$/i.test(p||"");
  const image=p=>/\.(png|jpe?g|webp|avif)$/i.test(p||"");
  const sound=p=>/\.(wav|mp3|m4a|ogg)$/i.test(p||"");
  const button=(label,action)=>el("button",{class:"btn btn-sm",type:"button",text:label,onclick:action});
  const note=text=>el("span",{class:"field-hint",text:String(text||"")});
  const label=j=>{
    const c=j.context||{},seed=j.seed==null?"":" · seed "+j.seed;
    return (c.strategy||j.model||"Studio")+" · "+(j.kind==="assembly"?(j.label||"Assembled final video"):(c.segment||j.label||j.id))+seed+" · "+j.status;
  };
  function outputViewer(j) {
    const paths=Array.isArray(j.paths)?j.paths:[], clips=paths.filter(video);
    const root=el("div",{class:"studio-run-output"});
    if(!paths.length){root.append(note(j.error||"No saved outputs yet."));return root;}
    const links=el("div",{class:"studio-runs-links"},...paths.map(p=>el("a",{
      href:out(p),target:"_blank",rel:"noopener",text:p.split(/[\\/]/).pop(),title:p
    })));
    root.append(links);
    const pictures=paths.filter(image),songs=paths.filter(sound);
    if(pictures.length){
      const preview=el("img",{src:out(pictures[0]),alt:"Saved Studio image output",loading:"lazy"});
      root.append(preview);
      if(pictures.length>1){
        const select=el("select",{class:"w-combo",onchange:()=>{preview.src=out(select.value);}},
          ...pictures.map(p=>el("option",{value:p,text:p.split(/[\\/]/).pop()})));
        select.value=pictures[0];root.append(select);
      }
    }
    if(songs.length){
      const audio=el("audio",{controls:true,preload:"metadata",src:out(songs[0])});
      root.append(audio);
      if(songs.length>1){
        const select=el("select",{class:"w-combo",onchange:()=>{audio.src=out(select.value);audio.load();}},
          ...songs.map(p=>el("option",{value:p,text:p.split(/[\\/]/).pop()})));
        select.value=songs[0];root.append(select);
      }
    }
    if(clips.length){
      const player=el("video",{controls:true,preload:"metadata",playsinline:true});
      player.src=out(clips[0]);
      const selection=el("select",{class:"w-combo",onchange:()=>{player.src=out(selection.value);player.load();}},
        ...clips.map(p=>el("option",{value:p,text:p.split(/[\\/]/).pop()})));
      selection.value=clips[0];
      root.append(el("label",{class:"seq-field"},note("Output variant (original, tweaked or continued)"),selection),player);
    }
    return root;
  }
  function jobDetails(j){
    const card=el("details",{class:"studio-run-job"},el("summary",{text:label(j)}));
    const body=el("div",{class:"studio-run-job-body"},outputViewer(j));
    if(j.error)body.append(el("p",{class:"bad",text:j.error}));
    if(j.metrics){
      const m=j.metrics, fields=[];
      if(Number.isFinite(m.render_seconds))fields.push("Render "+m.render_seconds.toFixed(2)+" s");
      if(Number.isFinite(m.peak_allocated_gib))fields.push("Peak VRAM "+m.peak_allocated_gib.toFixed(2)+" GiB");
      if(fields.length)body.append(note(fields.join(" · ")));
    }
    const inspect=button("Inspect exact settings",async()=>{
      inspect.disabled=true;
      try{
        const response=await api("/api/studio/runs?id="+encodeURIComponent(j.id));
        if(!response.item)throw Error(response.error||"Saved request no longer available.");
        const text=JSON.stringify({load:response.item.load,render:response.item.render,
          context:response.item.context,paths:response.item.paths,metrics:response.item.metrics},null,2);
        body.append(el("details",{open:true},el("summary",{text:"Exact native render request and provenance"}),
          el("pre",{class:"studio-runs-diagnostics",text})));
        inspect.remove();
      }catch(e){body.append(el("p",{class:"bad",text:e.message}));inspect.disabled=false;}
    });
    if(j.kind==="studio_saved")body.append(note("Saved media file; native queue settings were not recorded for this output."));
    else body.append(inspect);
    if(done(j))body.append(button(j.status==="failed"?"Retry as new attempt":j.status==="removed"?"Requeue this request":"Rerun as new attempt",()=>rerun(j.id)));
    if(j.status==="waiting")body.append(note("Waiting in the existing Studio queue; manage it in Studio."));
    card.append(body);return card;
  }
  async function rerun(id){
    const status=$("studioRunsStatus");
    status.textContent="Submitting a new attempt to the Studio queue…";
    try{
      const r=await api("/api/studio/queue/rerun",{id});
      if(!r.id)throw Error(r.error||"Studio did not accept the rerun.");
      status.textContent="New Studio queue job "+r.id+". Previous output and request kept unchanged.";
      await refresh(true);
    }catch(e){status.textContent="Retry failed: "+e.message;}
  }
  function runAgainChooser(project,jobs){
    const eligible=jobs.filter(done);
    if(!eligible.length)return note("No completed or failed render to rerun yet.");
    const host=el("div",{class:"studio-run-rerun"});
    const start=button("Retry / rerun a saved version…",()=>{
      if(eligible.length===1){rerun(eligible[0].id);return;}
      const select=el("select",{class:"w-combo",title:"Choose the exact historical job and its native settings"},
        ...eligible.map(j=>el("option",{value:j.id,text:label(j)+" · "+j.id})));
      host.replaceChildren(note("Choose the saved request to retry. A new run is created; this version stays."),
        select,button("Queue selected version",()=>rerun(select.value)),button("Cancel",()=>host.replaceChildren(start)));
    });
    host.append(start);return host;
  }
  function assemblyChooser(jobs){
    const all=jobs.filter(j=>j.kind!=="assembly");
    const numbered=all.length>=2&&all.every(j=>j.context?.segment_index!=null&&j.context?.segment_count!=null);
    let groups;
    if(numbered){
      const totals=new Set(all.map(j=>Number(j.context.segment_count)));
      if(totals.size!==1)return null;
      const count=[...totals][0];
      if(!Number.isSafeInteger(count)||count<2||count>50)return null;
      groups=Array.from({length:count},(_,index)=>all.filter(j=>j.status==="done"&&
        (j.context||{}).strategy==="pairwise"&&Number(j.context.segment_index)===index)
        .sort((a,b)=>(b.queued_ts||0)-(a.queued_ts||0)));
      if(groups.some(g=>!g.length))return null;
    }else{
      if(all.length<2||all.length>50||all.some(j=>j.status!=="done"||(j.context||{}).strategy!=="pairwise"))return null;
      groups=all.slice().sort((a,b)=>(a.queued_ts||0)-(b.queued_ts||0)).map(j=>[j]);
    }
    const sources=groups.map(g=>g[0]);
    const parent=el("div",{class:"studio-run-assembly"}),btn=button("Assemble final pairwise video…",()=>{
      const variant=el("select",{class:"w-combo"},
        el("option",{value:"tweaked",text:"Tweaked clips (native Sequence default)"}),
        el("option",{value:"original",text:"Original clips (only if saved)"}));
      variant.value="tweaked";
      const audio=el("select",{class:"w-combo",title:"Keep all audio or deliberately make a silent output"},
        el("option",{value:"",text:"Select audio handling…",disabled:true}),
        el("option",{value:"keep",text:"Keep audio from every clip (requires audio on all)"}),
        el("option",{value:"silent",text:"Create silent final video (drops audio in assembled copy)"}));
      audio.value="";
      const info=el("p",{class:"seq-note",text:"All source clips are always retained. "+
        "Assembly reencodes the final video, never rewrites the original clips. "+
        "Incompatible dimensions or missing audio in Keep audio mode are reported, not silently changed."});
      const versions=new Map();
      const picker=el("div",{class:"studio-runs-versions"});
      groups.forEach((options,index)=>{
        if(options.length<2)return;
        const select=el("select",{class:"w-combo"},
          ...options.map(j=>el("option",{value:j.id,text:label(j)+" · "+j.id})));
        select.value=options[0].id;versions.set(index,select);
        picker.append(note("Transition "+(index+1)+": choose the version to assemble"),select);
      });
      const feedback=el("div",{class:"field-hint",role:"status"}),progress=el("progress",{max:1});
      progress.removeAttribute("value");progress.hidden=true;
      const start=button("Assemble",async()=>{
        if(!audio.value){feedback.textContent="Select how sound should be handled.";return;}
        start.disabled=true;
        try{
          const chosen=groups.map((options,index)=>options.find(j=>j.id===(versions.get(index)?.value||options[0].id)));
          const result=await api("/api/studio/assemble",{
            ids:chosen.map(j=>j.id),variant:variant.value,audio:audio.value});
          if(!result.task?.id)throw Error(result.error||"Assembly not accepted.");
          progress.hidden=false;feedback.textContent="Assembly started. Reading actual FFmpeg progress…";
          const id=result.task.id;
          async function poll(){
            try{
              const r=await api("/api/studio/assemble?id="+encodeURIComponent(id));
              const t=r.task;if(!t)throw Error(r.error||"Assembly state unavailable.");
              const frames=Number.isFinite(t.progress_frames)?t.progress_frames:0,
                    seconds=Number.isFinite(t.progress_seconds)?t.progress_seconds:0;
              feedback.textContent=(t.stage||t.status)+" · "+frames+" encoded frames · "+
                seconds.toFixed(1)+" s output"+(t.speed?" · "+t.speed:"");
              // No verified total-frame count: a determinate percentage would be fabricated.
              progress.removeAttribute("value");
              if(t.status==="done"){
                feedback.textContent="Verified assembled file saved. Source clips retained.";
                progress.hidden=true;await refresh(true);return;
              }
              if(t.status==="failed"){
                progress.hidden=true;feedback.textContent="Assembly failed: "+(t.error||"unknown")+
                  (t.history_error?" · "+t.history_error:"");start.disabled=false;return;
              }
              setTimeout(poll,1200);
            }catch(e){
              feedback.textContent="Assembly status unavailable: "+e.message;
              setTimeout(poll,2500);
            }
          }
          poll();
        }catch(e){feedback.textContent="Cannot assemble: "+e.message;start.disabled=false;}
      });
      parent.replaceChildren(el("div",{class:"studio-runs-assemble-form"},
        note("Output variant"),variant,note("Sound"),audio,info,picker,progress,feedback,
        start,button("Cancel setup",()=>parent.replaceChildren(btn))));
    });
    parent.append(btn);return parent;
  }
  function compare(jobs){
    const variants=jobs.flatMap(j=>(j.paths||[]).filter(video).map(path=>({path,j})));
    if(variants.length<2)return null;
    const pane=el("details",{class:"studio-run-compare"},el("summary",{text:"Compare saved versions side by side"}));
    const selects=[],players=[];
    for(let side=0;side<2;side++){
      const player=el("video",{controls:true,preload:"metadata",playsinline:true});
      const sel=el("select",{class:"w-combo",onchange:()=>{player.src=out(variants[Number(sel.value)].path);player.load();}},
        ...variants.map((v,i)=>el("option",{value:i,text:label(v.j)+" · "+v.path.split(/[\\/]/).pop()})));
      sel.value=String(side);player.src=out(variants[side].path);
      selects.push(sel);players.push(player);
    }
    // Source selection stays independent. Playback can be synchronized if desired.
    const sync=el("input",{type:"checkbox"});sync.checked=false;
    let reflecting=false;
    for(const [i,p] of players.entries()){
      const other=players[1-i];
      p.addEventListener("play",()=>{if(sync.checked&&!reflecting){reflecting=true;other.play().catch(()=>{});reflecting=false;}});
      p.addEventListener("pause",()=>{if(sync.checked&&!reflecting){reflecting=true;other.pause();reflecting=false;}});
      p.addEventListener("seeked",()=>{if(sync.checked&&!reflecting&&Number.isFinite(p.currentTime)&&Math.abs(other.currentTime-p.currentTime)>.08){reflecting=true;other.currentTime=p.currentTime;reflecting=false;}});
    }
    const grid=el("div",{class:"studio-runs-compare-grid"},
      ...players.map((player,i)=>el("div",{},selects[i],player)));
    pane.append(el("label",{class:"checkbox-label"},sync," Synchronize playback and seeking"),grid);
    return pane;
  }
  async function restoreSequence(jobs){
    const status=$("studioRunsStatus");
    const first=jobs.find(j=>String(j.context?.segment_index)==="0")||jobs[0];
    if(!first)return;
    status.textContent="Retrieving saved Sequence project snapshot…";
    try{
      const r=await api("/api/studio/runs?id="+encodeURIComponent(first.id));
      if(!r.item?.snapshot)throw Error("No editor snapshot was saved with this older attempt. Current local project and exported JSON remain available.");
      if(!window.FizgigSequenceStudio?.restore)throw Error("Sequence Studio editor is unavailable.");
      const restored=await window.FizgigSequenceStudio.restore(r.item.snapshot);
      if(restored)showTab("sequence");
      else status.textContent="Restore cancelled; current editor project unchanged.";
    }catch(e){status.textContent="Cannot restore selected Sequence attempt: "+e.message;}
  }
  function draw(){
    const host=$("studioRunsList");if(!host)return;
    const projects=new Map();
    for(const j of state.items){
      const c=j.context||{},key=c.project_id||"native";
      if(!projects.has(key))projects.set(key,{title:c.project_name||"Native Studio renders",runs:new Map(),jobs:[]});
      const p=projects.get(key),run=c.run_id||j.id;
      if(!p.runs.has(run))p.runs.set(run,[]);
      p.runs.get(run).push(j);p.jobs.push(j);
    }
    const cards=[];
    for(const [key,p] of projects){
      const row=el("details",{class:"studio-run-project"},el("summary",{
        text:p.title+" · "+p.runs.size+" attempt"+(p.runs.size===1?"":"s")+" · "+p.jobs.length+" jobs"}));
      row.open=state.openProjects.has(key)||cards.length===0;
      row.addEventListener("toggle",()=>row.open?state.openProjects.add(key):state.openProjects.delete(key));
      const inner=el("div",{class:"studio-runs-project-body"},runAgainChooser(p,p.jobs));
      const cmp=compare(p.jobs);if(cmp)inner.append(cmp);
      for(const [runId,jobs] of p.runs){
        const first=jobs[0],c=first.context||{};
        const group=el("details",{class:"studio-run-attempt"},el("summary",{
          text:"Attempt "+runId.slice(0,12)+" · "+(c.strategy||first.model||"Studio")+" · "+
            jobs.length+" job"+(jobs.length===1?"":"s")+" · "+jobs.filter(x=>x.status==="done").length+" saved"}));
        group.open=p.runs.size===1;
        group.append(...jobs.map(jobDetails));
        if(key!=="native"){
          if(jobs.some(j=>j.has_snapshot))
            group.append(button("Continue editing this saved sequence…",()=>restoreSequence(jobs)));
          else group.append(note("Legacy attempt: no editor snapshot was archived. Inspect saved native settings or open your existing project JSON."));
        }
        const assembly=assemblyChooser(jobs);if(assembly)group.append(assembly);inner.append(group);
      }
      if(key!=="native")inner.append(note("Choose Continue editing on a specific attempt to restore its saved project snapshot. Original outputs and settings remain in this history."));
      row.append(inner);cards.push(row);
    }
    host.replaceChildren(...cards);
    if(!cards.length)host.append(note("No Studio or Sequence render jobs recorded yet."));
    $("studioRunsMore").hidden=state.items.length>=state.total;
  }
  async function refresh(reset=true){
    if(state.fetching)return;state.fetching=true;
    const status=$("studioRunsStatus");if(!status)return;
    try{
      const offset=reset?0:state.items.length;
      const r=await api("/api/studio/runs?limit="+PER_PAGE+"&offset="+offset);
      if(!Array.isArray(r.items))throw Error("Invalid render history response.");
      state.items=reset?r.items:state.items.concat(r.items.filter(j=>!state.items.some(x=>x.id===j.id)));
      state.total=r.total||0;
      status.textContent=(r.error?"Archive warning: "+r.error+". Showing surviving queue items. ":"")+state.total+" saved or queued Studio render job(s); history is separate from the training queue.";
      draw();
    }catch(e){status.textContent="Cannot load Studio render history: "+e.message;}
    finally{state.fetching=false;}
  }
  function open(){
    const reload=$("studioRunsReload"),more=$("studioRunsMore"),discover=$("studioRunsDiscover");
    if(!reload.dataset.wired){
      reload.dataset.wired="1";reload.addEventListener("click",()=>refresh(true));
      more.addEventListener("click",()=>refresh(false));
      discover.addEventListener("click",async()=>{
        discover.disabled=true;
        const status=$("studioRunsStatus");
        status.textContent="Finding existing Studio outputs without changing the files…";
        try{
          const r=await api("/api/studio/queue/discover",{});
          status.textContent=r.imported+" older files added to history."+
            (r.truncated?" Scan limited to 5000 files; some remain unindexed.":"");
          await refresh(true);
        }catch(e){status.textContent="Could not import older Studio files: "+e.message;}
        finally{discover.disabled=false;}
      });
    }
    refresh(true);
  }
  // Sidebar is a read model of the two native schedulers, not a third scheduler.
  let activityPending=false,activityAt=0;
  async function activity(train){
    const view=$("sideActivity");if(!view)return;
    if(!$("sideActivityOpen").dataset.wired){
      $("sideActivityOpen").dataset.wired="1";
      $("sideActivityOpen").addEventListener("click",()=>showTab("outputs"));
    }
    if(activityPending||Date.now()-activityAt<2500)return;
    activityAt=Date.now();activityPending=true;
    try{
      const [q,st,caption,assembly]=await Promise.all([api("/api/studio/queue"),api("/api/studio/status"),api("/api/captions/status"),api("/api/studio/assemble?active=1")]);
      const active=q.items.find(j=>j.id===q.job),lines=[];
      if(train&&(train.running||["starting","running","pausing"].includes(train.state)))
        lines.push("Training: "+(train.lora||"active")+" · "+(train.stage||train.state));
      if(q.job||st.rendering||st.state==="loading")
        lines.push("Studio: "+(active?.label||st.status||"worker active"));
      const captionActive=["loading","running","translating"].includes(caption.state);
      if(captionActive)lines.push("Captioning: "+(caption.model||"model active")+
        (caption.total>0?" · "+caption.done+"/"+caption.total+" completed":" · "+caption.state));
      const assembling=!!assembly.task;
      if(assembling)lines.push("Assembling final video: "+(assembly.task.progress_frames||0)+
        " encoded frames · "+Number(assembly.task.progress_seconds||0).toFixed(1)+" s output");
      if(q.left)lines.push("Next Studio: "+(q.items.find(j=>j.status==="waiting")?.label||q.left+" waiting"));
      if(q.paused&&q.left)lines.push("Studio queue paused: "+(q.reason||"use Resume in Studio"));
      if(q.waiting)lines.push(q.waiting);
      if(q.persistence_error)lines.push("Studio queue persistence error: "+q.persistence_error);
      if(q.history_error)lines.push("Studio history error: "+q.history_error);
      const bar=$("sideActivityProgress"),step=Array.isArray(st.progress)?st.progress:[];
      const studioActive=!!(q.job||st.rendering||st.state==="loading");
      const measured=st.rendering===true&&step.length>=2&&Number.isFinite(step[0])&&Number.isFinite(step[1])&&step[1]>0;
      const captionMeasured=caption.state==="running"&&Number.isFinite(caption.done)&&Number.isFinite(caption.total)&&caption.total>0;
      bar.hidden=!(studioActive||captionActive||assembling);
      if(!bar.hidden){
        if(studioActive&&measured){bar.max=step[1];bar.value=Math.max(0,Math.min(step[1],step[0]));}
        else if(!studioActive&&captionMeasured){bar.max=caption.total;bar.value=Math.max(0,Math.min(caption.total,caption.done));}
        else bar.removeAttribute("value");
        bar.setAttribute("aria-label",studioActive?"Studio worker step progress":
          captionActive?"Captioning completed images":"FFmpeg output progress (unknown total)");
      }
      const list=(lines.length?lines:["No active training or Studio render."])
        .map(t=>el("div",{class:"side-queue-row",text:t}));
      const next=q.items.find(j=>j.status==="waiting");
      if(next?.preview?.length)list.push(el("div",{class:"side-next-preview"},
        el("span",{class:"seq-note",text:"Next Studio source images (not generated output)"}),
        ...next.preview.map((p,i)=>el("img",{
          src:"/api/thumb?path="+encodeURIComponent(p.path)+"&t="+encodeURIComponent(TOKEN),
          alt:"Source image "+(i+1)+" for next queued Studio job",loading:"lazy"}))));
      $("sideActivityList").replaceChildren(...list);
      $("sideActivityBadge").textContent=st.state==="loading"?"Loading":studioActive?"Rendering":captionActive?"Captioning":assembling?"Assembling":train?.running?"Training":q.left?"Queued":lines.length?"Active":"Idle";
    }catch(e){$("sideActivityList").textContent="Activity unavailable: "+e.message;}
    finally{activityPending=false;}
  }
  window.FizgigStudioRuns=Object.freeze({open,refresh,activity});
})();
