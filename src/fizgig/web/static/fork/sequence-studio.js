/* Sequence Studio. Native Fizgig upload, Qwen3-VL worker and Studio queue. */
"use strict";
(() => {
  const KEY="fizgig_sequence_v1", EXT=/\.(png|jpe?g|webp|bmp|avif)$/i;
  const ANCHOR='Describe visible content, subject, camera and lighting. Return JSON with "caption", "capture_time" (ISO 8601 date AND time only if explicitly readable in the image, otherwise null), and "timestamp_evidence" (exact visible text or null). Never guess time or events.';
  const MOTION="First two images are chronological start/end keystones. Any subsequent images are appearance references, not temporal anchors. Infer plausible motion connecting the first two within the stated interval; do not invent camera motion without visual evidence. Return an actionable video prompt.";
  const GLOBAL="Describe consistent subject, setting, appearance and camera across these ordered images. Distinguish uncertainty; return a continuity prompt.";
  const fresh=()=>({version:1,name:"Untitled sequence",anchors:[],refs:[],prompts:{},global:"",override:"",overrideAuto:false,
    anchorInstruction:ANCHOR,motionInstruction:MOTION,globalInstruction:GLOBAL,
    frames:124,width:640,height:768,steps:6,turbo:.75,seed:42,mode:"pairwise",piece:73,base:"",checkpoint:"",lora:"",scale:1,sound:false,jobs:[]});
  const uid=()=>Date.now().toString(36)+Math.random().toString(36).slice(2);
  const join=(...x)=>x.map(v=>String(v||"").trim()).filter(Boolean).join("\n\n");
  const pairs=p=>p.anchors.slice(0,-1).map((a,i)=>{const b=p.anchors[i+1],id=a.id+":"+b.id;return {a,b,id,prompt:p.prompts[id]||""};});
  const ceil=(n,g)=>g.offset+Math.max(0,Math.ceil((n-g.offset)/g.step))*g.step;
  const nearest=(n,g)=>g.offset+Math.max(0,Math.round((n-g.offset)/g.step))*g.step;
  function num(n,min,max,k){if(!Number.isSafeInteger(n)||n<min||n>max)throw Error(k+" must be an integer from "+min+" to "+max+".");}
  function move(p,id,n){
    const i=p.anchors.findIndex(a=>a.id===id);if(i<0||!Number.isFinite(n))throw Error("Invalid anchor position.");
    return p.anchors[i].frame=Math.max(i?p.anchors[i-1].frame+1:0,Math.min(i+1<p.anchors.length?p.anchors[i+1].frame-1:p.frames-1,Math.round(n)));
  }
  function reorder(p,a,b){num(a,0,p.anchors.length-1,"Source");num(b,0,p.anchors.length-1,"Destination");
    const slots=p.anchors.map(x=>x.frame);p.anchors.splice(b,0,p.anchors.splice(a,1)[0]);p.anchors.forEach((x,i)=>x.frame=slots[i]);}
  function validate(p){
    if(!p||p.version!==1||!Array.isArray(p.anchors)||!Array.isArray(p.refs)||!p.prompts||typeof p.prompts!=="object"||
      Array.isArray(p.prompts)||!Array.isArray(p.jobs))throw Error("Invalid sequence project.");
    num(p.frames,5,100000,"Frames");const ids=new Set();
    for(const a of [...p.anchors,...p.refs]){
      if(!a||typeof a.id!=="string"||!/^[a-zA-Z0-9_-]+$/.test(a.id)||ids.has(a.id)||typeof a.path!=="string"||
        !EXT.test(a.path)||typeof a.name!=="string")throw Error("Invalid image record.");ids.add(a.id);
    }
    p.anchors.forEach((a,i)=>{num(a.frame,0,p.frames-1,"Anchor frame");if(i&&a.frame<=p.anchors[i-1].frame)throw Error("Anchor frames must increase.");});
    for(const k of ["name","global","override","anchorInstruction","motionInstruction","globalInstruction","checkpoint","base","lora"])
      if(typeof p[k]!=="string")throw Error("Invalid "+k);
    for(const x of Object.values(p.prompts))if(typeof x!=="string")throw Error("Invalid transition prompt.");
    for(const j of p.jobs)if(!j||typeof j.id!=="string"||!Array.isArray(j.paths)||!Array.isArray(j.indices))throw Error("Invalid job.");
    if(!["pairwise","window","continuation"].includes(p.mode)||typeof p.overrideAuto!=="boolean")throw Error("Invalid strategy or prompt mode.");
    return p;
  }
  function timestamp(s){
    if(typeof s!=="string")return null;
    const m=/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?(Z|[+-]\d{2}:\d{2})?$/.exec(s);if(!m)return null;
    const [y,mo,d,h,mi,sec]=m.slice(1,7).map(x=>Number(x||0));if(y<1900||y>new Date().getFullYear()||mo<1||mo>12||d<1||h>23||mi>59||sec>59)return null;
    const n=Date.UTC(y,mo-1,d,h,mi,sec),dt=new Date(n);if(dt.getUTCFullYear()!==y||dt.getUTCMonth()!==mo-1||dt.getUTCDate()!==d)return null;
    if(m[7]&&m[7]!=="Z"&&(+m[7].slice(1,3)>14||+m[7].slice(4)>59||(+m[7].slice(1,3)===14&&+m[7].slice(4)!==0)))return null;
    const t=m[7]?Date.parse(s):n;return Number.isFinite(t)&&t<=Date.now()+86400000?{t,zoned:!!m[7]}:null;
  }
  function parse(raw){
    raw=String(raw||"").trim();try{const a=raw.indexOf("{"),b=raw.lastIndexOf("}");if(a<0||b<=a)throw Error("No JSON");
      const x=JSON.parse(raw.slice(a,b+1)),time=timestamp(x.capture_time)&&typeof x.timestamp_evidence==="string"&&x.timestamp_evidence.trim()?x.capture_time:"";
      return {caption:typeof x.caption==="string"&&x.caption.trim()?x.caption:raw,time,evidence:time?x.timestamp_evidence:"",raw};
    }catch(_){return {caption:raw,time:"",evidence:"",raw};}
  }
  function suggest(p){
    if(p.anchors.length<2)return null;const t=p.anchors.map(a=>a.evidence&&timestamp(a.time));
    if(t.some(x=>!x)||t.some(x=>x.zoned!==t[0].zoned)||t.some((x,i)=>i&&x.t<=t[i-1].t))return null;
    const f=p.anchors[0].frame,last=p.anchors.at(-1).frame,d=t.at(-1).t-t[0].t;
    const out=t.map(x=>f+Math.round((x.t-t[0].t)/d*(last-f)));return out.every((x,i)=>!i||x>out[i-1])?out:null;
  }
  function compose(p,g){return join(p.global,...pairs(p).map(({a,b,prompt})=>"From "+(a.frame/g.fps).toFixed(3)+"s to "+(b.frame/g.fps).toFixed(3)+"s: "+prompt));}
  function compiledPrompt(p,g){
    if(p.mode!=="continuation")return compose(p,g);
    // The native parser treats a line starting with a time as a directive.
    // A caption's own line breaks must not create additional directives.
    return pairs(p).map(({a,prompt},i)=>(i?(a.frame/g.fps).toFixed(3):"0")+"s: "+
      join(p.global,prompt).replace(/\s+/g," ")).join("\n");
  }
  function plan(p,L,only){
    validate(p);if(!L||!L.clip)throw Error("H3 layout unavailable.");
    const g=L.clip;num(p.width,256,4096,"Width");num(p.height,256,4096,"Height");if(p.width%32||p.height%32)throw Error("Canvas must be multiples of 32.");
    num(p.steps,1,40,"Steps");num(p.seed,0,2147483647,"Seed");
    if(!Number.isFinite(p.turbo)||p.turbo<0||p.turbo>1.5||!Number.isFinite(p.scale)||p.scale<0||p.scale>2)throw Error("Invalid Turbo or LoRA strength.");
    if(p.anchors.length<2)throw Error("Add at least two anchors.");
    if(!L.models.includes(p.checkpoint)||!L.bases.includes(p.base))throw Error("Select an H3 checkpoint and base.");
    if(p.sound&&!L.sound)throw Error("Configure the audio VAE first.");
    if(ceil(p.frames,g)!==p.frames)throw Error("Clip must be on the native grid.");
    const refMode=!!L.references[p.checkpoint];
    if(refMode&&(!p.refs.length||p.refs.length>2))throw Error("Reference checkpoint requires one or two appearance references.");
    const refs=refMode?p.refs.map((a,i)=>({slot:"ref"+(i+1),path:a.path})):[];
    function job(label,prompt,aa,indices,n,pieces,requested){
      if(!prompt.trim())throw Error("Enter a prompt for "+label);
      const piece=pieces?p.piece:0;if(pieces&&(!Number.isInteger(piece)||piece<56||ceil(piece,g)!==piece||n<=piece))throw Error("Continuation needs a grid-aligned piece of at least 56 frames and a longer window.");
      const seed=p.seed||1+Math.floor(Math.random()*2147483646);
      return {label,frames:n,requested,indices,seed,fps:g.fps,guides:aa.map((a,i)=>({name:a.name,path:a.path,frame_index:indices[i]})),load:{family:"minimax",primary:p.lora.trim(),donor:"",fast:true,turbo:p.turbo>0,
        negative:"",h3_model:p.checkpoint,base:p.base,frankenstein:false,canvas:[p.width,p.height,pieces?piece:n,aa.length+(pieces?12:0),refs.length]},
        render:{state:{blocks:{},seed,prompt,preview_width:p.width,preview_height:p.height,primary_scale:p.scale,donor_scale:1},
          extra:{keyframes:aa.map((a,i)=>({path:a.path,frame_index:indices[i]})).concat(refs),ref_mode:refMode,panes:"tweaked",
            video:{frames:n,width:p.width,height:p.height,steps:p.steps,turbo:p.turbo,sound:!!p.sound,pieces,piece,speed_boost:false,early:false,loop_back:null,upscale:null,negative:""}}}};
    }
    const pp=pairs(p);
    if(p.mode==="pairwise"||only){
      const list=pp.filter(x=>!only||x.id===only);if(!list.length)throw Error("Unknown transition.");
      return list.map(({a,b,prompt})=>{if(!prompt.trim())throw Error("Enter motion prompt for "+a.name+" → "+b.name);
        const want=b.frame-a.frame+1,n=nearest(want,g);return job(a.name+" → "+b.name,join(p.global,prompt),[a,b],[0,n-1],n,false,want);});
    }
    const manual=p.overrideAuto?"":p.override.trim();
    if(!manual&&pp.some(x=>!x.prompt.trim()))throw Error("Enter every transition prompt or a window override.");
    const prompt=manual||compiledPrompt(p,g);
    return [job(p.mode==="continuation"?"Multi-anchor continuation":"Multi-anchor window",prompt,p.anchors,p.anchors.map(a=>a.frame),p.frames,p.mode==="continuation",p.frames)];
  }
  let p=fresh(),L=null,wired=false,busy=false,cancelled=false,captionID="",timer,selected="",pollEpoch=0;
  const g=()=>L&&L.clip||{offset:5,step:17,fps:24,max:124};
  const say=(text,bad=false)=>{const n=$("seqStatus");n.textContent=text;n.classList.toggle("bad",bad);};
  function syncOverride(){
    if(p.overrideAuto){
      p.override=compiledPrompt(p,g());
      if($("seqOverride").value!==p.override)$("seqOverride").value=p.override;
    }
    $("seqOverrideNote").textContent=p.mode==="pairwise"?"Pairwise ignores the window override.":
      p.overrideAuto?"Linked to the current strategy, timing and transition prompts. Edit to make it manual.":
      p.override.trim()?"Manual override; used as written for window and continuation.":"Blank means compile from the current transition prompts.";
  }
  const save=()=>{syncOverride();try{localStorage.setItem(KEY,JSON.stringify(p));}catch(e){say("Browser storage failed; export JSON.",true);}};
  const put=(o,k,v)=>{o[k]=v;save();};
  const btn=(text,onclick,disabled=false)=>el("button",{type:"button",class:"btn btn-sm",text,onclick,disabled});
  const field=(text,node)=>el("label",{class:"seq-field"},el("span",{text}),node);
  function inp(v,set,type="text",attrs={}){const n=el("input",{type,...attrs});n.value=v??"";n.addEventListener("change",()=>set(type==="number"?(n.value===""?NaN:Number(n.value)):n.value));return n;}
  function area(v,set,rows=3){const n=el("textarea",{rows});n.value=v||"";n.addEventListener("input",()=>set(n.value));return n;}
  function select(k,values,redraw=false){const n=el("select",{},values.map(x=>el("option",{value:x,text:x})));n.value=p[k];n.addEventListener("change",()=>{put(p,k,n.value);if(redraw)draw();});return n;}
  const setting=(label,k,type="text",attrs={})=>field(label,inp(p[k],v=>put(p,k,v),type,attrs));
  const thumb=a=>"/api/thumb?path="+encodeURIComponent(a.path)+"&t="+encodeURIComponent(TOKEN);
  function lock(on,kind){busy=on;$("seqEditor").disabled=on;$("seqCancel").hidden=!on||kind!=="caption";}
  function timing(){const s=suggest(p);$("seqUseTimes").disabled=!s||busy;$("seqTimeNote").textContent=s?"Every keystone has ordered, plausible timestamps and claimed evidence. Review before applying.":"Manual timing. Timestamp suggestions require complete, ordered dates and times with visible evidence for every keystone.";}
  function draw(){
    for(const [id,k] of [["seqName","name"],["seqFrames","frames"],["seqMode","mode"],["seqGlobal","global"],["seqOverride","override"],["seqAnchorInstruction","anchorInstruction"],["seqMotionInstruction","motionInstruction"],["seqGlobalInstruction","globalInstruction"]])$(id).value=p[k];
    syncOverride();$("seqCompose").disabled=p.mode==="pairwise";$("seqOverride").disabled=p.mode==="pairwise";
    const bar=$("seqTimeline");bar.replaceChildren();
    for(const [i,a] of p.anchors.entries()){
      const n=el("button",{type:"button",class:"seq-marker"+(a.id===selected?" selected":""),text:String(i+1),title:a.name+" at frame "+a.frame,"aria-label":"Anchor "+(i+1)+" frame "+a.frame});
      n.style.left=(a.frame/(p.frames-1)*100)+"%";n.addEventListener("click",()=>{selected=a.id;draw();});
      n.addEventListener("pointerdown",e=>{if(busy||e.button!==0)return;e.preventDefault();n.setPointerCapture(e.pointerId);const r=bar.getBoundingClientRect();
        const drag=ev=>{const f=move(p,a.id,(ev.clientX-r.left)/Math.max(1,r.width)*(p.frames-1));n.style.left=(f/(p.frames-1)*100)+"%";$("seqReadout").textContent="Frame "+f+" · "+(f/g().fps).toFixed(3)+" s";};
        const end=()=>{n.removeEventListener("pointermove",drag);n.removeEventListener("pointerup",end);n.removeEventListener("pointercancel",end);selected=a.id;save();draw();};
        n.addEventListener("pointermove",drag);n.addEventListener("pointerup",end);n.addEventListener("pointercancel",end);
      });bar.append(n);
    }
    $("seqReadout").textContent=p.frames+" frames · "+((p.frames-1)/g().fps).toFixed(3)+" s to last frame at "+g().fps+" FPS";
    $("seqRangeNote").textContent=p.mode==="window"&&p.frames>g().max?"Beyond the model\u0027s native "+g().max+"-frame range; the native engine permits longer clips, but memory and quality are unverified.":"";
    function card(a,i,ref){
      const c=el("article",{class:"seq-card",draggable:String(!ref&&!busy)}),actions=el("div",{class:"seq-actions"});
      if(!ref){
        actions.append(btn("←",()=>{reorder(p,i,i-1);save();draw();},i===0),btn("→",()=>{reorder(p,i,i+1);save();draw();},i===p.anchors.length-1));
        c.addEventListener("dragstart",e=>e.dataTransfer.setData("text/x-fizgig-anchor",a.id));
        c.addEventListener("dragover",e=>{if(e.dataTransfer.types.includes("text/x-fizgig-anchor"))e.preventDefault();});
        c.addEventListener("drop",e=>{const from=p.anchors.findIndex(x=>x.id===e.dataTransfer.getData("text/x-fizgig-anchor"));if(!busy&&from>=0){e.preventDefault();e.stopPropagation();reorder(p,from,i);save();draw();}});
      }
      actions.append(btn("Caption",()=>caption([{kind:ref?"ref":"anchor",a}])),btn("Remove",()=>{const arr=ref?p.refs:p.anchors;arr.splice(arr.indexOf(a),1);save();draw();}));
      c.append(el("img",{src:thumb(a),alt:a.name,loading:"lazy",draggable:"false"}),el("strong",{text:(ref?"Reference ":"Keystone ")+(i+1)+": "+a.name}),actions);
      if(!ref){const change=v=>{if(Number.isFinite(v)){move(p,a.id,v);save();}draw();};
        c.append(field("Frame",inp(a.frame,change,"number",{min:0,max:p.frames-1})),field("Playback seconds",inp((a.frame/g().fps).toFixed(3),v=>change(v*g().fps),"number",{step:.001,min:0})));
      }
      c.append(field("Caption",area(a.caption,v=>put(a,"caption",v))));
      if(!ref)c.append(field("Capture time",inp(a.time,v=>{put(a,"time",v);timing();})),field("Visible timestamp evidence",inp(a.evidence,v=>{put(a,"evidence",v);timing();})));
      if(a.raw)c.append(el("details",{},el("summary",{text:"Raw caption response"}),el("pre",{text:a.raw})));
      return c;
    }
    $("seqAnchors").replaceChildren(...p.anchors.map((a,i)=>card(a,i,false)));$("seqRefs").replaceChildren(...p.refs.map((a,i)=>card(a,i,true)));
    $("seqGaps").replaceChildren(...pairs(p).map(({a,b,id,prompt})=>el("article",{class:"seq-card"},el("strong",{text:a.name+" → "+b.name}),
      el("span",{class:"seq-note",text:"Gap "+(b.frame-a.frame)+" frames; pairwise native clip "+nearest(b.frame-a.frame+1,g())+" frames."}),
      area(prompt,v=>{p.prompts[id]=v;save();},4),el("div",{class:"seq-actions"},btn("Infer motion",()=>caption([{kind:"transition",a,b,id}])),btn("Render pair",()=>submit(id))))));
    timing();$("seqRecover").disabled=!p.pending||busy;
    if(L){
      const sound=el("input",{type:"checkbox",disabled:!L.sound});sound.checked=!!p.sound;sound.addEventListener("change",()=>put(p,"sound",sound.checked));
      $("seqSettings").replaceChildren(field("Checkpoint",select("checkpoint",L.models,true)),field("Base",select("base",L.bases)),
        setting("Width","width","number",{min:256,step:32}),setting("Height","height","number",{min:256,step:32}),setting("Steps","steps","number",{min:1,max:40}),
        setting("Turbo","turbo","number",{min:0,max:1.5,step:.05}),setting("Seed (0=random)","seed","number",{min:0}),setting("Optional LoRA path on server","lora"),
        setting("LoRA strength","scale","number",{min:0,max:2,step:.05}),setting("Continuation piece frames","piece","number",{min:56,step:g().step}),field("Sound",sound));
      $("seqModeHelp").textContent=p.mode==="pairwise"?"Independent native clips, separate prompts; not assembled or retimed.":p.mode==="window"?"One shared text embedding. Timed descriptions are textual, not frame-scoped attention.":"Timed prompts selected per continuation piece, not exact frame spans. Short transitions may be skipped; the result reports the actual piece schedule.";
      $("seqRefHelp").textContent=L.references[p.checkpoint]?"Experimental mixed ref2va/temporal guides; GPU validation needed.":"References inform VLM prompts, not H3 guides, with the first/last checkpoint.";
    }
    drawJobs();
  }
  async function upload(files,ref){
    if(busy)return;lock(true,"upload");let count=0;const failures=[];
    try{for(const f of files){try{if(!EXT.test(f.name))throw Error("Unsupported image.");
      const r=await uploadResumable({single:1,name:uid()+"-"+tidyName(f.name)},f,sent=>say("Uploading "+f.name+" "+Math.round(sent/Math.max(1,f.size)*100)+"%"));
      if(!r.ok||!r.data.path)throw Error(r.data.error||"No upload path.");
      const a={id:uid(),name:f.name,path:r.data.path,caption:"",time:"",evidence:""};
      if(ref)p.refs.push(a);else{a.frame=p.anchors.length?p.anchors.at(-1).frame+21:0;p.frames=Math.max(p.frames,ceil(a.frame+1,g()));p.anchors.push(a);}
      count++;save();draw();
    }catch(e){failures.push(f.name+": "+e.message);}}say(count+" uploaded. "+failures.join("; "),!!failures.length);}
    finally{lock(false);draw();}
  }
  async function wait(id){for(;;){const r=await api("/api/captions/sequence?id="+encodeURIComponent(id));if(r.status==="done")return r.text;
    if(!["loading","running"].includes(r.status)){const e=Error(r.error||"Caption "+r.status+".");e.terminal=true;e.status=r.status;throw e;}
    say("Qwen3-VL "+r.status+"…");await new Promise(r=>setTimeout(r,1000));}}
  function body(t){
    if(t.kind==="anchor")return {paths:[t.a.path],instruction:p.anchorInstruction,max_tokens:512};
    if(t.kind==="ref")return {paths:[t.a.path],instruction:"Describe this appearance reference only. Do not infer capture time.",max_tokens:384};
    if(t.kind==="global")return {paths:t.anchors.map(a=>a.path),instruction:p.globalInstruction,max_tokens:512};
    const refs=p.refs.slice(0,6);return {paths:[t.a.path,t.b.path,...refs.map(x=>x.path)],max_tokens:512,
      instruction:join(p.motionInstruction,"Interval: "+((t.b.frame-t.a.frame)/g().fps).toFixed(3)+" seconds.","Continuity: "+p.global,
        "Start: "+(t.a.caption||""),"End: "+(t.b.caption||""),...p.refs.map((r,i)=>"Reference "+(i+1)+(i<6?" (image supplied)":" (caption only)")+": "+(r.caption||""))).slice(0,12000)};
  }
  function apply(t,text){const a=[...p.anchors,...p.refs].find(x=>x.id===t.anchor);if(t.kind==="anchor"&&a)Object.assign(a,parse(text));
    else if(t.kind==="ref"&&a)a.caption=text;else if(t.kind==="global")p.global=t.append?join(p.global,text):text;else if(t.kind==="transition")p.prompts[t.transition]=text;}
  async function cancelCurrent(id){
    try{const r=await api("/api/captions/sequence/cancel",{id});say(r.ok?"Stopping caption.":(r.reason||"Caption no longer active."));}
    catch(e){say(e.message,true);}
  }
  async function caption(tasks){
    if(busy||!tasks.length)return;
    if(p.pending){await recover();if(p.pending)return;}
    lock(true,"caption");cancelled=false;
    try{
      const st=await api("/api/studio/status"),q=await api("/api/studio/queue");
      if(st.state!=="idle"&&!st.rendering&&!st.worker_busy&&!q.job&&(!q.left||q.paused)){
        if(!confirm("Unload Studio for captioning? Save any unsaved preview first."))return;await api("/api/studio/reset",{});}
      for(const [i,t] of tasks.entries()){if(cancelled)break;say("Caption "+(i+1)+"/"+tasks.length);
        const r=await api("/api/captions/sequence",body(t));if(!r.id)throw Error(r.error||"Caption not accepted.");
        captionID=r.id;p.pending={id:r.id,kind:t.kind,anchor:t.a&&t.a.id,transition:t.id,append:!!t.append};save();
        if(cancelled)await cancelCurrent(r.id); // cancel requested while the POST was in flight
        apply(p.pending,await wait(r.id));delete p.pending;captionID="";save();draw();
      }say(cancelled?"Caption batch stopped.":"Caption batch finished.");
    }catch(e){if(e.terminal){delete p.pending;save();}if(cancelled&&e.status==="stopped")say("Caption batch stopped.");else say(e.message,true);}finally{captionID="";lock(false);draw();}
  }
  async function recover(){if(busy||!p.pending)return;const t=p.pending;cancelled=false;lock(true,"caption");captionID=t.id;
    try{apply(t,await wait(t.id));delete p.pending;say("Recovered caption.");}catch(e){if(e.terminal)delete p.pending;if(cancelled&&e.status==="stopped")say("Caption batch stopped.");else say(e.message,true);}finally{captionID="";save();lock(false);draw();}}
  function allTasks(){const tasks=p.anchors.map(a=>({kind:"anchor",a})).concat(p.refs.map(a=>({kind:"ref",a})));
    for(let i=0;i<p.anchors.length;i+=7)tasks.push({kind:"global",anchors:p.anchors.slice(i?i-1:i,i+7),append:i>0});
    return tasks.concat(pairs(p).map(t=>({kind:"transition",...t})));
  }
  async function submit(only){
    if(busy)return;lock(true,"render");try{const jobs=plan(p,L,only),q=await api("/api/studio/queue");
      if(q.paused&&!confirm("Studio queue is paused. Add without resuming?"))return;
      for(const j of jobs){const r=await api("/api/studio/queue/add",{load:j.load,render:j.render,label:"Sequence: "+j.label,model:"MiniMax H3",lora:p.lora.split(/[\\/]/).pop()});
        if(!r.id)throw Error(r.error||"Queue did not return an ID.");
        p.jobs.push({id:r.id,label:j.label,indices:j.indices,frames:j.frames,requested:j.requested,seed:j.seed,status:"waiting",paths:[],request:j});save();drawJobs();
      }say(jobs.length+" real Studio job(s) queued.");
    }catch(e){say(e.message,true);}finally{lock(false);draw();poll();}
  }
  // A native clip is constant-rate. Seek into the guide's frame rather than
  // to its exact boundary, where timestamp rounding can display the previous frame.
  function inspectGuide(video,index,fps){
    const seek=()=>{video.pause();video.currentTime=Math.min((index+.5)/fps,Math.max(0,video.duration-.001));};
    if(video.readyState>=1)seek();else video.addEventListener("loadedmetadata",seek,{once:true});
  }
  function guideStrip(j,video){
    const request=j.request||{}, fps=Number.isFinite(request.fps)&&request.fps>0?request.fps:g().fps;
    const raw=request.guides||request.render?.extra?.keyframes||[];
    const guides=Array.isArray(raw)?raw.filter(a=>a&&Number.isSafeInteger(a.frame_index)&&a.frame_index>=0&&a.frame_index<j.frames&&typeof a.path==="string"):[];
    if(!guides.length)return null;
    return el("div",{class:"seq-guide-strip"},el("span",{class:"seq-note",text:"Inspect source keystones at their intended output frames"}),el("div",{class:"seq-actions"},
      ...guides.map((a,i)=>el("button",{type:"button",class:"btn btn-sm seq-guide",title:a.name||a.path,"aria-label":"Inspect guide "+(i+1)+" at frame "+a.frame_index,
        onclick:()=>inspectGuide(video,a.frame_index,fps)},el("img",{src:thumb(a),alt:a.name||"Source keystone "+(i+1),loading:"lazy"}),el("span",{text:"Frame "+a.frame_index+" · "+(a.frame_index/fps).toFixed(3)+" s"})))));
  }
  function drawJobs(){
    const box=$("seqJobs"),stamp=JSON.stringify(p.jobs);if(box.dataset.stamp===stamp)return;
    // Keep unchanged video elements mounted while another render changes status.
    const old=new Map(Array.from(box.children,n=>[n.dataset.jobId,n]));
    const ordered=p.jobs.slice().reverse();
    for(const [i,j] of ordered.entries()){
      const sig=JSON.stringify(j),previous=old.get(j.id);old.delete(j.id);
      let c=previous;
      if(!previous||previous.dataset.stamp!==sig){
      c=el("article",{class:"seq-card"},el("strong",{text:j.label+" · "+j.status}),
        el("span",{class:"seq-note",text:j.frames+" native frames; requested "+j.requested+"; seed "+j.seed+"; guides "+j.indices.join(", ")}));
      if(j.metrics){
        const m=j.metrics, values=[];
        if(Number.isFinite(m.render_seconds))values.push("Worker "+m.render_seconds.toFixed(2)+" s");
        if(Number.isFinite(m.peak_allocated_gib))values.push("Peak allocated "+m.peak_allocated_gib.toFixed(2)+" GiB");
        if(Number.isFinite(m.peak_reserved_gib))values.push("Peak reserved "+m.peak_reserved_gib.toFixed(2)+" GiB");
        if(values.length)c.append(el("span",{class:"seq-note",text:values.join(" · ")}));
        if(Array.isArray(m.continuation))c.append(el("details",{},el("summary",{text:"Actual native continuation piece prompts"}),el("pre",{text:JSON.stringify(m.continuation,null,2)})));
      }
      if(j.error)c.append(el("span",{class:"bad",text:j.error}));
      for(const path of j.paths){const href="/api/studio/output?path="+encodeURIComponent(path)+"&t="+encodeURIComponent(TOKEN);
        if(/\.mp4$/i.test(path)){const video=el("video",{controls:true,preload:"metadata",src:href});c.append(video);const strip=guideStrip(j,video);if(strip)c.append(strip);}c.append(el("a",{href,target:"_blank",rel:"noopener",text:path.split(/[\\/]/).pop()}));}
      if(j.status==="waiting")c.append(btn("Remove job",async()=>{try{await api("/api/studio/queue/remove",{id:j.id});j.status="removed";save();poll();}catch(e){say(e.message,true);}}));
      c.append(el("details",{},el("summary",{text:"Exact render request"}),el("pre",{text:JSON.stringify(j.request,null,2)})));
      c.dataset.jobId=j.id;c.dataset.stamp=sig;
      if(previous)box.replaceChild(c,previous);
      }
      if(box.children[i]!==c)box.insertBefore(c,box.children[i]||null);
    }
    for(const n of old.values())box.removeChild(n);
    box.dataset.stamp=stamp;
  }
  async function poll(){
    clearTimeout(timer);const epoch=++pollEpoch,current=p;if(!$("tab-sequence").classList.contains("active"))return;
    const stale=()=>epoch!==pollEpoch||current!==p||!$("tab-sequence").classList.contains("active");
    try{const q=await api("/api/studio/queue");if(stale())return;let changed=false;
      for(const j of p.jobs){const live=q.items.find(x=>x.id===j.id);
        if(live){const v={status:live.status,paths:live.paths||[],error:live.error||"",metrics:live.metrics||null};if(j.status!==v.status||j.error!==v.error||JSON.stringify(j.paths)!==JSON.stringify(v.paths)||JSON.stringify(j.metrics)!==JSON.stringify(v.metrics)){Object.assign(j,v);changed=true;}}
        else if(["waiting","loading","swapping","rendering"].includes(j.status)){j.status="unavailable";j.error="Job no longer appears in queue.";changed=true;}}
      if(changed)save();drawJobs();$("seqQueueStatus").textContent=q.paused?"Paused: "+q.reason:q.waiting||(q.job?"Studio queue active.":"Studio queue idle.");
      const st=await api("/api/studio/status");if(stale())return;
      $("seqDiagnostic").textContent=[st.status||st.state||"",Array.isArray(st.progress)?("Progress "+st.progress.join("/")):"",...(st.log||[])].filter(Boolean).join("\n");
      $("seqResume").disabled=!q.paused;$("seqPause").disabled=q.paused||!q.left;
    }catch(e){if(stale())return;$("seqQueueStatus").textContent=e.message;}
    if(!stale())timer=setTimeout(poll,1500);
  }
  async function open(){
    if(!wired)wire();
    try{L=(await api("/api/studio/layout?family=minimax")).video;if(!L||!L.clip)throw Error("H3 layout unavailable.");
      if(!L.models.includes(p.checkpoint))p.checkpoint=L.models[0];if(!L.bases.includes(p.base))p.base=L.bases[0];if(!L.sound)p.sound=false;
      p.frames=ceil(p.frames,g());save();draw();poll();if(p.pending)recover();
    }catch(e){say(e.message,true);}
  }
  function wire(){
    if(wired||!$("seqEditor"))return;wired=true;
    try{const raw=localStorage.getItem(KEY);if(raw)p=validate({...fresh(),...JSON.parse(raw)});}catch(e){say("Cannot restore project: "+e.message,true);}
    const on=(id,evt,fn)=>$(id).addEventListener(evt,fn);
    for(const [id,k] of [["seqName","name"],["seqGlobal","global"],["seqAnchorInstruction","anchorInstruction"],["seqMotionInstruction","motionInstruction"],["seqGlobalInstruction","globalInstruction"]])
      on(id,"input",()=>put(p,k,$(id).value));
    on("seqOverride","input",()=>{p.overrideAuto=false;put(p,"override",$("seqOverride").value);});
    on("seqFrames","change",()=>{const n=Number($("seqFrames").value);if(!Number.isSafeInteger(n)||n<5||n>100000||p.anchors.some(a=>a.frame>=ceil(n,g()))){say("Enter a valid clip length containing every anchor.",true);draw();return;}p.frames=ceil(n,g());save();draw();});
    on("seqMode","change",()=>{put(p,"mode",$("seqMode").value);draw();});
    for(const [id,drop,ref] of [["seqAddAnchors","seqAnchorDrop",false],["seqAddRefs","seqRefDrop",true]]){
      on(id,"change",e=>{const f=[...e.target.files];e.target.value="";upload(f,ref);});on(drop,"dragover",e=>{if(e.dataTransfer.types.includes("Files"))e.preventDefault();});
      on(drop,"drop",e=>{if(e.dataTransfer.files.length){e.preventDefault();upload([...e.dataTransfer.files],ref);}});
    }
    on("seqRecover","click",()=>recover());
    on("seqCaptionAll","click",()=>caption(allTasks()));on("seqCaptionAnchors","click",()=>caption(p.anchors.map(a=>({kind:"anchor",a}))));
    on("seqInferAll","click",()=>caption(pairs(p).map(t=>({kind:"transition",...t}))));
    on("seqCancel","click",async()=>{cancelled=true;say("Cancellation requested.");if(captionID)await cancelCurrent(captionID);});
    on("seqUseTimes","click",()=>{const f=suggest(p);if(f&&confirm("Apply reviewed timestamps as relative spacing within current endpoint frames?")){p.anchors.forEach((a,i)=>a.frame=f[i]);save();draw();}});
    on("seqCompose","click",()=>{p.overrideAuto=true;save();draw();});on("seqRender","click",()=>submit());
    on("seqNativeStudio","click",()=>showTab("studio"));
    on("seqPause","click",async()=>{try{await api("/api/studio/queue/pause",{reason:"Paused in Sequence Studio."});poll();}catch(e){say(e.message,true);}});
    on("seqResume","click",async()=>{try{await api("/api/studio/queue/resume",{});poll();}catch(e){say(e.message,true);}});
    on("seqExport","click",()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(p,null,2)],{type:"application/json"}));el("a",{href:url,download:"sequence-project.json"}).click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
    on("seqImport","change",async e=>{const f=e.target.files[0];e.target.value="";if(f)try{const x=validate({...fresh(),...JSON.parse(await f.text())});if(confirm("Replace project? Server images and jobs remain.")){p=x;save();open();}}catch(err){say(err.message,true);}});
    on("seqNew","click",()=>{if(confirm("Clear project? Export first if desired. Server files and jobs remain.")){p=fresh();save();open();}});draw();
  }
  window.FizgigSequenceStudio=Object.freeze({wire,open,contract:Object.freeze({fresh,pairs,ceil,nearest,move,reorder,validate,timestamp,parse,suggest,compose,compiledPrompt,plan})});
})();
