/* Sequence Studio. Native Fizgig upload, Qwen3-VL worker and Studio queue. */
"use strict";
(() => {
  const KEY="fizgig_sequence_v1", EXT=/\.(png|jpe?g|webp|bmp|avif)$/i;
  const ANCHOR='Describe visible content, subject, camera and lighting. Return JSON with "caption", "capture_time" (ISO 8601 date AND time only if explicitly readable in the image, otherwise null), and "timestamp_evidence" (exact visible text or null). Never guess time or events.';
  const MOTION="First two images are chronological start/end keystones. Any subsequent images are appearance references, not temporal anchors. Infer plausible motion connecting the first two within the stated interval; do not invent camera motion without visual evidence. Return an actionable video prompt.";
  const GLOBAL="Describe consistent subject, setting, appearance and camera across these ordered images. Distinguish uncertainty; return a continuity prompt.";
  const fresh=()=>({version:1,id:uid(),name:"Untitled sequence",anchors:[],refs:[],prompts:{},global:"",override:"",overrideAuto:false,
    anchorInstruction:ANCHOR,motionInstruction:MOTION,globalInstruction:GLOBAL,
    frames:124,width:640,height:768,steps:6,turbo:.75,seed:42,mode:"pairwise",piece:73,base:"",checkpoint:"",lora:"",scale:1,sound:false,negative:"",assembleFinal:false,assemblyAudio:"silent",captionTokens:512,canvasManual:false,settingsFamily:"minimax",modelSettings:{},jobs:[]});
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
    if(!p.id)p.id=uid();
    if(p.assembleFinal==null)p.assembleFinal=false;
    if(!p.assemblyAudio)p.assemblyAudio="silent";
    if(p.captionTokens==null)p.captionTokens=512;
    if(p.canvasManual==null)p.canvasManual=false;
    if(typeof p.canvasManual!=="boolean")throw Error("Invalid canvas preference.");
    num(p.captionTokens,64,2048,"Caption output tokens");
    if(typeof p.assembleFinal!=="boolean"||!["silent","keep"].includes(p.assemblyAudio))throw Error("Invalid pairwise assembly settings.");
    num(p.frames,2,100000,"Frames");const ids=new Set();
    for(const a of [...p.anchors,...p.refs]){
      if(!a||typeof a.id!=="string"||!/^[a-zA-Z0-9_-]+$/.test(a.id)||ids.has(a.id)||typeof a.path!=="string"||
        !EXT.test(a.path)||typeof a.name!=="string")throw Error("Invalid image record.");ids.add(a.id);
    }
    p.anchors.forEach((a,i)=>{num(a.frame,0,p.frames-1,"Anchor frame");if(i&&a.frame<=p.anchors[i-1].frame)throw Error("Anchor frames must increase.");});
    for(const k of ["name","global","override","anchorInstruction","motionInstruction","globalInstruction","checkpoint","base","lora"])
      if(typeof p[k]!=="string")throw Error("Invalid "+k);
    if(typeof p.settingsFamily!=="string"||!p.modelSettings||typeof p.modelSettings!=="object"||Array.isArray(p.modelSettings))throw Error("Invalid model settings.");
    for(const x of Object.values(p.prompts))if(typeof x!=="string")throw Error("Invalid transition prompt.");
    for(const j of p.jobs)if(!j||typeof j.id!=="string"||!Array.isArray(j.paths)||!Array.isArray(j.indices))throw Error("Invalid job.");
    if(!["pairwise","window","continuation","forward","reference"].includes(p.mode)||typeof p.overrideAuto!=="boolean")throw Error("Invalid strategy or prompt mode.");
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
  // Editorial timing is not a model's native frame grid. Both supported
  // video families use 24 FPS; a different clock must be mapped explicitly.
  const CLOCK={fps:24};
  const refMode=(p,L)=>!!(L&&L.references&&L.references[p.checkpoint]);
  const choices=(p,L)=>{
    if(!L||!L.clip||L.clip.fps!==CLOCK.fps)return [];
    const slots=L.frame_slots||[], ref=refMode(p,L), out=[];
    if(ref)out.push(["reference","Reference-only animation"]);
    if(!ref&&slots.includes("first")&&slots.includes("last"))out.push(["pairwise","Pairwise reconstruction"]);
    if(ref&&L.indexed_guides)out.push(["pairwise","Pairwise mixed guides (experimental)"]);
    if(L.indexed_guides)out.push(["window",ref?"Multi-anchor mixed window (experimental)":"One multi-anchor window"]);
    if(L.indexed_guides&&L.pieces)out.push(["continuation",ref?"Mixed continuation (experimental)":"Multi-anchor continuation"]);
    if(!ref&&slots.includes("first")&&L.first_frame_ready!==false)out.push(["forward","Forward animation (start frame only)"]);
    return out;
  };
  const independent=mode=>["pairwise","forward","reference"].includes(mode);
  const nativeMin=g=>g.offset===1?g.offset+g.step:g.offset;
  const nativePair=(want,g)=>Math.max(nativeMin(g),nearest(want,g));
  const maxSteps=L=>Math.max(40,L.base_steps||0);
  const cfgFor=(p,L)=>p.turbo>0&&L.speed_available!==false?L.cfg_fast:L.cfg_full;
  const settingsKeys=["width","height","canvasManual","steps","turbo","seed","mode","piece","base","checkpoint","lora","scale","sound","negative","override","overrideAuto"];
  // Match a source image using the dimensions actually advertised by this model.
  // Prefer aspect match; use area only to resolve near-equivalent candidates.
  function fitCanvas(ratio,L,p){
    if(!Number.isFinite(ratio)||ratio<=0||!L?.dims?.length)return null;
    const edge=L.clip?.edge_multiple||32, vals=[...new Set(L.dims.map(Number))]
      .filter(n=>Number.isSafeInteger(n)&&n>=edge&&n<=4096&&n%edge===0);
    let best=null, score=Infinity, area=Math.max(1,p.width*p.height);
    for(const w of vals)for(const h of vals){
      const mismatch=Math.abs(Math.log((w/h)/ratio));
      const cost=mismatch+Math.abs(Math.log(w*h/area))*.02;
      if(cost<score){score=cost;best={width:w,height:h};}
    }
    return best;
  }
  function modelSettings(p,L){
    if(p.settingsFamily!==L.key){
      p.modelSettings={...p.modelSettings,[p.settingsFamily]:Object.fromEntries(settingsKeys.map(k=>[k,p[k]]))};
      const defaults={width:Number(L.size[0]),height:Number(L.size[1]),canvasManual:false,steps:L.speed_available===false?L.base_steps:(L.steps||L.base_steps),
        turbo:L.speed_available===false?0:(L.speed_strength??0),seed:42,mode:"pairwise",piece:L.pieces||0,base:L.bases[0]||"",
        checkpoint:L.models[0]||"",lora:"",scale:L.default_strength||1,sound:false,
        negative:L.negative_default||"",override:"",overrideAuto:false};
      const stored=p.modelSettings[L.key]||{};
      Object.assign(p,defaults,Object.fromEntries(settingsKeys.filter(k=>Object.hasOwn(stored,k)&&typeof stored[k]===typeof defaults[k]).map(k=>[k,stored[k]])));
      p.settingsFamily=L.key;
    }
    // New or restored settings cannot advertise an unavailable speed adapter.
    if(L.speed_available===false&&p.turbo>0){p.turbo=0;p.steps=L.base_steps||p.steps;}
    if(!L.models.includes(p.checkpoint))p.checkpoint=L.models[0]||"";
    if(!L.bases.includes(p.base))p.base=L.bases[0]||"";
    const modes=choices(p,L);
    if(modes.length&&!modes.some(([k])=>k===p.mode))p.mode=modes[0][0];
  }
  function plan(p,L,only){
    validate(p);
    if(L&&L.first_frame_ready===false&&p.mode==="forward")throw Error("Configure Vimoo SigLIP in Preferences before queuing first-frame animation.");
    if(!L||!choices(p,L).length)throw Error("Select a supported video model using the app model switch.");
    if(!choices(p,L).some(([mode])=>mode===p.mode))throw Error("This strategy is not supported by the selected model/checkpoint.");
    const g=L.clip, edge=g.edge_multiple||32;
    num(p.width,edge,4096,"Width");num(p.height,edge,4096,"Height");
    if(p.width%edge||p.height%edge)throw Error("Canvas must be multiples of "+edge+".");
    num(p.steps,1,maxSteps(L),"Steps");num(p.seed,0,2147483647,"Seed");
    if(!Number.isFinite(p.turbo)||p.turbo<0||p.turbo>1.5||!Number.isFinite(p.scale)||p.scale<0||p.scale>2)throw Error("Invalid speed or LoRA strength.");
    if(p.anchors.length<2)throw Error("Add at least two anchors.");
    if((L.models.length&&!L.models.includes(p.checkpoint))||(L.bases.length&&!L.bases.includes(p.base)))throw Error("Select a native checkpoint and base.");
    const ref=refMode(p,L);
    if(ref&&(!p.refs.length||p.refs.length>2))throw Error("Reference checkpoint requires one or two appearance references in Fizgig.");
    const refs=ref?p.refs.map((a,i)=>({slot:"ref"+(i+1),path:a.path})):[];
    const speed=L.speed_label&&L.speed_available!==false?p.turbo:0;
    const negative=cfgFor(p,L)>1?String(p.negative||"").trim():"";
    function job(label,prompt,aa,indices,n,pieces,requested,mode,target){
      if(!prompt.trim())throw Error("Enter a prompt for "+label);
      const piece=pieces?p.piece:0;
      if(pieces&&(!L.pieces||!Number.isInteger(piece)||piece<56||ceil(piece,g)!==piece||n<=piece))throw Error("Continuation needs a grid-aligned piece of at least 56 frames and a longer window.");
      const seed=p.seed||1+Math.floor(Math.random()*2147483646);
      const guides=aa.map((a,i)=>({name:a.name,path:a.path,frame_index:indices[i]}));
      // Ordinary pairwise/forward and reference-only requests use native Studio
      // slots. Indexed guides are reserved for joint windows or mixed references.
      const keyframes=mode==="forward"?[{slot:"first",path:aa[0].path}]:
        mode==="reference"?refs:mode==="pairwise"&&!ref?[{slot:"first",path:aa[0].path},{slot:"last",path:aa[1].path}]:
        guides.map(({path,frame_index})=>({path,frame_index})).concat(refs);
      return {label,model:L.name||L.key,mode,frames:n,requested,indices,seed,fps:g.fps,guides,
        comparison:target?{name:target.name,path:target.path,frame_index:n-1}:null,
        load:{family:L.key,primary:p.lora.trim(),donor:"",fast:true,turbo:speed>0,
          negative,h3_model:p.checkpoint,base:p.base,frankenstein:false,
          canvas:[p.width,p.height,pieces?piece:n,aa.length+(pieces?12:0),refs.length]},
        render:{state:{blocks:{},seed,prompt,preview_width:p.width,preview_height:p.height,primary_scale:p.scale,donor_scale:1},
          extra:{keyframes,ref_mode:ref,panes:"tweaked",video:{frames:n,width:p.width,height:p.height,
            steps:p.steps,turbo:speed,sound:!!p.sound&&!!L.sound,pieces,piece,speed_boost:false,early:false,
            loop_back:null,upscale:null,negative}}}};
    }
    const pp=pairs(p), mode=p.mode;
    if(independent(mode)||only){
      if(only&&!independent(mode))throw Error("Select an independent clip strategy to render a single transition.");
      const list=pp.filter(x=>!only||x.id===only);if(!list.length)throw Error("Unknown transition.");
      return list.map(({a,b,prompt})=>{
        if(!prompt.trim())throw Error("Enter motion prompt for "+a.name+" → "+b.name);
        const want=b.frame-a.frame+1,n=nativePair(want,g);
        const aa=mode==="reference"?[]:mode==="forward"?[a]:[a,b];
        const indices=mode==="reference"?[]:mode==="forward"?[0]:[0,n-1];
        return job(a.name+" → "+b.name,join(p.global,prompt),aa,indices,n,false,want,mode,mode==="pairwise"?null:b);
      });
    }
    const manual=p.overrideAuto?"":p.override.trim();
    if(!manual&&pp.some(x=>!x.prompt.trim()))throw Error("Enter every transition prompt or a window override.");
    const prompt=manual||compiledPrompt(p,g), n=Math.max(nativeMin(g),ceil(p.frames,g));
    return [job(mode==="continuation"?"Multi-anchor continuation":"Multi-anchor window",prompt,p.anchors,p.anchors.map(a=>a.frame),n,mode==="continuation",p.frames,mode)];
  }
  let p=fresh(),L=null,wired=false,busy=false,cancelled=false,captionID="",timer,selected="",selectedGap="",pollEpoch=0,layoutEpoch=0;
  const g=()=>CLOCK;
  const say=(text,bad=false)=>{const n=$("seqStatus");n.textContent=text;n.classList.toggle("bad",bad);};
  // A determinate bar shows only measured work. Unknown worker duration stays indeterminate.
  function meter(id,done,total,active){
    const n=$(id);n.hidden=!active;if(!active)return;
    if(Number.isFinite(done)&&Number.isFinite(total)&&total>0){
      n.max=total;n.value=Math.max(0,Math.min(total,done));
    }else n.removeAttribute("value");
  }
  function syncOverride(){
    if(p.overrideAuto){
      p.override=compiledPrompt(p,g());
      if($("seqOverride").value!==p.override)$("seqOverride").value=p.override;
    }
    $("seqOverrideNote").textContent=independent(p.mode)?"Independent clips use their own transition prompts, not the window override.":
      p.overrideAuto?"Linked to the current strategy, timing and transition prompts. Edit to make it manual.":
      p.override.trim()?"Manual override; used as written for window and continuation.":"Blank means compile from the current transition prompts.";
  }
  const save=()=>{syncOverride();try{localStorage.setItem(KEY,JSON.stringify(p));}catch(e){say("Browser storage failed; export JSON.",true);}};
  const put=(o,k,v)=>{o[k]=v;save();};
  const btn=(text,onclick,disabled=false)=>el("button",{type:"button",class:"btn btn-sm",text,onclick,disabled});
  const field=(text,node)=>el("label",{class:"seq-field"},el("span",{text}),node);
  function inp(v,set,type="text",attrs={}){const n=el("input",{type,...attrs});n.value=v??"";n.addEventListener("change",()=>set(type==="number"?(n.value===""?NaN:Number(n.value)):n.value));return n;}
  function area(v,set,rows=3){const n=el("textarea",{rows});n.value=v||"";n.addEventListener("input",()=>set(n.value));return n;}
  function select(k,values,redraw=false){const n=el("select",{},values.map(x=>el("option",{value:x,text:x})));n.value=p[k];n.addEventListener("change",()=>{const oldRef=refMode(p,L);p[k]=n.value;if(redraw&&L){if(k==="checkpoint"&&oldRef!==refMode(p,L))p.mode=refMode(p,L)?"reference":"pairwise";modelSettings(p,L);}save();if(redraw)draw();});return n;}
  const setting=(label,k,type="text",attrs={})=>field(label,inp(p[k],v=>put(p,k,v),type,attrs));
  const thumb=a=>"/api/thumb?path="+encodeURIComponent(a.path)+"&t="+encodeURIComponent(TOKEN);
  function lock(on,kind){busy=on;$("seqEditor").disabled=on;$("seqCancel").hidden=!on||kind!=="caption";}
  function timing(){const s=suggest(p);$("seqUseTimes").disabled=!s||busy;$("seqTimeNote").textContent=s?"Every keystone has ordered, plausible timestamps and claimed evidence. Review before applying.":"Manual timing. Timestamp suggestions require complete, ordered dates and times with visible evidence for every keystone.";}
  function draw(){
    $("seqTokens").value=p.captionTokens;
    for(const [id,k] of [["seqName","name"],["seqFrames","frames"],["seqMode","mode"],["seqGlobal","global"],["seqOverride","override"],["seqAnchorInstruction","anchorInstruction"],["seqMotionInstruction","motionInstruction"],["seqGlobalInstruction","globalInstruction"]])$(id).value=p[k];
    const modes=choices(p,L); $("seqMode").replaceChildren(...modes.map(([value,text])=>el("option",{value,text}))); $("seqMode").value=p.mode;
    const strategyDescriptions={pairwise:"Generate each neighboring interval with both endpoints conditioned. Optional final assembly.",forward:"Generate forward from each starting photo; later photos are comparison only.",reference:"Use untimed appearance references plus text; keystone times do not constrain the render.",window:"Render all timed anchors together in a model-native window; text shares one embedding.",continuation:"Generate consecutive native pieces with timed prompts; short intervals may be skipped."};
    $("seqModeChoices").replaceChildren(...modes.map(([value,label])=>el("button",{
      type:"button",class:"seq-strategy"+(p.mode===value?" selected":""),"aria-pressed":String(p.mode===value),
      disabled:busy,onclick:()=>{p.mode=value;save();draw();}
    },el("strong",{text:label}),el("span",{class:"seq-note",text:strategyDescriptions[value]}))));
    syncOverride();$("seqCompose").disabled=!modes.length||independent(p.mode);$("seqOverride").disabled=!modes.length||independent(p.mode);
    $("seqMode").disabled=!modes.length;$("seqRender").disabled=!modes.length;
    const pairwise=p.mode==="pairwise"&&!!modes.length;
    $("seqAssemblyOpts").hidden=!pairwise;
    $("seqAssembleFinal").checked=!!p.assembleFinal;
    $("seqAssemblyAudio").value=p.assemblyAudio;
    $("seqAssembleFinal").disabled=!pairwise;
    $("seqAssemblyAudio").disabled=!pairwise||!p.assembleFinal;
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
    const grid=L&&L.clip, native=grid?Math.max(nativeMin(grid),ceil(p.frames,grid)):null;
    $("seqRangeNote").textContent=!grid?"No compatible video renderer for the selected app model. Your project is unchanged.":
      (independent(p.mode)?"Each transition snaps independently to the native "+grid.step+"n + "+grid.offset+" frame grid.":
      "Requested "+p.frames+" frames · native window "+native+" frames"+(native>p.frames?" (extra tail frames are unconstrained).":".")+
      (native>grid.max?" Above this adapter’s declared "+grid.max+"-frame range; memory and quality unverified.":""));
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
        c.append(field("Frame",inp(a.frame,change,"number",{min:0,max:p.frames-1})),el("span",{class:"seq-note",text:(a.frame/g().fps).toFixed(3)+" s playback"}));
      }
      const details=el("details",{},el("summary",{text:a.caption?"Observed caption & metadata":"Add caption & metadata"}),field("Caption",area(a.caption,v=>put(a,"caption",v))));
      // Preserve each keyframe caption disclosure through redraw and reload.
      details.open=!!a.captionOpen;
      details.addEventListener("toggle",()=>{if(a.captionOpen!==details.open){a.captionOpen=details.open;save();}});
      if(!ref)details.append(field("Capture time",inp(a.time,v=>{put(a,"time",v);timing();})),field("Visible timestamp evidence",inp(a.evidence,v=>{put(a,"evidence",v);timing();})));
      if(a.raw)details.append(el("details",{},el("summary",{text:"Raw caption response"}),el("pre",{text:a.raw})));
      c.append(details);
      return c;
    }
    $("seqAnchors").replaceChildren(...p.anchors.map((a,i)=>card(a,i,false)));$("seqRefs").replaceChildren(...p.refs.map((a,i)=>card(a,i,true)));
    const gaps=pairs(p);
    if(!gaps.some(x=>x.id===selectedGap))selectedGap=gaps[0]?.id||"";
    const track=$("seqTransitionTrack");track.replaceChildren();
    for(const [i,t] of gaps.entries()){
      const button=el("button",{type:"button",class:"seq-transition"+(selectedGap===t.id?" selected":""),title:t.a.name+" → "+t.b.name,
        "aria-label":"Transition "+(i+1)+" to "+(i+2),"aria-pressed":String(selectedGap===t.id),text:(i+1)+" → "+(i+2)+(t.prompt?" ✓":"")});
      button.style.left=(100*t.a.frame/(p.frames-1))+"%";
      button.style.width=(100*(t.b.frame-t.a.frame)/(p.frames-1))+"%";
      button.addEventListener("click",()=>{selectedGap=t.id;draw();});
      track.append(button);
    }
    const t=gaps.find(x=>x.id===selectedGap), i=gaps.indexOf(t);
    if(!t)$("seqGaps").replaceChildren(el("p",{class:"seq-note",text:"Add two keystones to describe the motion between them."}));
    else{
      const {a,b,id,prompt}=t, count=b.frame-a.frame+1, native=grid?nativePair(count,grid):null;
      const labels=el("div",{class:"seq-actions"},
        btn("←",()=>{selectedGap=gaps[i-1].id;draw();},i===0),
        el("strong",{text:"Transition "+(i+1)+" → "+(i+2)+": "+a.name+" → "+b.name}),
        btn("→",()=>{selectedGap=gaps[i+1].id;draw();},i===gaps.length-1));
      $("seqGaps").replaceChildren(el("article",{class:"seq-card seq-motion"},labels,
        el("span",{class:"seq-note",text:((b.frame-a.frame)/CLOCK.fps).toFixed(3)+" s between keystones · "+count+" requested inclusive frames"+(native!==null&&independent(p.mode)?" · "+native+" native frames":"")}),
        field("Inferred motion prompt",area(prompt,v=>{p.prompts[id]=v;save();},4)),
        el("div",{class:"seq-actions"},btn("Infer motion",()=>caption([{kind:"transition",a,b,id}])),
          btn("Queue this transition",()=>submit(id),!modes.length||!independent(p.mode)))));
    }
    timing();$("seqRecover").disabled=!p.pending||busy;
    $("seqModelNote").textContent=L?L.name+" · native Studio renderer":"Select a video model to render. Captions and timeline editing remain available.";
    if(L&&modes.length){
      const sound=el("input",{type:"checkbox"});sound.checked=!!p.sound;sound.addEventListener("change",()=>put(p,"sound",sound.checked));
      const speed=el("input",{type:"range",min:0,max:1.5,step:.05,value:p.turbo});
      speed.value=p.turbo;speed.disabled=L.speed_available===false;
      speed.addEventListener("change",()=>{const next=Number(speed.value),was=p.turbo>0;put(p,"turbo",next);if(was!==(next>0))put(p,"steps",next>0?(L.steps||p.steps):(L.base_steps||p.steps));draw();});
      const dimensions=k=>{const edge=L.clip.edge_multiple||32, values=[...new Set([...L.dims.filter(v=>Number(v)%edge===0),String(p[k])])], n=el("select",{},values.map(v=>el("option",{value:v,text:v+" px"})));
        n.value=String(p[k]);n.addEventListener("change",()=>{p.canvasManual=true;put(p,k,Number(n.value));});return n;};
      const ratioBtn=btn("Match first keystone aspect",()=>{
        if(!p.anchors.length){say("Add a keystone before matching aspect.",true);return;}
        if(typeof Image!=="function"){say("Image dimensions unavailable in this browser.",true);return;}
        const img=new Image();img.onload=()=>{
          const chosen=fitCanvas(img.naturalWidth/img.naturalHeight,L,p);
          if(!chosen){say("No supported canvas sizes advertised by this model.",true);return;}
          Object.assign(p,chosen,{canvasManual:true});save();draw();say("Canvas set to "+chosen.width+" × "+chosen.height+".");
        };
        img.onerror=()=>say("Cannot inspect the first keystone image.",true);
        img.src=thumb(p.anchors[0]);
      },!p.anchors.length);
      const lora=el("span",{class:"seq-actions"},el("span",{class:"seq-note",text:p.lora||"Base model (no LoRA)"}),
        btn("Choose…",()=>pick(p.lora||loraStart(),false,path=>{put(p,"lora",path);draw();})),
        btn("Clear",()=>{put(p,"lora","");draw();},!p.lora));
      $("seqSettings").replaceChildren(
        ...(L.models.length?[field("Checkpoint",select("checkpoint",L.models,true))]:[]),
        ...(L.bases.length?[field("Base",select("base",L.bases))]:[]),
        field("Width",dimensions("width")),field("Height",dimensions("height")),
        field("Source aspect",ratioBtn),
        setting("Steps","steps","number",{min:1,max:maxSteps(L)}),
        ...(L.speed_label?[field(L.speed_label+" LoRA · "+(L.speed_available===false?"not configured":Number(p.turbo).toFixed(2)),speed)]:[]),
        setting("Seed (0 = random)","seed","number",{min:0}),field("Primary LoRA",lora),
        setting("LoRA strength","scale","number",{min:0,max:2,step:.05}),
        ...(p.mode==="continuation"?[setting("Continuation piece frames","piece","number",{min:56,step:L.clip.step})]:[]),
        ...(L.sound?[field("Sound",sound)]:[]),
        ...(cfgFor(p,L)>1?[field("Negative prompt",area(p.negative,v=>put(p,"negative",v),2))]:[]),
        el("p",{class:"seq-note",text:"Native sampling regime: CFG "+(cfgFor(p,L)??"model default")+
          (L.speed_available===false?" · speed adapter not configured; use base-model steps ("+L.base_steps+").":"")}));
      const descriptions={pairwise:"Independent endpoint-conditioned clips, not assembled or retimed.",forward:"Each transition starts at its first photo. The next photo is analysis/comparison only, not an endpoint constraint.",reference:"Reference images and motion text only; neither timed keystone is a frame constraint.",window:"One shared text embedding. Timed descriptions are textual, not frame-scoped attention.",continuation:"Timed prompts selected per native piece midpoint; short transitions may be skipped."};
      $("seqModeHelp").textContent=descriptions[p.mode]+(refMode(p,L)&&p.mode!=="reference"?" Mixed reference/temporal conditioning is experimental; GPU validation required.":"");
      $("seqRefHelp").textContent=refMode(p,L)?"Reference checkpoint: one or two untimed appearance images enter native conditioning.":"Appearance references are analysis-only for this model/checkpoint; they are not submitted to inference.";
    }else{
      $("seqSettings").replaceChildren();$("seqModeHelp").textContent="Choose a supported video model to see its native controls.";
      $("seqRefHelp").textContent="Untimed appearance references remain available for analysis.";
    }
    // The native planner is also the preflight gate; no GPU call is required.
    let warning="";
    try{plan(p,L);}catch(e){warning=e.message;}
    const complete=p.anchors.filter(a=>String(a.caption||"").trim()).length;
    const total=p.anchors.length, gapSummary=pairs(p);
    $("seqReadiness").textContent=(warning?"Not ready: "+warning:"Ready to queue. ")+
      " Captions "+complete+"/"+total+", transitions "+gapSummary.filter(x=>x.prompt.trim()).length+"/"+gapSummary.length+
      (p.global.trim()?"; global continuity recorded.":"; global continuity missing.");
    $("seqReadiness").classList.toggle("bad",!!warning);
    $("seqRender").disabled=!!warning;
    drawJobs();
  }
  async function upload(files,ref){
    if(busy)return;lock(true,"upload");let count=0;const failures=[];meter("seqTaskProgress",0,1,true);
    try{for(const f of files){try{if(!EXT.test(f.name))throw Error("Unsupported image.");
      const r=await uploadResumable({single:1,name:uid()+"-"+tidyName(f.name)},f,sent=>{meter("seqTaskProgress",sent,f.size,true);say("Uploading "+f.name+" "+Math.round(sent/Math.max(1,f.size)*100)+"%");});
      if(!r.ok||!r.data.path)throw Error(r.data.error||"No upload path.");
      const a={id:uid(),name:f.name,path:r.data.path,caption:"",time:"",evidence:""};
      if(ref)p.refs.push(a);else{a.frame=p.anchors.length?p.anchors.at(-1).frame+21:0;p.frames=Math.max(p.frames,a.frame+1);p.anchors.push(a);}
      // First keystone defaults to the closest native canvas aspect, where the
      // browser can inspect the local source. Later uploads never undo manual edits.
      if(!ref&&p.anchors.length===1&&L&&!p.canvasManual&&typeof createImageBitmap==="function"){
        try{
          const bitmap=await createImageBitmap(f);
          const target=fitCanvas(bitmap.width/bitmap.height,L,p);
          bitmap.close?.();
          if(target)Object.assign(p,target);
        }catch(_){/* Preserve existing canvas and allow manual Match aspect. */}
      }
      count++;save();draw();
    }catch(e){failures.push(f.name+": "+e.message);}}say(count+" uploaded. "+failures.join("; "),!!failures.length);}
    finally{lock(false);meter("seqTaskProgress",0,1,false);draw();}
  }
  async function wait(id){for(;;){const r=await api("/api/captions/sequence?id="+encodeURIComponent(id));if(r.status==="done")return r.text;
    if(!["loading","running"].includes(r.status)){const e=Error(r.error||"Caption "+r.status+".");e.terminal=true;e.status=r.status;throw e;}
    say("Qwen3-VL "+r.status+"…");await new Promise(r=>setTimeout(r,1000));}}
  function body(t){
    if(t.kind==="anchor")return {paths:[t.a.path],instruction:p.anchorInstruction,max_tokens:p.captionTokens};
    if(t.kind==="ref")return {paths:[t.a.path],instruction:"Describe this appearance reference only. Do not infer capture time.",max_tokens:p.captionTokens};
    if(t.kind==="global")return {paths:t.anchors.map(a=>a.path),instruction:p.globalInstruction,max_tokens:p.captionTokens};
    const refs=p.refs.slice(0,6),instruction=join(p.motionInstruction,"Interval: "+((t.b.frame-t.a.frame)/g().fps).toFixed(3)+" seconds.","Continuity: "+p.global,
        "Start: "+(t.a.caption||""),"End: "+(t.b.caption||""),...p.refs.map((r,i)=>"Reference "+(i+1)+(i<6?" (image supplied)":" (caption only)")+": "+(r.caption||"")));
    if(instruction.length>12000)throw Error("Transition instruction is "+instruction.length+" characters; 12000 max. Shorten it or edit the advanced caption instructions. Nothing was submitted.");
    return {paths:[t.a.path,t.b.path,...refs.map(x=>x.path)],max_tokens:p.captionTokens,instruction};
  }
  function apply(t,text){const a=[...p.anchors,...p.refs].find(x=>x.id===t.anchor);if(t.kind==="anchor"&&a)Object.assign(a,parse(text));
    else if(t.kind==="ref"&&a)a.caption=text;else if(t.kind==="global")p.global=t.append?join(p.global,text):text;else if(t.kind==="transition")p.prompts[t.transition]=text;}
  async function cancelCurrent(id){
    try{const r=await api("/api/captions/sequence/cancel",{id});say(r.ok?"Stopping caption.":(r.reason||"Caption no longer active."));}
    catch(e){say(e.message,true);}
  }
  async function caption(tasks){
    if(busy)return;
    if(!tasks.length){say("Analysis already complete. Existing captions, transition prompts and manual edits were retained.");return;}
    if(p.pending){await recover();if(p.pending)return;}
    lock(true,"caption");cancelled=false;let completed=0, completedGlobals=0, failureReason="";
    const totalGlobals=tasks.filter(t=>t.kind==="global").length, previousGlobal=p.global;
    if(totalGlobals){p.globalRecoveryOriginal=previousGlobal;save();}
    meter("seqTaskProgress",0,tasks.length,true);
    try{
      const st=await api("/api/studio/status"),q=await api("/api/studio/queue");
      if(st.state!=="idle"&&!st.rendering&&!st.worker_busy&&!q.job&&(!q.left||q.paused)){
        if(!confirm("Unload Studio for captioning? Save any unsaved preview first."))return;await api("/api/studio/reset",{});}
      for(const [i,t] of tasks.entries()){if(cancelled)break;say("Caption "+(i+1)+"/"+tasks.length);
        const r=await api("/api/captions/sequence",body(t));if(!r.id)throw Error(r.error||"Caption not accepted.");
        captionID=r.id;p.pending={id:r.id,kind:t.kind,anchor:t.a&&t.a.id,transition:t.id,append:!!t.append};save();
        if(cancelled)await cancelCurrent(r.id); // cancel requested while the POST was in flight
        apply(p.pending,await wait(r.id));if(t.kind==="global")completedGlobals++;
        delete p.pending;captionID="";completed++;meter("seqTaskProgress",completed,tasks.length,true);save();draw();
      }say(cancelled?"Caption batch stopped.":"Caption batch finished.");
    }catch(e){failureReason=e.message;if(e.terminal){delete p.pending;save();}if(cancelled&&e.status==="stopped")say("Caption batch stopped.");else say(e.message,true);}finally{
      if(totalGlobals){
        // A cancelled/interrupted multi-request refresh is never allowed to
        // replace the user's prior continuity with half a generated answer.
        if(completedGlobals<totalGlobals){
          p.global=previousGlobal;
          if(!p.pending||p.pending.kind!=="global")delete p.globalRecoveryOriginal;
          if(completedGlobals>0) say("Continuity refresh incomplete"+(failureReason?": "+failureReason:cancelled?": cancelled":"")+"; previous continuity restored. Retry to regenerate every batch.",true);
        }else delete p.globalRecoveryOriginal;
        save();
      }
      captionID="";lock(false);if(cancelled||completed<tasks.length)meter("seqTaskProgress",0,1,false);draw();
    }
  }
  async function recover(){if(busy||!p.pending)return;const t=p.pending;cancelled=false;lock(true,"caption");captionID=t.id;
    try{
      const response=await wait(t.id);
      if(t.kind==="global"&&Object.hasOwn(p,"globalRecoveryOriginal")){
        p.global=p.globalRecoveryOriginal;delete p.globalRecoveryOriginal;
        say("Recovered the interrupted request. Previous continuity retained because later batches were not completed; refresh again.",true);
      }else apply(t,response);
      delete p.pending;if(t.kind!=="global")say("Recovered caption.");
    }catch(e){if(e.terminal)delete p.pending;if(cancelled&&e.status==="stopped")say("Caption batch stopped.");else say(e.message,true);}finally{captionID="";save();lock(false);draw();}}
  // Adjacent requests overlap one anchor without exceeding eight images.
  function globalTasks(){const tasks=[];for(let i=0;i<p.anchors.length;i+=7)
    tasks.push({kind:"global",anchors:p.anchors.slice(i?i-1:i,i+7),append:i>0});
    return tasks;
  }
  function allTasks(force=false){const tasks=p.anchors.filter(a=>force||!String(a.caption||"").trim()).map(a=>({kind:"anchor",a}))
      .concat(p.refs.filter(a=>force||!String(a.caption||"").trim()).map(a=>({kind:"ref",a})));
    if(force||!p.global.trim())tasks.push(...globalTasks());
    return tasks.concat(pairs(p).filter(t=>force||!t.prompt.trim()).map(t=>({kind:"transition",...t})));
  }
  async function submit(only){
    if(busy)return;lock(true,"render");try{if(!L||L.key!==S.family||($("seqFamily").value&&$("seqFamily").value!==S.family))throw Error("Wait for the selected model layout.");const jobs=plan(p,L,only),q=await api("/api/studio/queue"),runId=uid();
      if(q.paused&&!confirm("Studio queue is paused. Add without resuming?"))return;
      const snapshot={...p,jobs:[],appFamily:S.family};
      const autoAssemble=!only&&p.mode==="pairwise"&&jobs.length>=2&&p.assembleFinal;
      for(const [index,j] of jobs.entries()){const r=await api("/api/studio/queue/add",{load:j.load,render:j.render,label:"Sequence: "+j.label,model:j.model,lora:p.lora.split(/[\\/]/).pop(),context:{project_id:p.id,project_name:p.name,run_id:runId,strategy:p.mode,segment:j.label,segment_index:String(index),segment_count:String(jobs.length),...(autoAssemble?{auto_assemble:"1",assembly_audio:p.assemblyAudio}:{})},...(index===0?{snapshot}:{})});
        if(!r.id)throw Error(r.error||"Queue did not return an ID.");
        p.jobs.push({id:r.id,runId,label:j.label,indices:j.indices,frames:j.frames,requested:j.requested,seed:j.seed,status:"waiting",paths:[],request:j});save();drawJobs();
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
    const comparison=request.comparison;
    if(!guides.length&&!comparison)return null;
    return el("div",{class:"seq-guide-strip"},el("span",{class:"seq-note",text:"Inspect conditioned guides and unconditioned comparison targets"}),el("div",{class:"seq-actions"},
      ...guides.map((a,i)=>el("button",{type:"button",class:"btn btn-sm seq-guide",title:a.name||a.path,"aria-label":"Inspect guide "+(i+1)+" at frame "+a.frame_index,
        onclick:()=>inspectGuide(video,a.frame_index,fps)},el("img",{src:thumb(a),alt:a.name||"Source keystone "+(i+1),loading:"lazy"}),el("span",{text:"Guide · frame "+a.frame_index+" · "+(a.frame_index/fps).toFixed(3)+" s"}))),
      ...(comparison?[el("button",{type:"button",class:"btn btn-sm seq-guide",title:comparison.name,"aria-label":"Inspect unconditioned comparison target",
        onclick:()=>inspectGuide(video,comparison.frame_index,fps)},el("img",{src:thumb(comparison),alt:comparison.name,loading:"lazy"}),el("span",{text:"Comparison only · not conditioned"}))]:[])));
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
      c=el("article",{class:"seq-card"},el("strong",{text:j.label+" · "+(j.request?.model||"H3")+" · "+j.status}),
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
      let primaryVideo=null;
      for(const path of j.paths){const href="/api/studio/output?path="+encodeURIComponent(path)+"&t="+encodeURIComponent(TOKEN);
        if(/\.mp4$/i.test(path)){const video=el("video",{controls:true,preload:"metadata",src:href});c.append(video);if(!primaryVideo)primaryVideo=video;}c.append(el("a",{href,target:"_blank",rel:"noopener",text:path.split(/[\\/]/).pop()}));}
      // One conditioned guide set per job, even with baseline and tweaked outputs.
      if(primaryVideo){const strip=guideStrip(j,primaryVideo);if(strip)c.append(strip);}
      if(j.status==="waiting")c.append(btn("Remove job",async()=>{try{await api("/api/studio/queue/remove",{id:j.id});j.status="removed";save();poll();}catch(e){say(e.message,true);}}));
      c.append(el("details",{},el("summary",{text:"Exact render request"}),el("pre",{text:JSON.stringify(j.request,null,2)})));
      c.dataset.jobId=j.id;c.dataset.stamp=sig;
      if(previous)box.replaceChild(c,previous);
      }
      if(box.children[i]!==c)box.insertBefore(c,box.children[i]||null);
    }
    for(const n of old.values())box.removeChild(n);
    box.dataset.stamp=stamp;
    // Always-visible lightweight activity, without an autoplaying wall of video players.
    const recent=$("seqRecentJobs");
    if(recent){
      recent.replaceChildren(...ordered.slice(0,5).map(j=>el("div",{class:"side-queue-row"},
        el("strong",{text:j.label+" · "+j.status}),
        el("span",{class:"seq-note",text:(j.request?.mode||"render")+" · "+(j.paths||[]).length+" saved artifact(s)"}))),
        ...(ordered.length>5?[el("p",{class:"seq-note",text:"+"+(ordered.length-5)+" more; open Runs & outputs to browse history."})]:[]));
      if(!ordered.length)recent.replaceChildren(el("p",{class:"seq-note",text:"No render jobs submitted from this project yet."}));
    }
  }
  async function poll(){
    clearTimeout(timer);const epoch=++pollEpoch,current=p;if(!$("tab-sequence").classList.contains("active"))return;
    const stale=()=>epoch!==pollEpoch||current!==p||!$("tab-sequence").classList.contains("active");
    try{const q=await api("/api/studio/queue");if(stale())return;let changed=false;
      for(const j of p.jobs){const live=q.items.find(x=>x.id===j.id);
        if(live){const v={status:live.status,paths:live.paths||[],error:live.error||"",metrics:live.metrics||null};if(j.status!==v.status||j.error!==v.error||JSON.stringify(j.paths)!==JSON.stringify(v.paths)||JSON.stringify(j.metrics)!==JSON.stringify(v.metrics)){Object.assign(j,v);changed=true;}}
        else if(["waiting","loading","swapping","rendering"].includes(j.status)){
          try{
            const saved=await api("/api/studio/runs?id="+encodeURIComponent(j.id));
            if(stale())return;
            const v=saved.item;
            if(v&&["done","failed"].includes(v.status)){
              Object.assign(j,{status:v.status,paths:v.paths||[],error:v.error||"",metrics:v.metrics||null});
            }else{
              j.status="unavailable";
              j.error=saved.error||"Job missing from queue and render history.";
            }
          }catch(e){j.status="unavailable";j.error=e.message;}
          changed=true;
        }}
      if(changed)save();drawJobs();$("seqQueueStatus").textContent=q.paused?"Paused: "+q.reason:q.waiting||(q.job?"Studio queue active.":"Studio queue idle.");
      const st=await api("/api/studio/status");if(stale())return;
      $("seqDiagnostic").textContent=[st.status||st.state||"",Array.isArray(st.progress)?("Progress "+st.progress.join("/")):"",...(st.log||[])].filter(Boolean).join("\n");
      const active=!!q.job||!!st.rendering||st.state==="loading", steps=Array.isArray(st.progress)?st.progress:[];
      const measured=st.rendering===true&&steps.length>=2&&Number.isFinite(steps[0])&&Number.isFinite(steps[1])&&steps[1]>0;
      meter("seqRenderProgress",measured?steps[0]:NaN,measured?steps[1]:NaN,active);
      $("seqRenderStage").textContent=!active?"":measured
        ?"Studio worker: step "+steps[0]+" / "+steps[1]+" ("+Math.round(100*steps[0]/steps[1])+"%)"
        :(st.state==="loading"?"Loading model; step count unavailable.":"Studio worker active; step count unavailable.");
      $("seqResume").disabled=!q.paused;$("seqPause").disabled=q.paused||!q.left;
    }catch(e){if(stale())return;$("seqQueueStatus").textContent=e.message;}
    if(!stale())timer=setTimeout(poll,1500);
  }
  async function open(){
    if(!wired)wire();
    const epoch=++layoutEpoch, family=S.family;
    L=null;draw();
    try{
      const layout=await api("/api/studio/layout?family="+encodeURIComponent(family));
      if(epoch!==layoutEpoch||family!==S.family)return;
      if(layout.key===family&&layout.kind==="video"&&layout.video?.clip){
        L={...layout.video,key:layout.key,name:layout.name,cfg_fast:layout.cfg_fast,cfg_full:layout.cfg_full,
          negative_default:layout.negative_default,default_strength:layout.default_strength};
        modelSettings(p,L);
      }
      save();draw();poll();if(p.pending)recover();
    }catch(e){if(epoch===layoutEpoch)say(e.message,true);}
  }
  function wire(){
    if(wired||!$("seqEditor"))return;wired=true;
    try{
      const raw=localStorage.getItem(KEY);if(raw)p=validate({...fresh(),...JSON.parse(raw)});
      if(Object.hasOwn(p,"globalRecoveryOriginal")&&!p.pending){
        p.global=p.globalRecoveryOriginal;delete p.globalRecoveryOriginal;save();
      }
    }catch(e){say("Cannot restore project: "+e.message,true);}
    const on=(id,evt,fn)=>$(id).addEventListener(evt,fn);
    for(const [id,k] of [["seqName","name"],["seqGlobal","global"],["seqAnchorInstruction","anchorInstruction"],["seqMotionInstruction","motionInstruction"],["seqGlobalInstruction","globalInstruction"]])
      on(id,"input",()=>put(p,k,$(id).value));
    on("seqTokens","change",()=>{const n=Number($("seqTokens").value);
      if(!Number.isSafeInteger(n)||n<64||n>2048){say("Caption output tokens must be 64 to 2048.",true);draw();return;}
      put(p,"captionTokens",n);
    });
    on("seqOverride","input",()=>{p.overrideAuto=false;put(p,"override",$("seqOverride").value);});
    on("seqFrames","change",()=>{const n=Number($("seqFrames").value);if(!Number.isSafeInteger(n)||n<2||n>100000||p.anchors.some(a=>a.frame>=n)){say("Enter a project length containing every anchor.",true);draw();return;}p.frames=n;save();draw();});
    on("seqMode","change",()=>{put(p,"mode",$("seqMode").value);draw();});
    on("seqAssembleFinal","change",()=>{put(p,"assembleFinal",$("seqAssembleFinal").checked);draw();});
    on("seqAssemblyAudio","change",()=>put(p,"assemblyAudio",$("seqAssemblyAudio").value));
    on("seqShorter","click",()=>{if(p.frames>2&&!p.anchors.some(a=>a.frame>=p.frames-1)){p.frames--;save();draw();}});
    on("seqLonger","click",()=>{if(p.frames<100000){p.frames++;save();draw();}});
    for(const [id,drop,ref] of [["seqAddAnchors","seqAnchorDrop",false],["seqAddRefs","seqRefDrop",true]]){
      on(id,"change",e=>{const f=[...e.target.files];e.target.value="";upload(f,ref);});on(drop,"dragover",e=>{if(e.dataTransfer.types.includes("Files"))e.preventDefault();});
      on(drop,"drop",e=>{if(e.dataTransfer.files.length){e.preventDefault();upload([...e.dataTransfer.files],ref);}});
    }
    on("seqRecover","click",()=>recover());
    on("seqCaptionAll","click",()=>caption(allTasks()));
    on("seqReanalyzeAll","click",()=>{if(confirm("Replace existing captions, global continuity and transition prompts? This includes manual edits."))caption(allTasks(true));});
    on("seqGlobalOnly","click",()=>caption(globalTasks()));
    on("seqCaptionAnchors","click",()=>caption(p.anchors.map(a=>({kind:"anchor",a}))));
    on("seqInferAll","click",()=>caption(pairs(p).map(t=>({kind:"transition",...t}))));
    on("seqCancel","click",async()=>{cancelled=true;say("Cancellation requested.");if(captionID)await cancelCurrent(captionID);});
    on("seqUseTimes","click",()=>{const f=suggest(p);if(f&&confirm("Apply reviewed timestamps as relative spacing within current endpoint frames?")){p.anchors.forEach((a,i)=>a.frame=f[i]);save();draw();}});
    on("seqCompose","click",()=>{p.overrideAuto=true;save();draw();});on("seqRender","click",()=>submit());
    on("seqNativeStudio","click",()=>showTab("studio"));
    on("seqViewRenders","click",()=>{showTab("outputs");setTimeout(()=>$("studioRunsCard").scrollIntoView({behavior:"smooth",block:"start"}),50);});
    on("seqPause","click",async()=>{try{await api("/api/studio/queue/pause",{reason:"Paused in Sequence Studio."});poll();}catch(e){say(e.message,true);}});
    on("seqResume","click",async()=>{try{await api("/api/studio/queue/resume",{});poll();}catch(e){say(e.message,true);}});
    on("seqExport","click",()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(p,null,2)],{type:"application/json"}));el("a",{href:url,download:"sequence-project.json"}).click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
    on("seqImport","change",async e=>{const f=e.target.files[0];e.target.value="";if(f)try{const x=validate({...fresh(),...JSON.parse(await f.text())});if(confirm("Replace project? Server images and jobs remain.")){p=x;save();open();}}catch(err){say(err.message,true);}});
    on("seqNew","click",()=>{if(confirm("Clear project? Export first if desired. Server files and jobs remain.")){p=fresh();save();open();}});draw();
  }
  async function restore(snapshot){
    const candidate=validate(JSON.parse(JSON.stringify(snapshot)));
    if(!confirm("Restore this saved Sequence project into the editor? This replaces the current browser project; export your current project JSON first if you need it."))return false;
    p=candidate;save();
    if(candidate.appFamily&&candidate.appFamily!==S.family){
      if(S.schema?.order?.includes(candidate.appFamily))await chooseFamily(candidate.appFamily);
      else say("Saved model "+candidate.appFamily+" is no longer installed; select an available model.",true);
    }
    await open();
    return true;
  }
  function modelChanging(){if(wired){++layoutEpoch;L=null;draw();}}
  window.FizgigSequenceStudio=Object.freeze({wire,open,restore,modelChanging,contract:Object.freeze({fresh,pairs,ceil,nearest,move,reorder,validate,timestamp,parse,suggest,compose,compiledPrompt,plan,choices,modelSettings,fitCanvas})});
})();
