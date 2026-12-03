/* Execute the shipped Sequence Studio controller, including real event handlers,
 * against explicit browser and native-API doubles. No GPU or fake production path. */
async function run(source) {
  let checks=0;
  const check=(ok,msg)=>{if(!ok)throw Error(msg);checks++;};
  const eq=(a,b,msg)=>check(JSON.stringify(a)===JSON.stringify(b),msg+": "+JSON.stringify(a)+" != "+JSON.stringify(b));
  const nodes=new Map(), storage=new Map(), calls=[], queued=[], results=new Map(), uploads=[];
  const make=(tag,attrs={},...kids)=>{
    const n={tag,attrs,children:[],handlers:{},style:{},dataset:{},value:"",checked:false,disabled:!!attrs.disabled,
      hidden:!!attrs.hidden,textContent:attrs.text||"",classList:{toggle(){},contains(){return true;}},
      append(...xs){this.children.push(...xs.flat(Infinity).filter(x=>x!=null));},
      replaceChildren(...xs){this.children=[];this.append(...xs);},
      replaceChild(n,old){const i=this.children.indexOf(old);if(i<0)throw Error("Missing child");this.children[i]=n;return old;},
      insertBefore(n,before){const i=this.children.indexOf(n);if(i>=0)this.children.splice(i,1);const at=before===null?this.children.length:this.children.indexOf(before);if(at<0)throw Error("Missing insert target");this.children.splice(at,0,n);},
      removeChild(n){const i=this.children.indexOf(n);if(i<0)throw Error("Missing removal target");this.children.splice(i,1);},
      addEventListener(k,fn){(this.handlers[k]||=[]).push(fn);},
      removeAttribute(k){delete this.attrs[k];this.indeterminate=true;},
      removeEventListener(k,fn){this.handlers[k]=(this.handlers[k]||[]).filter(f=>f!==fn);},
      setPointerCapture(){},getBoundingClientRect(){return {left:0,width:123};},
      readyState:1,duration:22/24,currentTime:0,paused:false,pause(){this.paused=true;},
      async fire(k,e={}){for(const fn of [...(this.handlers[k]||[])])await fn({...e,target:e.target||this});},
      click(){return this.fire("click");}};
    for(const [k,v] of Object.entries(attrs))if(k.startsWith("on"))n.addEventListener(k.slice(2),v);
    n.append(...kids);return n;
  };
  const $=id=>{if(!nodes.has(id))nodes.set(id,make("div",{id}));return nodes.get(id);};
  const localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v)};
  const project=()=>JSON.parse(storage.get("fizgig_sequence_v1"));
  const layout={key:"minimax",name:"MiniMax H3",clip:{offset:5,step:17,fps:24,max:124,edge_multiple:32},models:["FL","REF"],bases:["Auto"],references:{FL:false,REF:true},sound:false,frame_slots:["first","last"],indexed_guides:true,pieces:124,size:["640","768"],dims:["640","768"],steps:6,base_steps:20,speed_strength:.75,speed_label:"Turbo",speed_available:true,cfg_fast:1,cfg_full:1};
  const vimoo={key:"vimoo",name:"Vimoo 1.0 Lite",clip:{offset:1,step:4,fps:24,max:241,edge_multiple:32},models:[],bases:[],references:{},sound:false,frame_slots:["first"],indexed_guides:false,pieces:0,size:["832","480"],dims:["480","832"],steps:12,base_steps:50,speed_strength:1,speed_label:"Distilled",speed_available:true,cfg_fast:1,cfg_full:4,negative_default:"blurry"};
  const S={family:"minimax"};
  let failPoll=false, rejectSecondGlobal=false, serial=0, holdCaption=false, releaseCaption=null, workerProgress=null;
  const cancelledCaptions=new Set();
  const q=()=>({items:queued.map(j=>({...j})),paused:false,reason:"",waiting:"",left:queued.filter(j=>j.status==="waiting").length,job:""});
  async function api(path,body) {
    calls.push({path,body});
    if(path.startsWith("/api/studio/layout?family=")){const v=path.endsWith("minimax")?layout:path.endsWith("vimoo")?vimoo:null;return v?{key:v.key,name:v.name,kind:"video",video:v,cfg_fast:v.cfg_fast,cfg_full:v.cfg_full,negative_default:v.negative_default}:{kind:"stills"};}
    if(path==="/api/studio/status")return workerProgress?{state:"ready",rendering:true,status:"Rendering",progress:workerProgress,log:[]}:{state:"idle",status:"Models unloaded",log:[]};
    if(path==="/api/studio/queue")return q();
    if(path.startsWith("/api/studio/runs?id="))return {item:null,error:"No archived item in test fixture."};
    if(path==="/api/captions/sequence") {
      check(body.paths.length>=1&&body.paths.length<=8,"Caption POST respects native 8-image limit");
      if(rejectSecondGlobal&&body.paths[0]==="/uploads/extra2.png"){rejectSecondGlobal=false;throw Error("simulated second-batch failure");}
      const id="caption"+(++serial);
      const a=body.paths[0].split("/").pop();
      let text;
      if(body.instruction.includes('"capture_time"')){
        const minute=Number(a.match(/anchor(\d)/)[1])*2;
        text=JSON.stringify({caption:"Observed "+a,capture_time:"2024-02-29T10:"+String(minute).padStart(2,"0")+":00",timestamp_evidence:"2024/02/29 10:"+String(minute).padStart(2,"0")});
      }else if(body.paths.length===1)text="Reference appearance";
      else if(body.instruction.includes("First two images"))text="Motion "+a+" to "+body.paths[1].split("/").pop();
      else text="Consistent scene";
      results.set(id,text);if(holdCaption){holdCaption=false;await new Promise(resolve=>releaseCaption=resolve);}return {id};
    }
    if(path==="/api/captions/sequence/cancel"){cancelledCaptions.add(body.id);return {ok:true};}
    if(path.startsWith("/api/captions/sequence?id=")){
      if(cancelledCaptions.has(path.split("=")[1]))return {status:"stopped"};
      if(failPoll){failPoll=false;throw Error("connection interrupted");}
      return {status:"done",text:results.get(path.split("=")[1])};
    }
    if(path==="/api/studio/queue/add"){
      const id="render"+(++serial);queued.push({id,status:"waiting",paths:[],error:""});return {id,queue:q()};
    }
    if(path==="/api/studio/queue/remove"){const i=queued.findIndex(x=>x.id===body.id);queued.splice(i,1);return q();}
    throw Error("Unexpected API "+path);
  }
  async function uploadResumable(opts,file,progress){
    check(opts.single===1,"Use existing single-file upload");
    uploads.push({opts,file});progress(file.size);return {ok:true,data:{path:"/uploads/"+file.name}};
  }
  const win={};let nativeTab="";
  const timer=(fn,ms)=>{if(ms===1000)Promise.resolve().then(fn);return 1;};
  new Function("window","$","el","api","uploadResumable","tidyName","TOKEN","localStorage","confirm","setTimeout","clearTimeout","showTab","S",source)
    (win,$,make,api,uploadResumable,s=>s,"test",localStorage,()=>true,timer,()=>{},tab=>nativeTab=tab,S);
  const ui=win.FizgigSequenceStudio,C=ui.contract;
  ui.wire();await ui.open();
  check($("seqOverride").disabled&&$("seqCompose").disabled,"Pairwise ignores the window override");
  const idle=async()=>{for(let i=0;i<500;i++){await Promise.resolve();if(!$("seqEditor").disabled)return;}throw Error("UI did not settle");};
  const files=[0,1,2,3].map(i=>({name:"anchor"+i+".png",size:100}));
  await $("seqAnchorDrop").fire("drop",{dataTransfer:{files},preventDefault(){}});await idle();
  eq(project().anchors.map(x=>x.name),files.map(x=>x.name),"Dropped order preserved");
  await $("seqAddRefs").fire("change",{target:{files:[{name:"reference.png",size:100}],value:"x"}});await idle();
  eq(project().refs.length,1,"Reference separate");check(!("frame" in project().refs[0]),"No reference time position");
  eq(uploads.length,5,"Every dropped image uploaded");
  // Caption panels must retain individual disclosure state when another card updates.
  const captionDetails=n=>n.children.find(c=>c.tag==="details");
  const firstCaption=captionDetails($("seqAnchors").children[0]);
  firstCaption.open=true;await firstCaption.fire("toggle");
  check(project().anchors[0].captionOpen===true,"Caption open state persisted per keyframe");
  check(!captionDetails($("seqAnchors").children[1]).open,"Other captions stay closed");
  // Drag the second marker off the latent token boundary.
  const marker=$("seqTimeline").children[1];
  await marker.fire("pointerdown",{button:0,pointerId:1,preventDefault(){}});
  await marker.fire("pointermove",{clientX:22});await marker.fire("pointerup");
  eq(project().anchors[1].frame,22,"Real timeline pointer drag changes anchor");
  // Caption all, then test network interruption and recovery with the same request ID.
  await $("seqCaptionAll").click();await idle();
  let p=project();eq(p.anchors.length,4,"Four captioned anchors");
  check(captionDetails($("seqAnchors").children[0]).open&&!captionDetails($("seqAnchors").children[1]).open,
    "Caption batch completion preserves each card's open or closed state");
  check($("seqTaskProgress").value===$("seqTaskProgress").max&&$("seqTaskProgress").max===9,
    "Caption progress completes at the measured nine tasks");check(p.anchors.every(a=>a.caption&&a.time&&a.evidence),"Capture fields populated");
  eq(p.refs[0].caption,"Reference appearance","Reference caption");check(!p.refs[0].time,"Reference is not timed");
  const trans=calls.filter(x=>x.path==="/api/captions/sequence"&&x.body.instruction.includes("First two images"));
  eq(trans.length,3,"Three independent VLM transition calls");
  eq(trans[0].body.paths,["/uploads/anchor0.png","/uploads/anchor1.png","/uploads/reference.png"],"Ordered pair and appearance reference");
  check(trans[0].body.instruction.includes("Consistent scene")&&trans[0].body.instruction.includes("Observed anchor0.png"),"Global and anchor context supplied");
  check(Object.values(p.prompts).every(x=>x.startsWith("Motion ")), "Transition outputs persisted");
  const captionCalls=calls.filter(x=>x.path==="/api/captions/sequence").length;
  await $("seqCaptionAll").click();await idle();
  eq(calls.filter(x=>x.path==="/api/captions/sequence").length,captionCalls,
    "Analyze sequence skips existing captions, continuity, transitions and manual edits");
  check($("seqStatus").textContent.includes("already complete"),"Repeat analysis gives explicit no-op feedback");
  const previousContinuity=project().global;
  $("seqGlobal").value="very long ".repeat(1600);await $("seqGlobal").fire("input");
  await $("seqInferAll").click();await idle();
  check($("seqStatus").textContent.includes("12000 max"),"Oversized transition instructions reject instead of silently slicing");
  eq(calls.filter(x=>x.path==="/api/captions/sequence").length,captionCalls,
    "Instruction validation sends no truncated prompt to the model");
  $("seqGlobal").value=previousContinuity;await $("seqGlobal").fire("input");
  check(!$("seqUseTimes").disabled,"Timestamp suggestion available after all anchors return evidence");
  await $("seqUseTimes").click();eq(project().anchors.map(a=>a.frame),[0,21,42,63],"Explicit relative capture spacing");
  failPoll=true;await $("seqCaptionAnchors").click();await idle();
  check(!!project().pending,"Network failure retains pending ID");
  await $("seqRecover").click();await idle();check(!project().pending,"Same request recovered");
  holdCaption=true;const batch=$("seqCaptionAnchors").click();for(let i=0;i<30&&!releaseCaption;i++)await Promise.resolve();
  check(!!releaseCaption,"Caption POST is deliberately in flight");await $("seqCancel").click();releaseCaption();await batch;await idle();
  check(cancelledCaptions.size===1&&!project().pending&&$("seqStatus").textContent==="Caption batch stopped.","Cancel during POST cancels returned ID and ends batch");
  // Test planner and the real Queue inference button.
  p=project();const pp=C.pairs(p);
  eq(C.plan(p,layout).map(j=>j.frames),[22,22,22],"Pairwise native lengths");
  check(project().assembleFinal===false,"Automatic final assembly starts as an explicit user opt-in");
  $("seqAssembleFinal").checked=true;await $("seqAssembleFinal").fire("change");
  $("seqAssemblyAudio").value="silent";await $("seqAssemblyAudio").fire("change");
  check(project().assembleFinal&&project().assemblyAudio==="silent","Explicit assembly and sound preferences persist");
  await $("seqRender").click();await idle();
  let payloads=calls.filter(x=>x.path==="/api/studio/queue/add").map(x=>x.body);
  eq(payloads.length,3,"Render button submits each pair");
  check(payloads.every(x=>x.context&&x.context.project_id===project().id&&x.context.run_id===payloads[0].context.run_id),
    "Every pairwise segment is linked to one durable project and attempt");
  check(payloads[0].context.strategy==="pairwise","Exact rendering strategy retained in history context");
  check(payloads.every(x=>x.context.auto_assemble==="1"&&x.context.assembly_audio==="silent"),
    "Opted-in pairwise attempt carries server-side auto-assembly intent on every segment");
  eq(payloads[0].render.extra.keyframes,[{slot:"first",path:"/uploads/anchor0.png"},{slot:"last",path:"/uploads/anchor1.png"}],"Actual pair payload uses native slots");
  check(payloads[0].render.state.prompt.includes("Motion anchor0.png to anchor1.png"),"Pair-specific motion prompt forwarded");
  $("seqMode").value="window";await $("seqMode").fire("change");await $("seqRender").click();await idle();
  payloads=calls.filter(x=>x.path==="/api/studio/queue/add").map(x=>x.body);
  eq(payloads.at(-1).render.extra.keyframes.map(x=>x.frame_index),[0,21,42,63],"Actual four-anchor window payload");
  check(!payloads.at(-1).context.auto_assemble,"Non-pairwise strategy never triggers pairwise auto assembly");
  $("seqMode").value="continuation";await $("seqMode").fire("change");await $("seqCompose").click();
  check(project().override.includes("0.875s:"),"Continuation override uses native timed-prompt syntax");
  await $("seqRender").click();await idle();
  payloads=calls.filter(x=>x.path==="/api/studio/queue/add").map(x=>x.body);
  check(payloads.at(-1).render.extra.video.pieces&&payloads.at(-1).render.state.prompt.includes("0.875s:"),"Continuation payload");
  $("seqMode").value="window";await $("seqMode").fire("change");
  check(project().overrideAuto&&project().override.includes("From 0.000s to 0.875s:"),"Linked preview changes grammar when strategy switches");
  $("seqGlobal").value="Updated continuity";await $("seqGlobal").fire("input");
  check(project().override.includes("Updated continuity"),"Linked preview updates with prompt edits");
  p=project();const automatic=C.plan({...p,mode:"continuation",override:"STALE VALUE"},layout)[0];
  check(automatic.render.state.prompt.startsWith("0s: Updated continuity")&&!automatic.render.state.prompt.includes("STALE VALUE"),"Planner recompiles linked prompts, not stale stored text");
  const injected={...p,mode:"continuation",global:"Scene\n8s: embedded caption text"};
  check(C.compiledPrompt(injected,layout.clip).split("\n").length===3,"VLM line breaks cannot inject continuation directives");
  $("seqOverride").value="A motion.";await $("seqOverride").fire("input");
  check(!project().overrideAuto&&project().override==="A motion.","Editing linked preview makes explicit manual override");
  p=project();const r=C.plan({...p,mode:"window",checkpoint:"REF"},layout)[0];
  check(r.render.state.prompt==="A motion.","Manual override is honored exactly");
  eq(r.render.extra.keyframes.at(-1),{slot:"ref1",path:"/uploads/reference.png"},"Reference role is not a frame index");
  check(C.parse('{"caption":"x","capture_time":"2024-02-30T10:00:00","timestamp_evidence":"clock"}').time==="","Reject impossible date");
  check(C.parse('{"caption":"x","capture_time":"2024-02-29T10:00:00"}').time==="","Reject missing evidence");
  const invalid={...p,anchors:p.anchors.map((a,i)=>i===1?{...a,time:""}:a)};check(C.suggest(invalid)===null,"Missing keystone timestamp disables suggestion");
  C.reorder(p,0,1);eq(p.anchors[0].name,"anchor1.png","Reorder preserves timeline slots");
  eq(p.anchors[0].frame,0,"Reordered anchor occupies prior slot");
  queued[0].status="done";queued[0].paths=["/out/base.mp4","/out/tweaked.mp4"];queued[0].metrics={render_seconds:10.5,peak_allocated_gib:8.25,peak_reserved_gib:9.5};await ui.open();for(let i=0;i<30;i++)await Promise.resolve();
  eq(project().jobs[0].status,"done","Queue status reconciled");
  function walk(n){return [n,...n.children.filter(c=>c&&typeof c==="object"&&c.children).flatMap(walk)];}
  check(walk($("seqJobs")).some(n=>n.tag==="video"&&n.attrs.src.includes("base.mp4")),"Saved clip preview uses native output endpoint");
  eq(project().jobs[0].metrics,queued[0].metrics,"Per-job native metrics persisted");
  check(walk($("seqJobs")).some(n=>n.textContent.includes("Peak allocated 8.25 GiB")),"Job-specific VRAM shown");
  const outputNodes=walk($("seqJobs"));
  eq(outputNodes.filter(n=>n.tag==="video").length,2,"Both distinct render variants are preserved");
  eq(outputNodes.filter(n=>n.attrs.class==="seq-guide-strip").length,1,
    "Conditioning guide strip appears once despite two MP4 outputs");
  const video=outputNodes.find(n=>n.tag==="video");
  const inspect=walk($("seqJobs")).find(n=>n.attrs["aria-label"]==="Inspect guide 2 at frame 21");
  check(!!inspect,"Source guide inspection is rendered for completed result");
  await inspect.click();check(video.paused&&Math.abs(video.currentTime-21.5/24)<1e-8,"Guide control pauses and seeks inside the intended frame");
  queued[1].status="rendering";workerProgress=[3,6];await ui.open();for(let i=0;i<30;i++)await Promise.resolve();
  check($("seqRenderProgress").max===6&&$("seqRenderProgress").value===3&&!$("seqRenderProgress").hidden,
    "Measured Studio worker steps drive determinate Sequence render progress");
  workerProgress=null;
  check(walk($("seqJobs")).includes(video),"Other job status must not replace an existing video node");
  const intent=project(), stable=x=>JSON.stringify([x.frames,x.anchors,x.refs,x.prompts,x.global,x.jobs]);
  const initialJobs=queued.length;
  S.family="vimoo";await ui.open();
  let v=project();
  eq(stable(v),stable(intent),"Switching family preserves timeline, prompts, refs, and jobs");
  eq(v.mode,"forward","Vimoo exposes only forward generation");
  check(!C.choices(v,{...vimoo,first_frame_ready:false}).some(([mode])=>mode==="forward"),"Missing Vimoo SigLIP blocks the forward choice");
  let missingSiglip=false;
  try { C.plan({...v,mode:"forward"},{...vimoo,first_frame_ready:false}); } catch(e) { missingSiglip=/SigLIP/.test(e.message); }
  check(missingSiglip,"Missing Vimoo SigLIP rejects before queueing");
  eq(v.steps,12,"Vimoo uses native distilled defaults");
  eq(v.width,832,"Vimoo uses native canvas defaults");
  eq($("seqTransitionTrack").children.length,3,"All transitions have selectable timeline blocks");
  await $("seqTransitionTrack").children[1].click();
  check($("seqGaps").children.length===1,"Only the selected transition inspector is shown");
  const vf=C.plan({...v,turbo:0,steps:50,negative:"avoid blur",sound:true},vimoo)[0];
  eq(vf.load.family,"vimoo","Queue loads the selected native family");
  eq(vf.render.extra.keyframes,[{slot:"first",path:v.anchors[0].path}],"Vimoo uses native first slot, never indexed guides or fake last frame");
  eq(vf.render.extra.video.frames,21,"Vimoo uses its own 4n + 1 grid");
  eq(vf.render.extra.video.steps,50,"Full-model steps are not truncated to H3 limit");
  eq(vf.render.extra.video.negative,"avoid blur","Negative is forwarded in full CFG regime");
  eq(vf.comparison.path,v.anchors[1].path,"Unconditioned target is recorded separately");
  check(!vf.render.extra.video.sound&&!vf.render.extra.ref_mode&&!vf.render.extra.video.pieces,"Unsupported controls cannot leak into native payload");
  let rejected=false;try{C.plan({...v,mode:"window"},vimoo);}catch(e){rejected=true;}check(rejected,"Vimoo cannot masquerade as multi-anchor reconstruction");
  await $("seqRender").click();await idle();
  eq(queued.length,initialJobs+3,"Real forward render button dispatches native jobs");
  const vp=calls.filter(x=>x.path==="/api/studio/queue/add").at(-1).body;
  eq(vp.model,"Vimoo 1.0 Lite","Queue label reflects actual model");
  eq(vp.render.extra.keyframes.length,1,"Only start image submitted");
  const afterForward=project();
  S.family="klein";await ui.open();
  check($("seqRender").disabled,"Image family disables generation without discarding project");
  eq(stable(project()),stable(afterForward),"Unsupported family preserves project");
  S.family="minimax";await ui.open();
  eq(project().mode,intent.mode,"H3 generation settings restored");
  eq(project().override,intent.override,"H3 prompt override restored");
  eq(project().frames,intent.frames,"No model switch snaps project timing");
  const nativeRef=C.plan({...project(),checkpoint:"REF",mode:"reference"},layout)[0];
  eq(nativeRef.render.extra.keyframes,[{slot:"ref1",path:"/uploads/reference.png"}],"Reference-only strategy uses native untimed slots");
  eq(nativeRef.indices,[],"Reference-only never claims a timeline anchor");
  const offGrid=C.plan({...project(),mode:"window",frames:125,override:"One prompt",overrideAuto:false},layout)[0];
  eq(offGrid.frames,141,"Round up native window without editing project timing");
  eq(offGrid.indices,project().anchors.map(a=>a.frame),"Joint window preserves every requested anchor index");
  await $("seqNativeStudio").click();eq(nativeTab,"studio","Use the native Studio controls for active cancellation");
  // Standalone continuity refresh must respect the same worker limit as Analyze All.
  await $("seqAnchorDrop").fire("drop",{dataTransfer:{files:Array.from({length:7},(_,i)=>({name:"extra"+i+".png",size:100}))},preventDefault(){}});await idle();
  eq(project().anchors.length,11,"Regression fixture contains more than 8 keystones");
  $("seqTokens").value="1024";await $("seqTokens").fire("change");
  eq(project().captionTokens,1024,"Adjustable caption budget persisted");
  eq(C.fitCanvas(1.8,layout,project()),{width:768,height:640},"Closest native landscape canvas selected");
  eq(C.fitCanvas(.6,layout,project()),{width:640,height:768},"Closest native portrait canvas selected");
  const globalStart=calls.length;await $("seqGlobalOnly").click();await idle();
  const globalCalls=calls.slice(globalStart).filter(c=>c.path==="/api/captions/sequence").map(c=>c.body.paths);
  eq(globalCalls.map(a=>a.length),[7,5],"Standalone global refresh batches at server limit");
  check(calls.slice(globalStart).filter(c=>c.path==="/api/captions/sequence").every(c=>c.body.max_tokens===1024),"Configured token budget reaches native worker");
  eq(globalCalls[0].at(-1),globalCalls[1][0],"Global batches overlap by one anchor");
  eq(globalCalls.flat().filter((p,i,all)=>i===0||p!==all[i-1]).length,11,"Every keystone is included once in order");
  // A second-batch transport failure cannot overwrite manual continuity.
  $("seqGlobal").value="Manual continuity baseline";await $("seqGlobal").fire("input");
  rejectSecondGlobal=true;
  await $("seqGlobalOnly").click();await idle();
  eq(project().global,"Manual continuity baseline","Failure on second continuity batch restores manual prior version");
  check(!Object.hasOwn(project(),"globalRecoveryOriginal")&&!project().pending,"Failed request clears rollback state");
  check($("seqStatus").textContent.includes("previous continuity restored")&&$("seqStatus").textContent.includes("simulated second-batch failure"),"UI retains original failure and reports continuity rollback");
  await $("seqGlobalOnly").click();await idle();
  check(!Object.hasOwn(project(),"globalRecoveryOriginal"),"Successful refresh clears rollback state");
  return checks;
}

const fs=require("node:fs");
run(fs.readFileSync("src/fizgig/web/static/fork/sequence-studio.js","utf8")).then(
  n=>console.log("Sequence Studio behavioral assertions passed: "+n),
  err=>{console.error(err);process.exitCode=1;});
