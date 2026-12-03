/* Run the saved Studio/Sequence UI against native API and browser doubles. */
const assert=require("node:assert/strict"),fs=require("node:fs");
async function run(source){
  let checks=0,clock=5000,rerunId="",navigated="",progress=[3,6],assemblyArgs=null,caption={state:"idle"},discovered=false;
  const check=(ok,msg)=>{assert.ok(ok,msg);checks++;};
  const jobs=[
    {id:"j1",label:"Transition A to B",status:"done",model:"H3",seed:42,queued_at:"2026-12-03 01:00",queued_ts:30,
      context:{project_id:"p1",project_name:"Sequence one",run_id:"r1",strategy:"pairwise",segment:"B to C",segment_index:"1",segment_count:"2"},has_snapshot:true,
      paths:["/out/one_original.mp4","/out/one_tweaked.mp4"],metrics:{render_seconds:14}},
    {id:"j2",label:"Transition A to B",status:"failed",model:"H3",seed:43,queued_at:"2026-12-03 00:00",queued_ts:20,
      context:{project_id:"p1",project_name:"Sequence one",run_id:"r2",strategy:"continuation",segment:"A to B",segment_index:"0",segment_count:"2"},
      paths:["/out/two.mp4"],error:"render failed"},
    {id:"j3",label:"Studio still",status:"done",model:"Klein",queued_at:"2026-12-02 20:00",queued_ts:10,
      context:{},paths:["/out/still.png","/out/sample.wav"]}
  ];
  const ids=new Map();
  function el(tag,attrs={},...kids){
    const n={tag,attrs,style:{},dataset:{},handlers:{},hidden:!!attrs.hidden,disabled:false,
      value:attrs.value||"",textContent:attrs.text||"",children:[],
      append(...xs){for(const x of xs.flat(Infinity))if(x!=null)this.children.push(x);},
      replaceChildren(...xs){this.children=[];this.append(...xs);},
      addEventListener(k,fn){(this.handlers[k]||=[]).push(fn);},
      removeAttribute(k){delete this.attrs[k];this.indeterminate=true;},
      setAttribute(k,v){this.attrs[k]=v;},
      load(){this.loaded=true;},async play(){},pause(){},
      remove(){this.removed=true;},async click(){for(const f of this.handlers.click||[])await f();}};
    for(const [k,v] of Object.entries(attrs))if(k.startsWith("on"))n.addEventListener(k.slice(2),v);
    n.append(...kids);return n;
  }
  function $(id){if(!ids.has(id))ids.set(id,el("div",{id}));return ids.get(id);}
  async function api(path,body){
    if(path.startsWith("/api/studio/runs?id=")){
      const id=decodeURIComponent(path.split("=")[1]),item=jobs.find(x=>x.id===id);
      return {item:item?{...item,load:{family:"minimax"},render:{state:{seed:item.seed}},
        ...(id==="j1"?{snapshot:{version:1,id:"p1",name:"Sequence one",anchors:[],refs:[],jobs:[]}}:{})}:null};
    }
    if(path.startsWith("/api/studio/runs?"))return {items:jobs,total:jobs.length,error:""};
    if(path==="/api/studio/assemble"&&body){
      assemblyArgs=body;
      jobs.unshift({id:"assembly-1",kind:"assembly",label:"Assembled pairwise tweaked",status:"done",
        queued_ts:70,paths:["/out/final.mp4"],
        context:{project_id:"p1",project_name:"Sequence one",run_id:"r1",strategy:"pairwise"}});
      return {task:{id:"assembly-1",status:"running"}};
    }
    if(path==="/api/studio/assemble?active=1")return {task:null};
    if(path.startsWith("/api/studio/assemble?id="))
      return {task:{id:"assembly-1",status:"done",stage:"Verified output",progress_frames:120,progress_seconds:5}};
    if(path==="/api/studio/queue/discover"){discovered=true;return {ok:true,found:1,imported:1,truncated:false};}
    if(path==="/api/studio/queue/rerun"){
      rerunId=body.id;
      jobs.unshift({...jobs.find(x=>x.id===body.id),id:"rerun-new",status:"waiting",paths:[],
        queued_ts:50,context:{project_id:"p1",run_id:"r3",retry_of:body.id}});
      return {id:"rerun-new"};
    }
    if(path==="/api/studio/queue")return {items:[{id:"live",label:"Queued native render",status:"rendering"},
      {id:"next",label:"Next native render",status:"waiting",preview:[{path:"/upload/next-a.png",slot:"first"}]}],job:"live",left:1,waiting:"",paused:false,reason:""};
    if(path==="/api/studio/status")return {state:"ready",rendering:true,progress,status:"Rendering"};
    if(path==="/api/captions/status")return caption;
    throw Error("Unexpected endpoint "+path);
  }
  const win={};
  let restoredId="";
  win.FizgigSequenceStudio={restore:async snapshot=>{restoredId=snapshot.id;return true;}};
  new Function("window","$","el","api","TOKEN","showTab","Date",source)(win,$,el,api,"test-token",tab=>navigated=tab,{now:()=>clock});
  const ui=win.FizgigStudioRuns;
  const walk=n=>[n,...n.children.filter(x=>x&&typeof x==="object"&&x.children).flatMap(walk)];
  const flush=async()=>{for(let i=0;i<12;i++)await Promise.resolve();};
  ui.open();await flush();
  let all=walk($("studioRunsList"));
  check(all.filter(n=>n.attrs.class==="studio-run-project").length===2,"Sequence and native Studio are grouped separately");
  check(all.filter(n=>n.attrs.class==="studio-run-attempt").length===3,"Two sequence attempts and a native Studio job");
  check(all.some(n=>n.attrs.class==="studio-run-compare"),"Side-by-side comparison exists for multiple saved video variants");
  check(all.some(n=>n.attrs.class==="studio-run-output"),"Saved output selectors rendered");
  check(all.some(n=>n.tag==="img"&&n.attrs.src?.includes("still.png")),"Studio image results have a visible preview");
  check(all.some(n=>n.tag==="audio"&&n.attrs.src?.includes("sample.wav")),"Saved Studio audio can be played");
  await $("studioRunsDiscover").click();await flush();
  check(discovered,"Old saved files can be indexed through the real UI action");
  const restored=all.find(n=>n.tag==="button"&&n.textContent==="Continue editing this saved sequence…");
  check(!!restored,"Saved attempts expose a project-specific editor restore action");
  check(all.some(n=>n.textContent?.includes("Legacy attempt: no editor snapshot")),
    "Old attempts without saved editor state do not offer a misleading Continue action");
  await restored.click();await flush();
  check(restoredId==="p1"&&navigated==="sequence","Continue editing restores the selected saved Sequence project, not the current browser project");
  const chooser=all.find(n=>n.attrs.class==="studio-run-rerun");
  await chooser.children.find(n=>n.tag==="button").click();
  check(chooser.children.some(n=>n.tag==="select"),"Multiple versions require an explicit chooser");
  chooser.children.find(n=>n.tag==="select").value="j2";
  await chooser.children.find(n=>n.tag==="button"&&n.textContent==="Queue selected version").click();await flush();
  check(rerunId==="j2","Exact selected historical job is rerun, never an arbitrary latest file");
  check(jobs.some(j=>j.id==="j1"&&j.paths.length===2),"Historical original and tweaked MP4 variants remain intact");
  ui.activity({running:true,lora:"MyLoRA",stage:"Training"});await flush();
  const bar=$("sideActivityProgress");
  check(bar.value===3&&bar.max===6&&!bar.hidden,"Sidebar displays native worker 3/6 step progress");
  check(walk($("sideActivityList")).some(n=>n.textContent.includes("Training: MyLoRA")),"Training and Studio reported together");
  check(walk($("sideActivityList")).some(n=>n.tag==="img"&&n.attrs.src?.includes("next-a.png")),
    "Sidebar previews actual source images for next queued job, not fabricated output");
  clock+=3000;progress=null;
  await ui.activity({running:false,state:"idle"});await flush();
  check(bar.indeterminate&&!bar.hidden,"Unknown worker step count is indeterminate, not invented");
  caption={state:"running",model:"Qwen3-VL",done:2,total:5};clock+=3000;
  await ui.activity({running:false,state:"idle"});await flush();
  check(walk($("sideActivityList")).some(n=>n.textContent.includes("Captioning: Qwen3-VL · 2/5")),
    "Active caption work is visible even when the waiting queue has no caption item");
  await $("sideActivityOpen").click();
  check(navigated==="outputs","Sidebar Activity opens Runs and outputs");
  // Two successfully generated clips from the same attempt can be assembled.
  const second=jobs.find(x=>x.id==="j2");
  second.status="done";second.context.strategy="pairwise";second.context.run_id="r1";
  second.paths=["/out/two_tweaked.mp4"];
  await ui.refresh(true);await flush();
  all=walk($("studioRunsList"));
  const setup=all.find(n=>n.attrs.class==="studio-run-assembly");
  check(!!setup,"Eligible pairwise attempt offers native assembly, not Studio control replacement");
  await setup.children.find(n=>n.tag==="button").click();
  const form=setup.children.find(n=>n.attrs.class==="studio-runs-assemble-form");
  check(!!form&&form.children.filter(n=>n.tag==="select").length===2,
    "Assembly exposes explicit output variant and audio handling");
  form.children.filter(n=>n.tag==="select")[1].value="silent";
  await form.children.find(n=>n.tag==="button"&&n.textContent==="Assemble").click();await flush();
  check(assemblyArgs?.audio==="silent"&&assemblyArgs?.variant==="tweaked"&&
    JSON.stringify(assemblyArgs.ids)===JSON.stringify(["j2","j1"]),
    "Assembly uses only selected attempt, chronological source jobs and explicit audio choice");
  check(jobs.some(x=>x.kind==="assembly"&&x.paths[0]==="/out/final.mp4"),"Verified final video remains in durable render history");
  return checks;
}
run(fs.readFileSync("src/fizgig/web/static/fork/studio-runs.js","utf8")).then(
 n=>console.log("Studio runs behavioral assertions passed: "+n),
 e=>{console.error(e.stack||e);process.exitCode=1;});
