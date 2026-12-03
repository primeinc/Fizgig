// Real Chromium + Fizgig DOM/HTTP smoke check. Chrome's debugging pipe uses null-delimited JSON;
// no Playwright/Selenium dependency or model download is necessary.
"use strict";
const {spawn} = require("node:child_process");
const assert = require("node:assert/strict");
const [binary, url, profile, phase] = process.argv.slice(2);
const chrome = spawn(binary, ["--headless", "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
  "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
  "--remote-debugging-pipe", "--user-data-dir=" + profile, "about:blank"],
  {stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"]});
let serial = 0, buffer = "";
const pending = new Map();
chrome.stdio[4].setEncoding("utf8");
chrome.stdio[4].on("data", data => {
  buffer += data;
  for (let i; (i = buffer.indexOf("\0")) >= 0;) {
    const msg = JSON.parse(buffer.slice(0, i));
    buffer = buffer.slice(i + 1);
    const wait = pending.get(msg.id);
    if (!wait) continue;
    pending.delete(msg.id);
    clearTimeout(wait.timer);
    if (msg.error) wait.reject(Error(JSON.stringify(msg.error)));
    else wait.resolve(msg.result);
  }
});
chrome.on("error", error => { console.error(error); process.exitCode = 1; });
function call(method, params = {}, sessionId) {
  return new Promise((resolve, reject) => {
    const id = ++serial;
    const timer = setTimeout(() => { pending.delete(id); reject(Error("CDP timeout: " + method)); }, 30000);
    pending.set(id, {resolve, reject, timer});
    chrome.stdio[3].write(JSON.stringify({id, method, params, ...(sessionId ? {sessionId} : {})}) + "\0");
  });
}
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

// This function runs inside the real app, after boot and wire().
// Use actual button handlers, selects and API requests, not a fake task registry.
async function exercise(phase) {
  const check = (truth, message) => { if (!truth) throw Error(message); };
  const wait = async (fn, message) => {
    for (let i = 0; i < 150; i++) {
      if (await fn()) return;
      await new Promise(r => setTimeout(r, 50));
    }
    throw Error(message + " | " + $("capInstrStatus").textContent + " | " + $("capPresetAsk").textContent);
  };
  const click = id => { check($(id) && !$(id).disabled, "Disabled/missing " + id); $(id).click(); };
  const choose = (id, value) => {
    $(id).value = value;
    check($(id).value === value, "Missing choice " + value + " in " + id);
    $(id).dispatchEvent(new Event("change", {bubbles:true}));
  };
  const editor = () => { if ($("capInstrBox").style.display === "none") click("capEditInstr"); };
  const askButton = text => {
    const b = [...$("capPresetAsk").querySelectorAll("button")].find(b => b.textContent === text);
    check(!!b, "Missing confirmation button " + text); b.click();
  };
  const tasks = async () => (await api("/api/captions/options?family=" + S.family)).instruction_tasks;
  const lookup = async key => (await tasks()).find(t => t.key === key);
  const saved = async key => await wait(() => $("capTask").value === key && $("capInstrStatus").textContent === "Saved.",
    "Save did not select " + key);
  const saveAs = async (name, text, override) => {
    editor();
    $("capInstr").value = text;
    click("capInstrSaveAs");
    $("capPresetAsk").querySelector("input").value = name;
    if (override !== undefined) choose("capExhaustiveOverride", override);
    askButton("Save");
    await saved("saved:" + name);
  };
  document.querySelector('.tab-item[data-tab="captions"]').click();
  await wait(() => !!S.cap.opts && $("capTask").options.length > 0, "Caption options did not load");

  if (phase === "restart") {
    await wait(() => $("capTask").value === "saved:Scar", "Selection not restored after server restart");
    editor();
    check($("capInstr").value === "Main {concept}\n\nCafé", "Multiline text not restored");
    check($("capExhaustiveOverride").value === "saved:Detail", "Override not restored");
    check((await lookup("exhaustive")).instruction === "Global detail", "Built-in edit not restored");
    check((await lookup("saved:Detail")).instruction === "Details of {concept}", "Named target not restored");
    return "Restart restored the exact selection, text, override and built-in edit";
  }

  const exhaustive = "Exhaustive detail (person or character)";
  choose("capTask", exhaustive);
  editor();
  const shipped = $("capInstr").value;
  $("capInstr").value = "Global detail";
  click("capInstrSave");
  await wait(async () => (await lookup("exhaustive")).instruction === "Global detail" &&
    $("capInstrStatus").textContent === "Saved.", "Built-in edit failed");
  click("capInstrReset");
  await wait(() => $("capInstr").value === shipped && $("capInstrStatus").textContent === "Saved.", "Restore failed");
  $("capInstr").value = "Global detail";
  click("capInstrSave");
  await wait(async () => (await lookup("exhaustive")).instruction === "Global detail" &&
    $("capInstrStatus").textContent === "Saved.", "Second built-in edit failed");

  choose("capTask", "Custom…");
  await saveAs("Detail", "Details of {concept}", "object_exhaustive");
  // Copying a named instruction can point to the source itself, which cannot be selected in the source's own editor.
  await saveAs("Scar", "Main {concept}\n\nCafé", "saved:Detail");
  check($("capExhaustiveOverride").value === "saved:Detail", "Named override did not load");
  check((await lookup("saved:Detail")).instruction === "Details of {concept}", "Save as changed its source");
  await saveAs("Copy", "Main {concept}\n\nCafé");
  check($("capExhaustiveOverride").value === "saved:Detail", "Save as did not copy override");
  await saveAs("Override only concept", "No placeholder", "saved:Detail");
  check($("capConceptRow").style.display !== "none", "Override's concept field is inaccessible");
  choose("capTask", "saved:Copy");
  editor();
  $("capInstr").value = "Do not overwrite";
  click("capInstrSaveAs");
  $("capPresetAsk").querySelector("input").value = "Scar";
  askButton("Save");
  await wait(() => $("capPresetAsk").textContent.includes("already"), "No replace confirmation");
  askButton("Cancel");
  check((await lookup("saved:Scar")).instruction === "Main {concept}\n\nCafé", "Duplicate changed without confirmation");
  click("capInstrSaveAs");
  $("capPresetAsk").querySelector("input").value = "   ";
  askButton("Save");
  check($("capPresetAsk").textContent.includes("Type a name"), "No invalid-name feedback");
  check($("capInstr").value === "Do not overwrite", "Failed save lost text");
  askButton("Cancel");

  // Negative control: the server's persisted selection is deliberately wrong. The actual runBody must carry the
  // newly selected prompt (and concept) without waiting for its debounced state save.
  await api("/api/state", {captions: {task:"saved:Copy", concept:"WRONG"}});
  choose("capTask", "saved:Scar");
  $("capConcept").value = "scar";
  $("capConcept").dispatchEvent(new Event("input", {bubbles:true}));
  S.values.KREA2_AUTO_RECAPTION = true;
  S.values.RECAPTION_FIRST = "Training caption (person or character)";
  S.values.RECAPTION_SECOND = exhaustive;
  const body = runBody();
  check(body.values.__caption_instruction.task === "saved:Scar" &&
    body.values.__caption_instruction.concept === "scar", "Run body missed active selection");
  // Queue edit uses the queued selection until the user changes the task explicitly.
  const originalContext = S.ctx, originalValues = S.values;
  S.ctx = {kind:"queue", id:"probe"};
  S.values = {...originalValues, __caption_instruction:{task:"saved:Copy",concept:"queued concept"}};
  check(runBody().values.__caption_instruction.task === "saved:Copy", "Unrelated queue edit replaced the association");
  const qwen = S.cap.opts.captioners.find(c => c.key === "qwen3vl").label;
  const joy = S.cap.opts.captioners.find(c => c.key === "joycaption_beta_one").label;
  const florence = S.cap.opts.captioners.find(c => c.key === "florence2_base").label;
  choose("capModel", joy);
  check(runBody().values.__caption_instruction.task === "saved:Copy" &&
    runBody().values.__caption_instruction.concept === "queued concept", "Switching to JoyCaption replaced queued training association");
  choose("capModel", florence);
  check(runBody().values.__caption_instruction.task === "saved:Copy" &&
    runBody().values.__caption_instruction.concept === "queued concept", "Switching to a non-instruction model replaced queued training association");
  choose("capModel", qwen);
  check(runBody().values.__caption_instruction.task === "saved:Copy", "Switching back replaced queued training association");
  choose("capTask", "saved:Detail");
  check(runBody().values.__caption_instruction.task === "saved:Detail", "Explicit queue task selection was ignored");
  S.ctx = originalContext; S.values = originalValues;
  choose("capTask", "saved:Scar");
  $("capConcept").value = "scar";
  $("capConcept").dispatchEvent(new Event("input", {bubbles:true}));
  const plan = await api("/api/plan", body);
  check(!plan.problems.length, "Training fixture rejected: " + plan.problems.join("; "));
  const training = plan.stages.find(s => s.name === "Training");
  check(!!training, "Missing Training stage: " + JSON.stringify(plan.stages));
  const cmd = training.cmd;
  const detailed = c => c[c.indexOf("--recaption_instruction_detailed") + 1];
  check(detailed(cmd) === "Details of scar", "Server plan did not resolve the direct named override: " + detailed(cmd));
  const noOverride = await api("/api/plan", {...body, values:{...body.values, __caption_instruction:{task:""}}});
  check(detailed(noOverride.stages.find(s => s.name === "Training").cmd) === "Global detail", "None changed the original task");
  const different = await api("/api/plan", {...body, values:{...body.values, RECAPTION_SECOND:"Exhaustive detail (object or product)"}});
  check(detailed(different.stages.find(s => s.name === "Training").cmd) === (await lookup("object_exhaustive")).instruction,
    "Override replaced an explicitly different task");

  // The real caption queue endpoint persists the composed text and template. Alter the live preset, reopen the
  // job through the same capJobShow path, and prove unrelated edits keep its text while concept edits recompose it.
  const queuedBody = capJobBody({ui:capUi()});
  check(queuedBody.instruction === "Main scar\n\nCafé", "Caption payload did not compose the named template");
  const queued = await api("/api/queue/captions", queuedBody);
  check(queued.ok && queued.item.id, "Queue did not persist caption job");
  const update = await api("/api/captions/instruction", {action:"update_preset",name:"Scar",
    text:"Changed live text",exhaustive_override:"saved:Detail"});
  check(update.ok, "Could not change live preset");
  S.draft = {cap:capSettings()};
  const item = await api("/api/queue/item?id=" + queued.item.id);
  await capJobShow(item);
  check(capJobBody().instruction === queuedBody.instruction, "Reopening changed the queued instruction");
  $("capTokens").value = "333";
  check(capJobBody().instruction === queuedBody.instruction, "Unrelated edit changed the queued instruction");
  $("capConcept").value = "lightning";
  $("capConcept").dispatchEvent(new Event("input", {bubbles:true}));
  check(capJobBody().instruction === "Main lightning\n\nCafé", "Concept edit did not use the queued template");
  const updated = await api("/api/queue/captions", capJobBody({ui:capUi(),id:queued.item.id}));
  check(updated.saved, "Could not save queued job");
  const reread = await api("/api/queue/item?id=" + queued.item.id);
  check(reread.body.instruction === "Main lightning\n\nCafé", "Queue saved the wrong text");

  // Remove the original model from the real server's offered list and delete the live
  // preset. Reopening must retain the submitted job rather than silently selecting a fallback.
  const prefs = await api("/api/prefs");
  const encoder = prefs.captioning.main;
  check(!!encoder && reread.body.model === qwen, "Missing Qwen fixture");
  await api("/api/prefs", {changes:{krea2_text_encoder:""}});
  const removed = await api("/api/captions/instruction", {action:"delete_preset",name:"Scar"});
  check(removed.ok && !(await lookup("saved:Scar")), "Could not delete the live preset");
  await capJobShow(reread);
  check(!S.cap.opts.models.includes(qwen), "Unavailable-model negative control did not remove Qwen");
  check($("capModel").value === qwen && $("capModel").selectedOptions[0].disabled &&
    $("capModel").selectedOptions[0].textContent.includes("unavailable"),
    "Unavailable queued model was silently replaced");
  check($("capTask").value === "saved:Scar" && $("capQueuedInstructionHint").style.display !== "none",
    "Queued task or snapshot is not visible when its model and preset are unavailable");
  $("capTokens").value = "211";
  const missingModelBody = capJobBody({ui:capUi(),id:queued.item.id});
  check(missingModelBody.model === reread.body.model && missingModelBody.task === reread.body.task &&
    missingModelBody.instruction === reread.body.instruction && missingModelBody.ui.instruction_template === reread.body.ui.instruction_template,
    "Unrelated edit changed the unavailable job's model, task, instruction or template");
  check((await api("/api/queue/captions", missingModelBody)).saved, "Could not save unavailable-model job");
  const missingReread = await api("/api/queue/item?id=" + queued.item.id);
  check(missingReread.body.instruction === reread.body.instruction && missingReread.body.task === reread.body.task &&
    missingReread.body.model === reread.body.model, "Persistence replaced the unavailable job");
  choose("capModel", joy);
  check(capJobBody().instruction === reread.body.instruction && capJobBody().task === "saved:Scar",
    "Switching to an available instruction model rewrote the submitted text");
  choose("capTask", "saved:Detail");
  check(capJobBody().instruction !== reread.body.instruction && capJobBody().task === "saved:Detail",
    "Explicit task selection failed to replace the queued instruction");
  await api("/api/prefs", {changes:{krea2_text_encoder:encoder}});
  check((await api("/api/captions/instruction", {action:"save_preset",name:"Scar",
    text:"Main {concept}\n\nCafé",exhaustive_override:"saved:Detail"})).ok, "Could not restore test preset");
  await capMineBack(S.draft);
  S.draft = null;
  await api("/api/captions/instruction", {action:"update_preset",name:"Scar",
    text:"Main {concept}\n\nCafé",exhaustive_override:"saved:Detail"});
  await loadCaptionOptions();

  // Save two names concurrently via the production endpoint; the preference lock must preserve both.
  const parallel = await Promise.all(["Parallel A","Parallel B"].map(name => api("/api/captions/instruction",
    {action:"save_preset",name,text:name,exhaustive_override:""})));
  check(parallel.every(x => x.ok) && !!await lookup("saved:Parallel A") && !!await lookup("saved:Parallel B"),
    "Concurrent saves lost a preset");

  // Deletion of a referenced target requires a second, explicit confirmation; cancel preserves it.
  choose("capTask", "saved:Detail");
  editor();
  click("capInstrDelete");
  askButton("Delete");
  await wait(() => $("capPresetAsk").textContent.includes("Used as an override by"), "Referenced deletion did not warn");
  askButton("Cancel");
  check(!!await lookup("saved:Detail"), "Cancel deleted the referenced target");
  choose("capTask", "saved:Copy");
  editor();
  click("capInstrDelete");
  askButton("Delete");
  await wait(async () => !(await lookup("saved:Copy")) &&
    $("capInstrStatus").textContent === "Deleted Copy.", "Delete did not remove named copy");
  // Explicitly clear a throwaway reference through the real UI.
  choose("capTask", "Custom…");
  await saveAs("Temporary target", "target", "");
  await saveAs("Temporary user", "user", "saved:Temporary target");
  choose("capTask", "saved:Temporary target");
  editor();
  click("capInstrDelete");
  askButton("Delete");
  await wait(() => $("capPresetAsk").textContent.includes("Temporary user"), "Missing dependency warning");
  askButton("Delete");
  await wait(async () => !(await lookup("saved:Temporary target")) &&
    $("capInstrStatus").textContent === "Deleted Temporary target.", "Confirmed delete failed");
  check((await lookup("saved:Temporary user")).exhaustive_override === "", "Dependent reference not cleared");
  choose("capTask", "saved:Scar");
  await wait(async () => (await api("/api/state")).captions.task === "saved:Scar", "Final selection was not persisted");
  return "Actual browser: CRUD, copy, conflict/cancel, restore, run planner, queue snapshot and concept edit, concurrent persistence, referenced deletion";
}

(async () => {
  const version = await call("Browser.getVersion");
  const {targetId} = await call("Target.createTarget", {url:"about:blank"});
  const {sessionId} = await call("Target.attachToTarget", {targetId,flatten:true});
  const evaluate = async expression => {
    const r = await call("Runtime.evaluate", {expression,awaitPromise:true,returnByValue:true}, sessionId);
    if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  await call("Page.navigate", {url}, sessionId);
  let ready = false, detail = "";
  for (let i = 0; i < 150; i++) {
    try {
      detail = await evaluate("document.getElementById('bootCoverText')?.textContent || ''");
      ready = await evaluate("document.getElementById('bootCover')?.classList.contains('done') || false");
      if (ready) break;
      if (String(detail).includes("didn't finish starting")) break;
    } catch (_) {}
    await pause(100);
  }
  assert(ready, "Fizgig did not boot: " + detail);
  const result = await evaluate("(" + exercise.toString() + ")(" + JSON.stringify(phase) + ")");
  console.log(version.product + ": " + result);
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => {
  for (const x of pending.values()) clearTimeout(x.timer);
  chrome.kill();
});
