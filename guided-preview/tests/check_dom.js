#!/usr/bin/env node
"use strict";
// Exercise the local guided_demo.py page using a fresh Chromium-family profile.
// The click sequence runs inside a throwaway copy. It never requests a download.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {createHash} = require("node:crypto");
const {spawnSync} = require("node:child_process");

function exercise() {
  const byId = id => document.getElementById(id);
  const text = id => byId(id).innerText.trim().replace(/\s+/g, " ");
  const visible = el => el.offsetWidth && el.offsetHeight && getComputedStyle(el).visibility !== "hidden";
  const report = {events:[], states:[], errors:[], browser:navigator.userAgent, finished:false};
  const out = document.createElement("pre");
  out.id = "kit-probe";
  out.hidden = true;
  document.body.appendChild(out);
  function flush() {
    const data = new TextEncoder().encode(JSON.stringify(report));
    out.textContent = btoa(String.fromCharCode(...data));
  }
  document.addEventListener("click", e => {
    const target = e.target;
    if (target.id === "save" || target.closest("a")) {
      e.preventDefault();
      e.stopImmediatePropagation();
      report.errors.push("Unexpected download attempt");
    }
    report.events.push({button:target.id || target.textContent.trim(), trusted:e.isTrusted});
  }, true);
  window.addEventListener("error", e => { report.errors.push(e.message); flush(); });
  function capture(step) {
    const point = id => text(id).split(" ").map(Number);
    report.states.push({
      step, local:point("local"), source:point("global"), active:point("activeSource"),
      sliders:[0,1,2].map(i => Number(byId("slice"+i).value)), ct:Number(text("intensity")),
      kind:text("cursorKind"), island:text("island"), distance:text("distance"),
      decision:text("decision"), download:text("save"), downloadDisabled:byId("save").disabled,
      undoDisabled:byId("undo").disabled, acceptDisabled:byId("accept").disabled,
      rejectDisabled:byId("reject").disabled, before:byId("beforeTitle").classList.contains("chosen"),
      after:byId("afterTitle").classList.contains("chosen")
    });
    flush();
  }
  async function press(button, step) {
    if (!visible(button) || button.disabled || button.id==="save") throw Error("Unavailable "+step);
    button.click();
    await new Promise(resolve => requestAnimationFrame(resolve));
    capture(step);
  }
  async function run() {
    if (location.protocol!=="file:" || text("bad")) throw Error("Local viewer failed to load");
    report.warning = [text("noticeTitle"),text("noticeText"),text("risk"),text("placement")];
    report.warningVisible = ["notice","risk","placement"].every(id => {
      const el = byId(id);
      return visible(el) && el.scrollHeight <= el.clientHeight+1;
    });
    report.tiles = [...document.querySelectorAll("#views canvas")].filter(visible).length;
    report.marks = [...byId("points").children].map(el => el.innerText.trim().replace(/\s+/g," "));
    const [k,p,x] = byId("points").querySelectorAll("button");
    capture("initial");
    await press(p,"protect");
    await press(x,"exclude");
    await press(k,"keep");
    await press(byId("jump"),"nearest");
    await press(k,"reset");
    for (let i=1; i<=10; i++) await press(byId("nextIsland"),"next "+i);
    for (let i=1; i<=3; i++) await press(byId("prevIsland"),"previous "+i);
    for (const key of ["accept","undo","reject","undo"]) await press(byId(key),key);
    if (text("latest")) throw Error("Unexpected download status");
    report.finished = true;
  }
  // Keep virtual time from skipping ahead of the real animation frame callbacks.
  const pulse = setInterval(() => {},8);
  run().catch(e => report.errors.push(e.message)).finally(() => {clearInterval(pulse); flush();});
}

const hash = data => createHash("sha256").update(data).digest("hex");

function verify(report, payload) {
  const {info} = payload, gate = info.gate;
  const ct = Buffer.from(payload.ct,"base64"), flags = Buffer.from(payload.flags,"base64");
  const rows = report.states;
  assert.deepEqual(report.errors,[]);
  assert.ok(report.finished,"Incomplete DOM dump. Check headless and virtual time support.");
  assert.equal(report.tiles,12);
  assert.ok(report.warningVisible);
  const [title,warning,reason,scope] = report.warning;
  assert.match(title,/Bypass detected/);
  assert.equal(gate.context_check.rejoined_core_voxels,6376);
  assert.ok(warning.includes("6,376"));
  assert.equal(reason,gate.reason);
  assert.match(scope,/Placement bound locally.*Clipped core only/);
  assert.equal(report.events.length,22);
  assert.ok(report.events.every(e => !e.trusted && e.button!=="save"));
  assert.equal(rows.length,23);
  const world = q => q.map((x,i)=>x+info.origin[i]);
  const marks = [info.seed,gate.protect_zyx,gate.exclude_zyx];
  for (const [i,position,name] of [[0,3,"Keep"],[1,1,"Protect"],[2,2,"Exclude"]]) {
    assert.deepEqual(rows[position].local, marks[i]);
    assert.ok(rows[position].kind.includes(name));
    assert.ok(report.marks[3+3*i].includes(name));
    assert.equal(report.marks[4+3*i],marks[i].join(" "));
    assert.equal(report.marks[5+3*i],world(marks[i]).join(" "));
  }
  assert.match(rows[1].kind,/Retained/);
  assert.match(rows[2].kind,/Detached/);
  assert.deepEqual(rows[4].local,[68,73,82]);
  assert.deepEqual(rows[4].local,info.nearest);
  assert.equal(rows[4].ct,81);
  assert.deepEqual(rows[5].local,info.seed);
  for (const [i,row] of rows.entries()) {
    assert.deepEqual(row.local,row.sliders);
    assert.deepEqual(row.source,world(row.local));
    assert.deepEqual(row.active,row.source);
    const [z,y,x] = row.local;
    const index = (z*info.shape[1]+y)*info.shape[2]+x;
    assert.equal(row.ct,ct[index]);
    const um = Math.hypot(...row.local.map((p,j)=>(p-info.seed[j])*info.voxel_um[j]));
    assert.match(row.distance,/ µm$/);
    assert.ok(Math.abs(parseFloat(row.distance)-um)<.051);
    if (i<19) assert.ok(row.downloadDisabled && row.undoDisabled && !row.after && !row.before);
    if (i>=6 && i<19) assert.equal(flags[index]&5,5);
  }
  const nav = rows.slice(6,19);
  const islands = nav.map(r=>Number(r.island.match(/^Island (\d+) \/ 9 /)[1]));
  assert.deepEqual(islands,[1,2,3,4,5,6,7,8,9,1,9,8,7]);
  assert.equal(new Set(nav.map(r=>r.local.join())).size,9);
  for (const row of rows.slice(19)) {
    const accept = row.step==="accept", undo = row.step==="undo";
    assert.equal(row.after,accept);
    assert.equal(row.before,!accept);
    assert.equal(row.undoDisabled,undo);
    assert.equal(row.acceptDisabled,!undo);
    assert.equal(row.rejectDisabled,!undo);
    assert.equal(row.downloadDisabled,false);
    assert.ok(row.download.includes(row.step));
    assert.ok(row.decision.includes(accept ? "proposed pick" : "original pick"));
  }
  return {clicks:22,states:23,marks:["Keep","Protect","Exclude"],islands,
    nearest_zyx:rows[4].local,nearest_ct:rows[4].ct,bypass_voxels:6376,
    simulated_choices:rows.slice(19).map(r=>r.step),human_acceptance:false,downloads:false};
}

function main(args) {
  assert.equal(args.length,3,"Usage: node tests/check_dom.js INPUT_HTML BROWSER NEW_OUTPUT");
  const input = fs.realpathSync(args[0]), browser = fs.realpathSync(args[1]);
  const dest = path.resolve(args[2]);
  const original = fs.readFileSync(input);
  const html = original.toString("utf8").replace(/\r\n/g,"\n");
  const payloadText = html.match(/<script id="payload" type="application\/json">([^<]+)<\/script>/)?.[1];
  assert.ok(payloadText,"Expected a generated guided demo page");
  const payload = JSON.parse(payloadText);
  assert.equal(payload.info.gate.decision,"offer");
  assert.deepEqual(payload.info.seed,[72,77,75]);
  assert.deepEqual(payload.info.shape,[128,128,128]);
  // Only run pages whose document and executable code match this checkout.
  const read = name => fs.readFileSync(path.join(__dirname,"../viewer/polish",name),"utf8")
                        .replace(/\r\n/g,"\n");
  const expected = read("review_ui.html").replace("/*APPLICATION*/",()=>read("review.js"))
                     .replace("/*PAYLOAD*/",()=>payloadText);
  assert.ok(html===expected,"Viewer code differs. Regenerate the local demo using this checkout.");
  const injected = html.replace("</body>",()=>"<script>("+exercise.toString()+")();</script>\n</body>");
  fs.mkdirSync(dest,{mode:0o700});
  const copy = path.join(dest,"offline-copy.html"), profile = path.join(dest,"profile");
  fs.writeFileSync(copy,injected,{flag:"wx",mode:0o600});
  const flags = ["--headless","--user-data-dir="+profile,"--disable-background-networking",
    "--no-first-run","--no-default-browser-check","--disable-sync","--disable-gpu",
    "--disable-extensions","--disable-component-update","--disable-logging","--log-level=3",
    "--host-resolver-rules=MAP * ~NOTFOUND","--force-device-scale-factor=1",
    "--window-size=1536,1220","--run-all-compositor-stages-before-draw","--dump-dom",
    "--virtual-time-budget=1200000",pathToFileURL(copy).href];
  const child = spawnSync(browser,flags,{cwd:dest,windowsHide:true,timeout:45000,
    maxBuffer:24*1024*1024,encoding:"utf8",stdio:["ignore","pipe","pipe"],
    env:{...process.env,TEMP:dest,TMP:dest,TMPDIR:dest,XDG_CONFIG_HOME:dest,XDG_CACHE_HOME:dest}});
  if (child.error) throw child.error;
  assert.equal(child.status,0,"Headless browser failed. Check executable and --dump-dom support.");
  const encoded = child.stdout.match(/<pre id="kit-probe"[^>]*>([A-Za-z0-9+/=]+)<\/pre>/)?.[1];
  assert.ok(encoded,"Missing DOM observations. Check browser support for headless local files.");
  const report = JSON.parse(Buffer.from(encoded,"base64").toString("utf8"));
  const checks = verify(report,payload);
  assert.ok(original.equals(fs.readFileSync(input)),"Input changed during the run");
  const result = {schema:1,verified:true,source_sha256:hash(original),copy_sha256:hash(injected),
    review_id:payload.info.review_id,checks,browser_capture:report};
  fs.writeFileSync(path.join(dest,"verified-dom.json"),JSON.stringify(result,null,2)+"\n",
                   {flag:"wx",mode:0o600});
  console.log("PASS", JSON.stringify(checks));
}
try { main(process.argv.slice(2)); }
catch (error) {console.error(error.message.slice(0,700));process.exitCode = 1;}
