"use strict";
const planes = [
  {name:"XY", col:2, row:1, axis:0},
  {name:"XZ", col:2, row:0, axis:1},
  {name:"YZ", col:1, row:0, axis:2}
];
function flat(q, shape) { return (q[0] * shape[1] + q[1]) * shape[2] + q[2]; }
function physicalMm(q, info) {
  return q.map((v,i)=>((v+info.origin[i])*info.voxel_um[i]+info.offset_um[i])/1000);
}
function distanceUm(q, seed, spacing) {
  return Math.hypot(...q.map((x,i)=>(x-seed[i])*spacing[i]));
}
function reviewPoints(gate) {
  const points = [];
  if (gate.protect_zyx) points.push({label:"Protect", q:gate.protect_zyx.slice()});
  if (gate.exclude_zyx) points.push({label:"Exclude", q:gate.exclude_zyx.slice()});
  return points;
}
function source(q,origin) { return q.map((v,i)=>v+origin[i]); }
function cutIslands(shape,spacing,flags) {
  // Only proposed removals on the original pick take part in navigation.
  const owner = new Map(), groups = [];
  const [nz,ny,nx] = shape;
  function unpack(i) {
    const line = Math.floor(i/nx);
    return [Math.floor(line/ny),line%ny,i%nx];
  }
  for (let start=0; start<flags.length; start++) {
    if ((flags[start]&5) !== 5 || owner.has(start)) continue;
    const index = groups.length, frontier = [start], sum = [0,0,0];
    owner.set(start,index);
    for (let j=0; j<frontier.length; j++) {
      const p = unpack(frontier[j]);
      for (let a=0; a<3; a++) sum[a] += p[a];
      for (let z=Math.max(0,p[0]-1);z<=Math.min(nz-1,p[0]+1);z++)
        for (let y=Math.max(0,p[1]-1);y<=Math.min(ny-1,p[1]+1);y++)
          for (let x=Math.max(0,p[2]-1);x<=Math.min(nx-1,p[2]+1);x++) {
            const k = (z*ny+y)*nx+x;
            if ((flags[k]&5) !== 5 || owner.has(k)) continue;
            owner.set(k,index); frontier.push(k);
          }
    }
    const center = sum.map(n=>n/frontier.length);
    let pick = start, best = Infinity;
    for (const i of frontier) {
      const d = distanceUm(unpack(i),center,spacing);
      if (d < best || (d===best && i<pick)) { best=d; pick=i; }
    }
    groups.push({q:unpack(pick), count:frontier.length});
  }
  return {groups,owner};
}
function stepIsland(islands,shape,cursor,direction) {
  const n = islands.groups.length;
  if (!n) return null;
  const index = islands.owner.get(flat(cursor,shape)) ?? (direction>0 ? -1 : 0);
  return islands.groups[(index+direction+n)%n].q.slice();
}
function lengthLabel(um) {
  if (um >= 1000) return String(Number((um/1000).toFixed(3)))+" mm";
  return String(Number(um.toPrecision(4)))+" µm";
}
function scaleBar(plane, shape, spacing, width, height) {
  const w = fit(plane,shape,spacing,width,height).w;
  if (w <= 0) return null;
  const pitch = shape[plane.col]*spacing[plane.col]/w;
  const target = Math.min(70, w*.42)*pitch;
  const unit = 10**Math.floor(Math.log10(target));
  const length = [5,2,1].find(n=>n*unit <= target)*unit;
  return {width:length/pitch, label:lengthLabel(length), um:length};
}
function nearestSeam(from, shape, spacing, flags) {
  // Match Python's C-order and relative tolerance at the global minimum.
  let closest = Infinity;
  const candidates = [];
  for (let i=0;i<flags.length;i++) {
    if ((flags[i] & 5) !== 5) continue;
    const row = Math.floor(i/shape[2]);
    const q = [Math.floor(row/shape[1]),row%shape[1],i%shape[2]];
    // Match the review manifest's ZYX sum of squared physical offsets.
    let d2 = 0;
    for (let a=0;a<3;a++) {
      const gap = (q[a]-from[a])*spacing[a];
      d2 += gap*gap;
    }
    closest = Math.min(d2,closest);
    candidates.push({q,d2});
  }
  const tol = 1e-10*Math.max(1,closest);
  const best = candidates.find(p=>p.d2-closest <= tol);
  return best ? best.q : null;
}
function warning(info, lost) {
  const margin = info.gate.context_check;
  const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
  const same = count(margin?.rejoined_core_voxels ?? margin?.rejoined_voxels);
  const other = count(margin?.other_core_voxels ?? margin?.other_component_voxels);
  const detail = info.gate.reason;
  const lostNote = lost ? " The cut would remove the seed. No after pick exists." : "";
  if (same > 0 || other > 0) {
    const counts = [];
    if (same > 0) counts.push(same.toLocaleString("en-US")+" detached core voxels");
    if (other > 0) counts.push(other.toLocaleString("en-US")+" voxels from other core components");
    return {title:"Bypass detected · keep local",
            text:"A flood through the surrounding mask reaches "+counts.join(" and ")+"."+lostNote,detail};
  }
  if (lost) return {title:"Seed at risk · view only",
      text:"The proposed cut would remove the seed. The remaining voxels cannot be selected from it.",detail};
  if (margin===null) return {title:"Outside paths unchecked",
      text:"A connection outside this box can rejoin the selected material.",detail};
  if (same===null || other===null) return {title:"Context unknown",
      text:"No completed margin check for this proposal. Inspect the box edges.",detail};
  return {title:"Limited margin check",
      text:"No extra core voxels reached in this margin. Wider paths remain unchecked.",detail};
}
function locationLabel(flags,lost) {
  if (flags & 8) return "Unknown · protected";
  if (flags & 4) return (flags & 1) ? "Proposed cut in original pick" : "Proposed cut outside pick";
  if (flags & 2) return "Retained in preview";
  if (flags & 1) return lost ? "Unselectable · seed removed" : "Detached in preview";
  return "Outside original pick";
}
function selectionStats(info,lost) {
  return [["Before",info.before],["After preview",lost ? "Unavailable" : info.after],
    [lost ? "Unselectable" : "Detached",info.before-info.after-info.hit],
    ["Cuts in pick",info.hit],["Other preview cuts",info.cuts-info.hit],["Unknown",info.unknown]];
}
function atPixel(plane, current, x, y) {
  const p = current.slice();
  p[plane.col] = x;
  p[plane.row] = y;
  return p;
}
function fit(plane, shape, spacing, width, height) {
  const w = shape[plane.col]*spacing[plane.col], h = shape[plane.row]*spacing[plane.row];
  const zoom = Math.min(width/w, height/h);
  return {x:(width-w*zoom)/2, y:(height-h*zoom)/2, w:w*zoom, h:h*zoom};
}
function locate(plane, rect, shape, current, x, y) {
  const i = Math.floor((x-rect.x)*shape[plane.col]/rect.w);
  const j = Math.floor((y-rect.y)*shape[plane.row]/rect.h);
  if (i < 0 || j < 0 || i >= shape[plane.col] || j >= shape[plane.row]) return null;
  return atPixel(plane, current, i, j);
}
function decision(info, action, cursor) {
  if (!info.gate_sha256 || info.gate.decision !== "offer" ||
      !["accept","reject","undo"].includes(action)) throw Error("Review only");
  const result = {schema:2, review_id:info.review_id, action, cursor_zyx:cursor.slice(),
      shape:info.shape.slice(), volume:info.gate.volume ?? null,
      ct_digest:info.ct, normalized_digest:info.labels,
      origin:info.origin.slice(), voxel_um:info.voxel_um.slice(), offset_um:info.offset_um.slice(),
      seed_zyx:info.seed.slice(), seed_source_zyx:source(info.seed,info.origin),
      keep_zyx:info.seed.slice(), keep_source_zyx:source(info.seed,info.origin),
      placement:info.gate.placement ?? "unverified", frame_sha256:info.gate.frame_sha256 ?? null,
      context_check:info.gate.context_check ?? null, scope:info.gate.scope ?? "Clipped core only",
      selection_scope:"Clipped core only", reason:info.gate.reason,
      cursor_source_zyx:source(cursor,info.origin), gate_sha256:info.gate_sha256,
      selection_digest: action === "accept" ? info.after_digest : info.before_digest};
  for (const role of ["protect","exclude"]) {
    const q = info.gate[role+"_zyx"];
    result[role+"_zyx"] = q ? q.slice() : null;
    result[role+"_source_zyx"] = q ? source(q,info.origin) : null;
  }
  return result;
}
const palette = {before:[107,198,255], after:[67,225,175], cut:[255,180,63],
                 unknown:[187,148,238], detached:[250,126,133], unselectable:[145,173,197]};
function tint(flags, mode, lost=false) {
  if (mode === 0) return null;
  if (flags & 8) return palette.unknown;
  if (mode === 1) return (flags & 1) ? palette.before : null;
  if (mode === 2) return (flags & 2) ? palette.after : null;
  if (flags & 4) return palette.cut;
  if (flags & 2) return palette.after;
  return (flags & 1) ? (lost ? palette.unselectable : palette.detached) : null;
}

function start() {
  const el = key => document.getElementById(key);
  const txt = (key, value) => { el(key).textContent = value; };
  const data = JSON.parse(el("payload").textContent);
  const info = data.info, shape = info.shape, seed = info.seed;
  const unpack = encoded => Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
  const ct = unpack(data.ct), flags = unpack(data.flags);
  if (ct.length !== shape[0]*shape[1]*shape[2] || flags.length !== ct.length)
    throw Error("Incomplete arrays");
  const stride = [shape[1]*shape[2], shape[2], 1];
  const lost = !!(flags[flat(seed,shape)] & 4);
  const points = [{label:"Keep",q:seed},...reviewPoints(info.gate)];
  const islands = cutIslands(shape,info.voxel_um,flags);
  if (islands.owner.size!==info.hit) throw Error("Incorrect cut count");
  const offered = !lost && !!info.gate_sha256 && info.gate.decision === "offer";
  const number = n => n.toLocaleString("en-US");
  txt("case","Private · " + info.review_id.slice(0,12));
  txt("brief",(info.gate.volume ? info.gate.volume+" · " : "")+shape.join(" × ") + " voxels");
  txt("pitch",info.voxel_um.join("  "));
  const status = offered ? "Review required · tentative" : info.gate.decision === "unchanged" ?
     "Unchanged · view only" : "Abstained · view only";
  txt("status",status);
  txt("placement",(info.gate.placement==="bound locally" ? "Placement bound locally" :
                  "Placement unverified")+" · Clipped core only");
  txt("gate",offered ? "Inspect before choosing" : "Decision export disabled");
  el("choices").hidden = !offered;
  const alert = warning(info,lost);
  el("notice").hidden = !alert.title;
  txt("noticeTitle",alert.title);
  txt("noticeText",alert.text);
  txt("risk",alert.detail);
  if (!offered) txt("selectionNote","The preview is for inspection only. The source labels are unchanged.");
  if (lost) {
    txt("afterTitle","After · no seed");
    txt("deltaTitle","Cut and survivors");
    txt("selectionLegend","Unselectable");
    el("selectionLegend").classList.add("lost");
    el("retained").hidden = true;
    txt("statsNote","The cut would remove the seed. Surviving voxels have no valid seeded pick.");
    el("deltaTitle").style.color="#91adc5";
    el("afterTitle").style.color="#b6c0c2";
  }
  for (const [label,count] of selectionStats(info,lost)) {
    const row = document.createElement("div");
    row.className = "value";
    row.innerHTML = "<span></span><b class=num></b>";
    row.firstChild.textContent = label;
    row.lastChild.textContent = typeof count === "number" ? number(count) : count;
    el("stats").appendChild(row);
  }
  let cursor = (info.nearest || seed).slice(), action = null, focus = null, scheduled = false, requests = 0;
  const rows = [];
  const native = document.createElement("canvas");
  function draw(c, p, mode) {
    const width = shape[p.col], height = shape[p.row];
    const dpr = Math.min(2,window.devicePixelRatio || 1);
    c.width = Math.round(c.clientWidth*dpr);
    c.height = Math.round(c.clientHeight*dpr);
    if (!c.width || !c.height) return;
    const rect = fit(p,shape,info.voxel_um,c.width,c.height);
    native.width = width;
    native.height = height;
    const raw = native.getContext("2d"), pixels = raw.createImageData(width,height);
    const alpha = Number(el("opacity").value)/100;
    let k = 0;
    for (let y=0;y<height;y++) {
      let i = cursor[p.axis]*stride[p.axis]+y*stride[p.row];
      for (let x=0;x<width;x++,i+=stride[p.col]) {
        const gray = ct[i], color = tint(flags[i],mode,lost);
        for (let j=0;j<3;j++) pixels.data[k++] = color ? gray*(1-alpha)+alpha*color[j] : gray;
        pixels.data[k++] = 255;
      }
    }
    raw.putImageData(pixels,0,0);
    const ctx = c.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(native,rect.x,rect.y,rect.w,rect.h);
    if (!el("guides").checked) return;
    const center = q => [rect.x + (q[p.col]+.5)*rect.w/width,
                         rect.y + (q[p.row]+.5)*rect.h/height];
    const [x,y] = center(cursor);
    const gap = 5*dpr;
    ctx.lineWidth = dpr;
    ctx.strokeStyle = "rgba(238,248,250,.5)";
    ctx.beginPath();
    for (const [a,b,u,v] of [[rect.x,y,x-gap,y],[x+gap,y,rect.x+rect.w,y],
         [x,rect.y,x,y-gap],[x,y+gap,x,rect.y+rect.h]]) {
      if (u>=a && v>=b) { ctx.moveTo(a,b); ctx.lineTo(u,v); }
    }
    ctx.stroke();
    if (seed[p.axis] === cursor[p.axis]) {
      const [sx,sy] = center(seed);
      ctx.beginPath(); ctx.arc(sx,sy,4*dpr,0,Math.PI*2);
      ctx.strokeStyle = "#111"; ctx.lineWidth = 3*dpr; ctx.stroke();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5*dpr; ctx.stroke();
    }
  }
  function refresh() {
    scheduled = false;
    const global = source(cursor,info.origin);
    txt("local",cursor.join("  "));
    txt("global",global.join("  "));
    txt("activeSource",global.join("  "));
    const island = islands.owner.get(flat(cursor,shape));
    txt("island",island === undefined ? islands.groups.length+" cut islands in pick" :
        "Island "+(island+1)+" / "+islands.groups.length+" · "+islands.groups[island].count+" voxels");
    txt("physical",physicalMm(cursor,info).map(v=>v.toFixed(4)).join("  "));
    txt("intensity",ct[flat(cursor,shape)]);
    txt("distance",lengthLabel(distanceUm(cursor,seed,info.voxel_um)));
    const marks = points.filter(p=>p.q.every((v,i)=>cursor[i]===v)).map(p=>p.label+" point");
    txt("cursorKind",[...marks, locationLabel(flags[flat(cursor,shape)],lost)].join(" · "));
    for (const r of rows) {
      const axis = r.plane.axis, val = cursor[axis];
      r.box.hidden = focus !== null && focus !== axis;
      r.box.classList.toggle("focused",focus === axis);
      r.toggle.textContent = focus === axis ? "All planes" : "Focus";
      r.prev.disabled = !val;
      r.next.disabled = val === shape[axis]-1;
      r.range.value = val;
      r.label.textContent = "ZYX"[axis] + "  " + val + " / " + (shape[axis]-1);
      if (!r.box.hidden) {
        r.tiles.forEach((c,i)=>draw(c,r.plane,i));
        const c = r.tiles[0];
        const bar = scaleBar(r.plane,shape,info.voxel_um,c.clientWidth,c.clientHeight);
        if (bar) {
          r.ruler.firstChild.style.width = bar.width+"px";
          r.ruler.lastChild.textContent = bar.label;
        }
      }
    }
  }
  function schedule() {
    if (!scheduled) { scheduled = true; requestAnimationFrame(refresh); }
  }
  for (const p of planes) {
    const a = p.axis;
    const box = document.createElement("div");
    box.innerHTML = '<div class="strip"><b></b><label></label><button>−</button>'+
        '<input type="range" min="0" step="1"><button>+</button><button>Focus</button></div>'+
        '<div class="tiles"></div>';
    const [title,label,prev,range,next,toggle] = box.firstChild.children;
    const ruler = document.createElement("span");
    ruler.className = "ruler";
    ruler.innerHTML = "<i></i><span></span>";
    box.firstChild.insertBefore(ruler,toggle);
    title.textContent = p.name;
    range.id = "slice"+a;
    range.max = shape[a]-1;
    label.htmlFor = range.id;
    const move = n => { cursor[a] = Math.max(0,Math.min(shape[a]-1,n)); schedule(); };
    prev.onclick = () => move(cursor[a]-1);
    next.onclick = () => move(cursor[a]+1);
    range.oninput = () => move(Number(range.value));
    toggle.onclick = () => {focus = focus === a ? null : a; schedule();};
    const tiles = [];
    for (const title of ["Native CT","Original pick",lost ? "No valid after pick" : "Proposed pick","Difference"]) {
      const c = document.createElement("canvas");
      c.setAttribute("aria-label",p.name+" "+title);
      c.onpointerdown = e => {
        const b = c.getBoundingClientRect();
        const hit = locate(p,fit(p,shape,info.voxel_um,b.width,b.height),shape,cursor,
                           e.clientX-b.left,e.clientY-b.top);
        if (hit) {cursor=hit; schedule();}
      };
      c.addEventListener("wheel",e=>{
        if (e.ctrlKey || !e.deltaY) return;
        e.preventDefault(); move(cursor[a]+Math.sign(e.deltaY));
      },{passive:false});
      box.lastChild.appendChild(c); tiles.push(c);
    }
    rows.push({box,plane:p,label,range,toggle,tiles,prev,next,ruler});
    el("views").appendChild(box);
  }
  for (const point of points) {
    const button = document.createElement("button");
    const key = ({Keep:"K",Protect:"P",Exclude:"X"})[point.label];
    button.textContent = key+" · "+point.label;
    button.title = "Jump to "+point.label.toLowerCase()+" point in all planes";
    button.onclick = () => { cursor = point.q.slice(); focus = null; schedule(); };
    el("points").appendChild(button);
    for (const values of [point.q,source(point.q,info.origin)]) {
      const cell = document.createElement("span");
      cell.className = "num";
      cell.textContent = values.join("  ");
      el("points").appendChild(cell);
    }
  }
  for (const [name,direction] of [["prevIsland",-1],["nextIsland",1]]) {
    el(name).disabled = !islands.groups.length;
    el(name).onclick = () => {
      const target = stepIsland(islands,shape,cursor,direction);
      if (target) { cursor=target; focus=null; schedule(); }
    };
  }
  el("jump").disabled = info.hit === 0;
  el("jump").onclick = () => {
    const point = nearestSeam(cursor,shape,info.voxel_um,flags);
    if (point) { cursor = point; focus = null; schedule(); }
  };
  el("guides").onchange = el("opacity").oninput = schedule;
  window.addEventListener("resize",schedule);
  function setAction(next) {
    if (!offered && next) return;
    action = next;
    el("accept").disabled = el("reject").disabled = !offered || !!action && action!=="undo";
    el("undo").disabled = !offered || !action || action==="undo";
    el("save").disabled = !offered || !action;
    const preview = action==="accept";
    el("beforeTitle").classList.toggle("chosen",!!action && !preview);
    el("afterTitle").classList.toggle("chosen",preview);
    txt("decision",({accept:"Accepted locally. Export will use the proposed pick.",
        reject:"Rejected. Export will keep the original pick.",
        undo:"Undone locally. Export will keep the original pick."})[action] ||
        "No choice made. Clicking a slice only moves the cursor.");
    txt("save",action ? "Download “"+action+"” JSON" : "Download choice");
  }
  for (const key of ["accept","reject","undo"]) el(key).onclick = () => setAction(key);
  el("save").onclick = () => {
    const record = decision(info,action,cursor);
    const obj = new Blob([JSON.stringify(record,null,2)],{type:"application/json"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(obj);
    const serial = String(++requests).padStart(2,"0");
    link.download = "sheetcut-" + info.review_id.slice(0,10) + "-" + serial + "-" + action + ".json";
    document.body.appendChild(link); link.click(); link.remove();
    txt("latest","Last download requested in this tab · "+serial+" "+action);
    setTimeout(()=>URL.revokeObjectURL(link.href),10000);
  };
  setAction(null); refresh(); txt("bad","");
}
if (typeof document !== "undefined") {
  try { start(); }
  catch (e) { document.getElementById("bad").textContent = "Review unavailable. Rebuild the file. "+e.message; }
}
if (typeof module !== "undefined") module.exports = {planes,flat,atPixel,fit,locate,tint,decision,palette,physicalMm,
  distanceUm,lengthLabel,scaleBar,nearestSeam,warning,locationLabel,selectionStats,reviewPoints,
  cutIslands,stepIsland,source};
