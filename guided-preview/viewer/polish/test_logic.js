"use strict";
const assert = require("node:assert/strict");
const H = require("./review.js");
const dims=[9,11,15], spacing=[9,3,2], seed=[4,5,7];
assert.deepEqual(H.physicalMm(seed,{origin:[10,20,30],voxel_um:spacing,offset_um:[-1,10,20]}),
                 [.125,.085,.094]);
for (const plane of H.planes) {
  const {col,row,axis} = plane;
  const box=H.fit(plane,dims,spacing,241,176);
  const ratio = dims[col]*spacing[col]/(dims[row]*spacing[row]);
  assert.ok(Math.abs(box.w/box.h-ratio)<1e-12);
  assert.equal(H.locate(plane,box,dims,seed,box.x-1,box.y),null);
  for(let u=0;u<dims[col];u++) for(let v=0;v<dims[row];v++) {
    const x=box.x+(u+.5)*box.w/dims[col], y=box.y+(v+.5)*box.h/dims[row];
    const hit=H.locate(plane,box,dims,seed,x,y);
    assert.deepEqual(hit,H.atPixel(plane,seed,u,v));
    assert.equal(hit[axis],seed[axis]);
    const [z,yy,xx] = plane.name==="XY" ? [4,v,u] : plane.name==="XZ" ? [v,5,u] : [v,u,7];
    assert.equal(H.flat(hit,dims),165*z+15*yy+xx);
  }
}
assert.equal(H.tint(5,0),null);
assert.equal(H.tint(5,1),H.palette.before);
assert.equal(H.tint(5,2),null);
assert.equal(H.tint(5,3),H.palette.cut);
assert.equal(H.tint(4,3),H.palette.cut);
assert.equal(H.tint(3,3),H.palette.after);
assert.equal(H.tint(1,3),H.palette.detached);
assert.equal(H.tint(8,3),H.palette.unknown);
const info = {gate:{decision:"offer",volume:"synthetic"},shape:dims,ct:"ct-id",labels:"label-id", gate_sha256:"demo",review_id:"x",after_digest:"a",before_digest:"b",
              seed, origin:[100,200,300],voxel_um:spacing,offset_um:[-1,2,0]};
assert.equal(H.decision(info,"accept",seed).selection_digest,"a");
assert.equal(H.decision(info,"reject",seed).selection_digest,"b");
assert.equal(H.decision(info,"undo",seed).selection_digest,"b");
assert.throws(()=>H.decision({...info,gate_sha256:null},"accept",seed));
for (const mode of ["unchanged","abstain"]) {
  assert.throws(()=>H.decision({...info,gate:{decision:mode}},"accept",seed));
}
assert.equal(H.distanceUm([5,9,7],seed,spacing),15);
assert.equal(H.lengthLabel(0),"0 µm");
assert.equal(H.lengthLabel(1250),"1.25 mm");
assert.deepEqual(H.reviewPoints({}),[]);
const marked = {protect_zyx:[1,2,3],exclude_zyx:[3,4,5]};
const points = H.reviewPoints(marked);
assert.deepEqual(points,[{label:"Protect",q:[1,2,3]},{label:"Exclude",q:[3,4,5]}]);
points[0].q[0] = 0;
assert.deepEqual(marked.protect_zyx,[1,2,3]);
for (const p of H.planes) {
  const bar=H.scaleBar(p,dims,spacing,241,176);
  const rect=H.fit(p,dims,spacing,241,176);
  assert.ok(bar.width > 0 && bar.width <= 70);
  assert.ok(Math.abs(bar.width/rect.w - bar.um/(dims[p.col]*spacing[p.col]))<1e-12);
}
const flags = new Uint8Array(dims.reduce((x,y)=>x*y));
flags[H.flat(seed,dims)] = 4;
assert.equal(H.nearestSeam(seed,dims,spacing,flags),null);
flags[H.flat([3,5,7],dims)] = 5;  // one voxel away, 9 µm
flags[H.flat([4,5,10],dims)] = 5; // three voxels away, 6 µm
assert.deepEqual(H.nearestSeam(seed,dims,spacing,flags),[4,5,10]);
assert.deepEqual(H.nearestSeam([2,5,7],dims,spacing,flags),[3,5,7]);
flags[H.flat([4,5,4],dims)] = 5;
assert.deepEqual(H.nearestSeam(seed,dims,spacing,flags),[4,5,4]);
const two = new Uint8Array(9*9*9);
two[H.flat([4,4,7],[9,9,9])] = 5;
two[H.flat([4,1,8],[9,9,9])] = 5;
assert.deepEqual(H.nearestSeam([0,0,0],[9,9,9],[9.362,9.362,9.362],two),[4,1,8]);
const demo = new Uint8Array(128**3), grid = [128,128,128];
for (const q of [[68,76,83],[68,73,82]]) demo[H.flat(q,grid)] = 5;
assert.deepEqual(H.nearestSeam([72,77,75],grid,[9.362,9.362,9.362],demo),[68,73,82]);
const sparse = new Uint8Array(dims.reduce((x,y)=>x*y));
for (const q of [[0,0,0],[1,1,1],[4,4,6],[8,10,14]]) sparse[H.flat(q,dims)] = 5;
sparse[H.flat([4,5,1],dims)] = 4; // removal outside original pick
const groups=H.cutIslands(dims,spacing,sparse);
assert.equal(groups.groups.length,3);
assert.equal(groups.owner.size,4);
let c=seed.slice();
for (const i of [0,1,2,0]) {
  c=H.stepIsland(groups,dims,c,1);
  assert.equal(groups.owner.get(H.flat(c,dims)),i);
}
assert.equal(groups.owner.get(H.flat(H.stepIsland(groups,dims,c,-1),dims)),2);
const record = H.decision({...info,gate:{...info.gate,...marked}},"accept",seed);
assert.equal(record.volume,"synthetic");
assert.deepEqual(record.shape,dims);
assert.equal(record.ct_digest,"ct-id");
assert.equal(record.normalized_digest,"label-id");
assert.deepEqual(record.seed_source_zyx,[104,205,307]);
assert.deepEqual(record.protect_source_zyx,[101,202,303]);
assert.deepEqual(record.exclude_source_zyx,[103,204,305]);
assert.deepEqual(record.cursor_source_zyx,record.seed_source_zyx);
assert.equal(record.schema,2);
assert.equal(H.tint(1,3,true),H.palette.unselectable);
assert.equal(H.tint(5,3,true),H.palette.cut);
assert.match(H.locationLabel(1,true),/Unselectable/);
const lost=H.selectionStats({before:9156,after:0,hit:9,cuts:9,unknown:3344},true);
assert.deepEqual(lost[1],["After preview","Unavailable"]);
assert.deepEqual(lost[2],["Unselectable",9147]);
assert.ok(!JSON.stringify(lost).includes("Detached"));
const note = H.warning({gate:{reason:"Review only.",context_check:{rejoined_core_voxels:6376,
              other_core_voxels:240}}},false);
assert.match(note.title,/Bypass/);
assert.ok(note.text.includes("6,376") && note.text.includes("240") && note.detail==="Review only.");
assert.match(H.warning({gate:{reason:"Unrelated",context_check:{other_core_voxels:7}}},false).title,/Bypass/);
assert.match(H.warning({gate:{reason:"Bypass",context_check:null}},false).title,/unchecked/);
assert.match(H.warning({gate:{reason:"Bypass"}},false).title,/unknown/);
assert.match(H.warning({gate:{context_check:{rejoined_core_voxels:0,other_core_voxels:0}}},false).title,/Limited/);
assert.match(H.warning(info,true).text,/remove the seed/);
console.log("399 physical pixel centers, ruler lengths, nearest seam, overlays, seed loss, bypass and decision gates passed.");
