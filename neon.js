// Photo -> coloured polygon lines. All coordinates are work-image pixels.
import Delaunator from './vendor/delaunator/delaunator.js';
import * as ort from './vendor/ort/ort.wasm.min.mjs';

ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = 1;

/* ---------- cut the subject out of the background ---------- */
let session;
export async function cutout(canvas){
  session ||= await ort.InferenceSession.create(new URL('./models/u2netp.onnx', import.meta.url).href);
  const S = 320, c = document.createElement('canvas'); c.width = c.height = S;
  const g = c.getContext('2d', {willReadFrequently:true}); g.drawImage(canvas, 0, 0, S, S);
  const d = g.getImageData(0,0,S,S).data, x = new Float32Array(3*S*S);
  let max = 1; for (let i=0;i<d.length;i+=4) max = Math.max(max, d[i], d[i+1], d[i+2]);
  const mean = [.485,.456,.406], std = [.229,.224,.225];
  for (let i=0;i<S*S;i++) for (let k=0;k<3;k++) x[k*S*S+i] = (d[i*4+k]/max - mean[k]) / std[k];
  const out = await session.run({[session.inputNames[0]]: new ort.Tensor('float32', x, [1,3,S,S])});
  const p = out[session.outputNames[0]].data;
  let lo = 1e9, hi = -1e9; for (const v of p){ lo = Math.min(lo,v); hi = Math.max(hi,v); }
  const img = g.createImageData(S,S);
  for (let i=0;i<S*S;i++){ img.data[i*4] = 255*(p[i]-lo)/(hi-lo || 1); img.data[i*4+3] = 255; }
  g.putImageData(img,0,0);
  const big = document.createElement('canvas'); big.width = canvas.width; big.height = canvas.height;
  const bg = big.getContext('2d', {willReadFrequently:true}); bg.drawImage(c, 0, 0, big.width, big.height);
  const r = bg.getImageData(0,0,big.width,big.height).data, mask = new Uint8Array(big.width*big.height);
  let n = 0; for (let i=0;i<mask.length;i++) n += mask[i] = r[i*4] > 120 ? 1 : 0;
  return {mask, share: n/mask.length};
}

/* ---------- face landmarks ---------- */
let mesh, found = [];
export async function faces(canvas){
  if (!mesh){
    mesh = new window.FaceMesh({locateFile: f => new URL('./vendor/face/'+f, import.meta.url).href});
    mesh.setOptions({maxNumFaces:4, refineLandmarks:false, minDetectionConfidence:.5, selfieMode:false});
    mesh.onResults(r => found = r.multiFaceLandmarks || []);
    await mesh.initialize();
  }
  mesh.reset(); found = [];
  await mesh.send({image: canvas});
  const W = canvas.width, H = canvas.height;
  return found.map(f => f.map(p => [p.x*W, p.y*H, p.z*W]));
}

const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const PARTS = [   // [role, closed, landmark numbers]
  ['eye',1,[33,160,158,133,153,144]], ['eye',1,[362,385,387,263,373,380]],
  ['brow',0,[70,63,105,66,107]], ['brow',0,[336,296,334,293,300]],
  ['lip',1,[61,39,37,0,267,269,291,405,314,17,84,181]], ['lip',0,[61,81,13,311,291]],
  ['skin',0,[168,197,5,4]], ['skin',0,[98,97,2,326,327]], ['skin',0,[193,122,198,129,98]], ['skin',0,[417,351,420,358,327]]];
const FACETS = [[10,151,9],[67,151,297],[54,67],[284,297],[54,105,151,334,284],[234,117,101,129],[454,346,330,358],
  [101,61],[330,291],[117,58,61],[346,288,291],[61,150,17,379,291],[58,101],[288,330],[150,152,379],[17,152],[33,234],[263,454]];

/* ---------- small image helpers ---------- */
function lab(data, n){
  const L = new Float32Array(n*3), f = t => t > .008856 ? Math.cbrt(t) : 7.787*t + 16/116;
  const lin = new Float32Array(256).map((_,i) => { const v = i/255; return v <= .04045 ? v/12.92 : ((v+.055)/1.055)**2.4; });
  for (let i=0;i<n;i++){
    const r = lin[data[i*4]], g = lin[data[i*4+1]], b = lin[data[i*4+2]];
    const x = f((r*.4124+g*.3576+b*.1805)/.95047), y = f(r*.2126+g*.7152+b*.0722), z = f((r*.0193+g*.1192+b*.9505)/1.08883);
    L[i*3] = 116*y-16; L[i*3+1] = 500*(x-y); L[i*3+2] = 200*(y-z);
  }
  return L;
}
const inPoly = (x,y,p) => { let c = false; for (let i=0,j=p.length-1;i<p.length;j=i++)
  if ((p[i][1]>y) !== (p[j][1]>y) && x < (p[j][0]-p[i][0])*(y-p[i][1])/(p[j][1]-p[i][1])+p[i][0]) c = !c; return c; };
function paint(label, W, H, poly, v, mask){
  const xs = poly.map(p=>p[0]), ys = poly.map(p=>p[1]);
  for (let y=Math.max(0,Math.floor(Math.min(...ys))); y<Math.min(H,Math.max(...ys)); y++)
    for (let x=Math.max(0,Math.floor(Math.min(...xs))); x<Math.min(W,Math.max(...xs)); x++)
      if (inPoly(x+.5,y+.5,poly)){ label[y*W+x] = v; if (mask) mask[y*W+x] = 1; }
}

function blur(a, W, H, r){
  const out = new Float32Array(a.length), tmp = new Float32Array(a.length);
  for (const [src,dst,dx,dy] of [[a,tmp,1,0],[tmp,out,0,1]]) for (let y=0;y<H;y++) for (let x=0;x<W;x++) for (let c=0;c<3;c++){
    let s = 0; for (let k=-r;k<=r;k++) s += src[(Math.min(H-1,Math.max(0,y+k*dy))*W+Math.min(W-1,Math.max(0,x+k*dx)))*3+c];
    dst[(y*W+x)*3+c] = s/(2*r+1); }
  return out;
}
// each pixel takes the most common label around it, which smooths ragged borders
function calm(label, W, H, FACE){
  for (let pass=0;pass<2;pass++){
    const old = label.slice();
    for (let y=0;y<H;y++) for (let x=0;x<W;x++){
      const i = y*W+x; if (old[i]<0 || old[i]>=FACE) continue;
      const seen = new Map(); let best = old[i], top = 0;
      for (let v=-6;v<=6;v+=2) for (let u=-6;u<=6;u+=2){
        if (x+u<0||y+v<0||x+u>=W||y+v>=H) continue; const k = old[(y+v)*W+x+u]; if (k<0||k>=FACE) continue;
        const c = (seen.get(k)||0)+1; seen.set(k,c); if (c>top){ top=c; best=k; } }
      label[i] = best;
    }
  }
}

/* ---------- regions of similar colour ---------- */
function regions(L, W, H, label, target){
  const n = W*H, free = i => label[i] === -2;                 // -2 = still to be grouped
  const step = Math.max(8, Math.round(Math.sqrt(n/1100))), seeds = [];
  for (let y=step>>1;y<H;y+=step) for (let x=step>>1;x<W;x+=step) if (free(y*W+x)) seeds.push([L[(y*W+x)*3],L[(y*W+x)*3+1],L[(y*W+x)*3+2],x,y]);
  const sp = new Int32Array(n).fill(-1), dist = new Float32Array(n);
  for (let it=0;it<5;it++){
    dist.fill(1e12);
    seeds.forEach((s,k) => { for (let y=Math.max(0,s[4]-step|0);y<Math.min(H,s[4]+step);y++) for (let x=Math.max(0,s[3]-step|0);x<Math.min(W,s[3]+step);x++){
      const i = y*W+x; if (!free(i)) continue;
      const d = (L[i*3]-s[0])**2+(L[i*3+1]-s[1])**2+(L[i*3+2]-s[2])**2 + ((x-s[3])**2+(y-s[4])**2)*(144/(step*step));
      if (d < dist[i]){ dist[i] = d; sp[i] = k; } } });
    const sum = seeds.map(() => [0,0,0,0,0,0]);
    for (let i=0;i<n;i++) if (sp[i]>=0){ const s = sum[sp[i]]; s[0]+=L[i*3]; s[1]+=L[i*3+1]; s[2]+=L[i*3+2]; s[3]+=i%W; s[4]+=i/W|0; s[5]++; }
    sum.forEach((s,k) => { if (s[5]) seeds[k] = s.slice(0,5).map(v => v/s[5]); });
  }
  // merge the most alike neighbours until only the main shapes are left
  const R = seeds.map(() => ({n:0, c:[0,0,0], near:new Set()}));
  for (let i=0;i<n;i++) if (sp[i]>=0){ const r = R[sp[i]]; r.n++; for (let k=0;k<3;k++) r.c[k] += L[i*3+k];
    for (const j of [i%W < W-1 ? i+1 : -1, i+W < n ? i+W : -1]) if (j>=0 && sp[j]>=0 && sp[j]!==sp[i]){ r.near.add(sp[j]); R[sp[j]].near.add(sp[i]); } }
  R.forEach(r => { if (r.n) r.c = r.c.map(v => v/r.n); });
  const parent = R.map((_,i) => i), find = i => parent[i]===i ? i : parent[i] = find(parent[i]);
  let count = R.filter(r => r.n).length;
  const minSize = n/700, cost = (a,b) => {
    const A = R[a], B = R[b], d = Math.hypot((A.c[0]-B.c[0])*.9, (A.c[1]-B.c[1])*1.4, (A.c[2]-B.c[2])*1.4);
    return d * Math.sqrt(Math.min(A.n,B.n)) * (Math.min(A.n,B.n) < minSize ? .05 : 1); };
  while (count > target){
    let best = 1e12, a = -1, b = -1;
    for (let i=0;i<R.length;i++) if (R[i].n && find(i)===i) for (const j of R[i].near){ const q = find(j); if (q===i) continue; const c = cost(i,q); if (c<best){ best=c; a=i; b=q; } }
    if (a<0) break;
    const A = R[a], B = R[b], t = A.n+B.n; A.c = A.c.map((v,k) => (v*A.n+B.c[k]*B.n)/t); A.n = t;
    B.near.forEach(j => A.near.add(j)); parent[b] = a; count--;
  }
  for (let i=0;i<n;i++) if (free(i)) label[i] = sp[i]>=0 ? find(sp[i]) : -1;
}

/* ---------- borders between labels, as shared straight-edged chains ---------- */
function chains(label, W, H){
  const V = W+1, at = (x,y) => x<0||y<0||x>=W||y>=H ? -1 : label[y*W+x], adj = new Map();
  const link = (a,b,l,r) => { const e = {a,b,l,r,used:false};
    (adj.get(a) || adj.set(a,[]).get(a)).push(e); (adj.get(b) || adj.set(b,[]).get(b)).push(e); };
  for (let y=0;y<=H;y++) for (let x=0;x<=W;x++){
    if (y<H){ const l = at(x-1,y), r = at(x,y); if (l!==r) link(y*V+x, (y+1)*V+x, l, r); }
    if (x<W){ const l = at(x,y-1), r = at(x,y); if (l!==r) link(y*V+x, y*V+x+1, l, r); }
  }
  const out = [];
  const walk = (start, e) => { const pts = [start]; let v = start; const {l,r} = e;
    while (e && !e.used){ e.used = true; v = e.a===v ? e.b : e.a; pts.push(v); const next = adj.get(v); if (next.length!==2) break; e = next.find(q => !q.used); }
    out.push({l, r, pts: pts.map(p => [p%V, p/V|0])}); };
  for (const [v,es] of adj) if (es.length!==2) for (const e of es) if (!e.used) walk(v,e);
  for (const [v,es] of adj) for (const e of es) if (!e.used) walk(v,e);
  return out;
}
function simplify(p, eps){
  if (p.length < 3) return p;
  const a = p[0], b = p[p.length-1], closed = a[0]===b[0] && a[1]===b[1];
  let far = 0, at = 0;
  for (let i=1;i<p.length-1;i++){
    const dx = b[0]-a[0], dy = b[1]-a[1], d = closed ? Math.hypot(p[i][0]-a[0],p[i][1]-a[1])
      : Math.abs(dx*(a[1]-p[i][1]) - dy*(a[0]-p[i][0])) / Math.hypot(dx,dy);
    if (d>far){ far=d; at=i; }
  }
  if (far <= eps) return [a,b];
  return simplify(p.slice(0,at+1),eps).slice(0,-1).concat(simplify(p.slice(at),eps));
}

/* ---------- colours: keep the hue, turn it up to neon ---------- */
function hsl([r,g,b]){ r/=255; g/=255; b/=255; const M = Math.max(r,g,b), m = Math.min(r,g,b), l = (M+m)/2, d = M-m;
  if (!d) return [0,0,l];
  const h = M===r ? ((g-b)/d+6)%6 : M===g ? (b-r)/d+2 : (r-g)/d+4;
  return [h*60, d/(1-Math.abs(2*l-1)), l]; }
function rgb(h,s,l){ const f = n => { const k = (n+h/30)%12; return l - s*Math.min(l,1-l)*Math.max(-1,Math.min(k-3,9-k,1)); }; return [f(0),f(8),f(4)]; }
const C = {hair:rgb(268,1,.63), skin:rgb(28,1,.6), white:rgb(218,1,.95), eye:rgb(145,1,.62), lip:rgb(345,1,.62), blue:rgb(218,1,.58), cyan:rgb(188,1,.59)};
function neonOf(mean){
  const [h,s,l] = hsl(mean);
  if (l < .24) return C.blue;
  if (h > 12 && h < 55 && s > .08 && l > .4) return rgb(l > .62 ? 46 : 33, 1, .6);   // cream and ginger fur, wood, stone                       // dark things
  if (s < .17) return l > .7 ? C.white : C.cyan;    // greys
  return rgb(h < 40 && h > 8 && l > .55 ? h+12 : h, 1, .6);
}

/* ---------- the whole drawing ---------- */
export function draw({data, W, H, mask, found, detail, pet}){
  const n = W*H, L = lab(data, n), soft = blur(L, W, H, 4), label = new Int32Array(n), cut = !!mask;
  mask = mask ? mask.slice() : new Uint8Array(n).fill(1);
  for (let i=0;i<n;i++) label[i] = mask[i] ? -2 : -1;
  const FACE = 1e6, lines = [], facets = [];
  const add = (pts, col, closed) => { for (let i=0;i<pts.length-(closed?0:1);i++) lines.push([pts[i], pts[(i+1)%pts.length], col]); };
  found = found.map(f => f.map((p,i) => OVAL.includes(i) && p[1] < f[168][1] ? [p[0], p[1]-(f[168][1]-p[1])*.14, p[2]] : p));
  found.forEach((f,i) => paint(label, W, H, OVAL.map(k => f[k]), FACE+i, mask));
  const spread = detail/100;                        // 0 = few polygons, 1 = many
  regions(soft, W, H, label, Math.round(9 + spread*42));
  calm(label, W, H, FACE);

  const info = new Map();
  for (let i=0;i<n;i++){ const k = label[i]; if (k<0) continue;
    let r = info.get(k); if (!r) info.set(k, r = {n:0, c:[0,0,0], x:0, y:0});
    r.n++; r.x += i%W; r.y += i/W|0; for (let j=0;j<3;j++) r.c[j] += data[i*4+j]; }
  info.forEach((r,k) => {
    r.x /= r.n; r.y /= r.n; const mean = r.c.map(v => v/r.n); r.col = k>=FACE ? C.skin : neonOf(mean);
    if (k<FACE) found.forEach(f => {                // hair: around the top of a face, and unlike its skin
      const fw = Math.abs(f[454][0]-f[234][0]), fh = f[152][1]-f[10][1], cheek = f[50].map(Math.round);
      const i = (cheek[1]*W+cheek[0])*4, [hh,,hl] = hsl(mean), [sh,,sl] = hsl([data[i],data[i+1],data[i+2]]);
      const near = Math.abs(r.x-f[1][0]) < fw*.95 && r.y > f[10][1]-fh*.75 && r.y < f[1][1];
      if (near && (hl < sl*.7 || Math.abs(hh-sh) > 30)) r.col = C.hair;
      else if (Math.abs(hh-sh) < 12 && Math.abs(hl-sl) < .16) r.col = C.skin;
    });
  });

  const eps = 9 - spread*6.5, all = chains(label, W, H), edge = new Map();
  for (const c of all){
    const pts = simplify(c.pts, eps), sides = [c.l, c.r].filter(k => k>=0);
    for (const k of sides) (edge.get(k) || edge.set(k,[]).get(k)).push(...pts);
    if (!sides.length || sides.some(k => k>=FACE)) continue;               // the face draws itself
    if (!cut && sides.length < 2) continue;
    const length = pts.reduce((s,p,i) => i ? s+Math.hypot(p[0]-pts[i-1][0], p[1]-pts[i-1][1]) : 0, 0);
    const loop = pts[0][0]===pts[pts.length-1][0] && pts[0][1]===pts[pts.length-1][1];
    if (loop && length < 40) continue;
    sides.sort((a,b) => info.get(a).n - info.get(b).n);
    add(pts, info.get(sides[0]).col);
  }

  // inner facets: a light triangle net inside each shape
  const step = Math.max(W,H) / (7 + spread*13);
  let seed = 7; const rand = () => (seed = seed*16807 % 2147483647) / 2147483647;
  info.forEach((r,k) => {
    if (k>=FACE) return;
    const pts = (edge.get(k)||[]).slice(), has = (x,y) => x>=0&&y>=0&&x<W&&y<H && label[(y|0)*W+(x|0)]===k;
    for (let y=step/2;y<H;y+=step) for (let x=step/2;x<W;x+=step){
      const px = x+(rand()-.5)*step*.7, py = y+(rand()-.5)*step*.7;
      if (has(px,py) && !pts.some(p => Math.hypot(p[0]-px,p[1]-py) < step*.55)) pts.push([px,py]); }
    if (pts.length<4) return;
    const t = Delaunator.from(pts).triangles, shared = new Map(), longest = new Set();
    for (let i=0;i<t.length;i+=3){
      const [a,b,c] = [t[i],t[i+1],t[i+2]].map(j => pts[j]);
      if (!has((a[0]+b[0]+c[0])/3, (a[1]+b[1]+c[1])/3)) continue;
      let top = 0, key;
      for (const [u,v] of [[t[i],t[i+1]],[t[i+1],t[i+2]],[t[i+2],t[i]]]){
        const id = u<v ? u+'_'+v : v+'_'+u, len = Math.hypot(pts[u][0]-pts[v][0], pts[u][1]-pts[v][1]);
        const e = shared.get(id) || shared.set(id,{u,v,count:0,len}).get(id); e.count++; if (len>top){ top=len; key=id; } }
      longest.add(key);
    }
    shared.forEach((e,id) => { const a = pts[e.u], b = pts[e.v];
      if (e.count===2 && !longest.has(id) && e.len < step*2.2 && has((a[0]+b[0])/2,(a[1]+b[1])/2)) facets.push([a,b,r.col]); });
  });

  found.forEach(f => {
    const P = ids => ids.map(i => [f[i][0], f[i][1]]);
    add(P(OVAL), C.skin, true);
    for (const [role,closed,ids] of PARTS) add(P(ids), role==='eye'?C.eye : role==='lip'?C.lip : role==='brow'?C.hair : C.skin, closed);
    for (const ids of FACETS) for (let i=0;i<ids.length-1;i++) facets.push([...P([ids[i],ids[i+1]]), C.skin]);
    for (const eye of [[33,160,158,133,153,144],[362,385,387,263,373,380]]){
      const p = P(eye), x = p.reduce((s,q)=>s+q[0],0)/6, y = p.reduce((s,q)=>s+q[1],0)/6, r = Math.hypot(p[3][0]-p[0][0],p[3][1]-p[0][1])*.17;
      add([...Array(6)].map((_,i) => [x+Math.cos(i*1.047)*r, y+Math.sin(i*1.047)*r]), C.eye, true);
    }
    glasses(L, W, H, f).forEach(pts => add(pts, C.white));
  });
  const eyes = pet ? petEyes(L, W, H, mask, label, FACE) : [];
  eyes.forEach(([pts]) => add(pts, C.eye, true));
  if (eyes.length){
    const [a,b] = eyes.map(([p]) => [(p[0][0]+p[3][0])/2, p[0][1]]), dx = b[0]-a[0], dy = b[1]-a[1];
    const at = (u,v) => [a[0]+dx*u-dy*v, a[1]+dy*u+dx*v];      // u along the eyes, v downwards
    // give the head its own clean facets instead of the fur patches
    const head = [[-.42,-.2],[0,-.55],[.5,-.45],[1,-.55],[1.42,-.2],[1.34,.62],[.88,1.3],[.12,1.3],[-.34,.62]].map(([u,v]) => at(u,v));
    for (const list of [lines, facets]){
      const kept = list.flatMap(l => list===lines && (l[2]===C.eye || l[2]===C.white) ? [l] : clipOut(l, head));
      list.length = 0; for (const l of kept) list.push(l);
    }
    add(head, rgb(46,1,.6), true);
    for (const [i,u,v] of [[1,0,0],[2,0,0],[2,1,0],[3,1,0],[0,0,0],[4,1,0],[8,0,0],[5,1,0],[2,.5,.62],[8,.34,.62],[5,.66,.62],[7,.5,.95],[6,.5,.95]]) facets.push([head[i], at(u,v), rgb(46,1,.6)]);
    eyes.forEach(([p]) => add([[(p[0][0]+p[3][0])/2, p[1][1]], [(p[0][0]+p[3][0])/2, p[4][1]]], C.eye));
    add([at(.34,.62), at(.66,.62), at(.5,.82)], C.lip, true);
    add([at(.3,1.05), at(.5,.95), at(.7,1.05)], C.skin); add([at(.5,.82), at(.5,.95)], C.skin);
    for (const [u,s] of [[.28,-1],[.72,1]]) for (const v of [-.1,.08,.26]) add([at(u,.82+v*.3), at(u+s*.75,.8+v)], C.white);
  }
  return {lines, facets, mask, height: heights(mask, W, H, found, cut, L)};
}

// the parts of a segment that lie outside a shape
function clipOut([p,q,col], poly){
  const n = Math.max(1, Math.ceil(Math.hypot(q[0]-p[0], q[1]-p[1])/3)), out = [];
  const at = t => [p[0]+(q[0]-p[0])*t, p[1]+(q[1]-p[1])*t];
  let from = null;
  for (let i=0;i<n;i++){
    const inside = inPoly(...at((i+.5)/n), poly);
    if (!inside && from===null) from = i/n;
    if (inside && from!==null){ out.push([at(from), at(i/n), col]); from = null; }
  }
  if (from!==null) out.push([at(from), q, col]);
  return out;
}

function petEyes(L, W, H, mask, label, FACE){
  const n = W*H, sum = new Float64Array((W+1)*(H+1)), R = Math.round(W/20);
  for (let y=0;y<H;y++){ let row = 0; for (let x=0;x<W;x++){ row += L[(y*W+x)*3]; sum[(y+1)*(W+1)+x+1] = sum[y*(W+1)+x+1]+row; } }
  const spots = [];
  for (const drop of [10,17,24]){
    const dark = new Uint8Array(n), seen = new Uint8Array(n);
    for (let y=0;y<H;y++) for (let x=0;x<W;x++){
      const i = y*W+x, a = Math.max(0,x-R), b = Math.min(W,x+R), c = Math.max(0,y-R), d = Math.min(H,y+R);
      const mean = (sum[d*(W+1)+b]-sum[c*(W+1)+b]-sum[d*(W+1)+a]+sum[c*(W+1)+a])/((b-a)*(d-c));
      dark[i] = mask[i] && label[i] < FACE && mean > 45 && L[i*3] < mean-drop ? 1 : 0;       // only on light fur or skin
    }
    for (let s=0;s<n;s++){
      if (!dark[s] || seen[s]) continue;
      const q = [s]; seen[s] = 1; let x0=W, x1=0, y0=H, y1=0, sx=0, sy=0;
      for (let h=0;h<q.length;h++){ const i=q[h], x=i%W, y=i/W|0; x0=Math.min(x0,x); x1=Math.max(x1,x); y0=Math.min(y0,y); y1=Math.max(y1,y); sx+=x; sy+=y;
        for (const j of [x>0?i-1:-1, x<W-1?i+1:-1, i-W, i+W]) if (j>=0&&j<n&&dark[j]&&!seen[j]){ seen[j]=1; q.push(j); } }
      const w = x1-x0+1, h = y1-y0+1;
      if (q.length > n/3000 && q.length < n/300 && w < h*1.8 && h < w*1.8 && q.length > w*h*.5)
        spots.push({x:sx/q.length, y:sy/q.length, r:(w+h)/4, n:q.length});
    }
  }
  // the other eye: the patch that looks most like this one (or its mirror image), about level with it
  let best = null, score = .55;
  for (const e of spots){
    if (e.n < n/1500) continue;
    const r = e.r, at = (x,y) => L[(Math.min(H-1,Math.max(0,Math.round(y)))*W+Math.min(W-1,Math.max(0,Math.round(x))))*3];
    const patch = (cx,cy,flip) => { const v = []; for (let j=-4;j<=4;j++) for (let i=-4;i<=4;i++) v.push(at(cx+flip*i*r*.4, cy+j*r*.4));
      const m = v.reduce((s,q) => s+q,0)/v.length, d = Math.hypot(...v.map(q => q-m)) || 1; return v.map(q => (q-m)/d); };
    const one = patch(e.x,e.y,1);
    for (const side of [-1,1]) for (let dx=r*3.5;dx<=r*7;dx+=2) for (let dy=-dx*.3;dy<=dx*.3;dy+=2){
      const x = e.x+side*dx, y = e.y+dy, i = Math.round(y)*W+Math.round(x);
      if (x<0||y<0||x>=W||y>=H||!mask[i]||label[i]>=FACE||at(x,y)>at(x,y-r*1.8)-6) continue;          // darker than the fur above
      for (const flip of [1,-1]){ const two = patch(x,y,flip), c = one.reduce((s,q,k) => s+q*two[k], 0) + r/W*3;
        if (c > score){ score = c; best = [e, {x, y, r}].sort((p,q) => p.x-q.x); } }
    }
  }
  return (best||[]).map(e => [[...Array(6)].map((_,i) => [e.x+Math.cos(i*1.047)*e.r*1.15, e.y+Math.sin(i*1.047)*e.r*1.15])]);
}

// light areas fully enclosed by dark ones
function holes(keep, w, h){
  const seen = new Uint8Array(w*h), out = [];
  for (let s=0;s<w*h;s++){
    if (keep[s] >= 0 || seen[s]) continue;
    const q = [s]; seen[s] = 1; let open = false;
    for (let n=0;n<q.length;n++){ const i=q[n], x=i%w, y=i/w|0; if (!x||!y||x===w-1||y===h-1) open = true;
      for (const j of [x>0?i-1:-1, x<w-1?i+1:-1, i-w, i+w]) if (j>=0&&j<w*h&&keep[j]<0&&!seen[j]){ seen[j]=1; q.push(j); } }
    if (!open) out.push(q);
  }
  return out;
}
function hull(points){
  points.sort((a,b) => a[0]-b[0] || a[1]-b[1]);
  const half = list => { const h = []; for (const p of list){ while (h.length>1){ const [a,b] = h.slice(-2);
    if ((b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) > 0) break; h.pop(); } h.push(p); } return h.slice(0,-1); };
  return half(points).concat(half(points.slice().reverse()));
}

// dark frames that span the eyes
function glasses(L, W, H, f){
  const fw = Math.abs(f[454][0]-f[234][0]), x0 = Math.max(0, f[234][0]|0), x1 = Math.min(W, (f[454][0]-fw*.02)|0);
  const y0 = Math.max(0, (f[105][1]-fw*.03)|0), y1 = Math.min(H, f[4][1]|0);
  const skin = L[((f[50][1]|0)*W+(f[50][0]|0))*3], bw = x1-x0, bh = y1-y0;
  if (bw < 40 || bh < 10) return [];
  const dark = new Int32Array(bw*bh);
  for (let y=0;y<bh;y++) for (let x=0;x<bw;x++) dark[y*bw+x] = L[((y+y0)*W+x+x0)*3] < skin*.4 ? 1 : 0;
  const seen = new Uint8Array(bw*bh), keep = new Int32Array(bw*bh).fill(-1);
  let any = false;
  for (let s=0;s<bw*bh;s++){
    if (!dark[s] || seen[s]) continue;
    const q = [s]; seen[s] = 1; let min = bw, max = 0;
    for (let h=0;h<q.length;h++){ const i = q[h], x = i%bw, y = i/bw|0; min = Math.min(min,x); max = Math.max(max,x);
      for (const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]]){ const u = x+dx, v = y+dy, j = v*bw+u;
        if (u>=0&&v>=0&&u<bw&&v<bh&&dark[j]&&!seen[j]){ seen[j]=1; q.push(j); } } }
    if (max-min > fw*.34 && q.length > fw*.6){ any = true; q.forEach(i => keep[i] = 0); }
  }
  if (!any) return [];
  const lenses = holes(keep, bw, bh).filter(q => q.length > fw*fw*.025).sort((a,b) => b.length-a.length).slice(0,2);
  if (lenses.length === 2){
    const shapes = lenses.map(q => hull(q.map(i => [i%bw+x0, (i/bw|0)+y0]))).sort((a,b) => a[0][0]-b[0][0]);
    const mid = [[33,133],[362,263]].map(([a,b]) => [(f[a][0]+f[b][0])/2, (f[a][1]+f[b][1])/2]);
    const area = h => Math.abs(h.reduce((s,p,i) => { const q = h[(i+1)%h.length]; return s + p[0]*q[1]-q[0]*p[1]; }, 0));
    const best = area(shapes[0]) >= area(shapes[1]) ? 0 : 1;
    shapes[1-best] = shapes[best].map(([x,y]) => [mid[1-best][0]-(x-mid[best][0]), mid[1-best][1]+(y-mid[best][1])]);
    const out = [];
    for (const h of shapes){
      const cx = h.reduce((s,p) => s+p[0],0)/h.length, cy = h.reduce((s,p) => s+p[1],0)/h.length;
      const ring = simplify(h.concat([h[0]]), 2), rim = ring.map(([x,y]) => [cx+(x-cx)*1.16, cy+(y-cy)*1.2]);
      out.push(ring, rim);
    }
    const [a,b] = [out[1], out[3]], right = a.reduce((m,p) => p[0]>m[0]?p:m), left = b.reduce((m,p) => p[0]<m[0]?p:m);
    out.push([right, left]);
    return out;
  }
  return chains(keep, bw, bh).map(c => simplify(c.pts, 3).map(p => [p[0]+x0, p[1]+y0]))
    .filter(p => p.reduce((s,q,i) => i ? s+Math.hypot(q[0]-p[i-1][0], q[1]-p[i-1][1]) : 0, 0) > fw*.45);
}

// how far each pixel comes forward: a soft bulge for the subject, real relief for faces
function heights(mask, W, H, found, cut, L){
  const n = W*H, z = new Float32Array(n);
  if (cut){
    for (let i=0;i<n;i++) z[i] = mask[i] ? 1e6 : 0;
    const pass = (from, to, by, dx) => { for (let y=from;y!==to;y+=by) for (let k=0;k<W;k++){ const x = by>0 ? k : W-1-k, i = y*W+x; if (!z[i]) continue;
      for (const [a,b,c] of dx) { const u = x+a*by, v = y+b*by; if (u>=0&&v>=0&&u<W&&v<H) z[i] = Math.min(z[i], z[v*W+u]+c); } } };
    const near = [[-1,0,1],[0,-1,1],[-1,-1,1.41],[1,-1,1.41]];
    pass(0,H,1,near); pass(H-1,-1,-1,near);
    const R = Math.min(W,H)*.16;
    for (let i=0;i<n;i++){ const t = Math.min(z[i],R)/R; z[i] = Math.sqrt(t*(2-t))*R*.75; }
  } else for (let i=0;i<n;i++) z[i] = ((i/W|0)/H)**2 * Math.min(W,H)*.22;     // scenes: the bottom is nearer
  for (const f of found){
    const pts = f.map(p => [p[0],p[1]]), t = Delaunator.from(pts).triangles;
    const nose = z[(f[1][1]|0)*W+(f[1][0]|0)] || 0, rim = OVAL.reduce((s,i) => s+f[i][2], 0)/OVAL.length;
    for (let i=0;i<t.length;i+=3){
      const a = f[t[i]], b = f[t[i+1]], c = f[t[i+2]], d = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]); if (!d) continue;
      for (let y=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1])));y<=Math.min(H-1,Math.max(a[1],b[1],c[1]));y++)
        for (let x=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0])));x<=Math.min(W-1,Math.max(a[0],b[0],c[0]));x++){
          const u = ((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d, v = ((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d;
          if (u>=-.01 && v>=-.01 && u+v<=1.01) z[y*W+x] = Math.max(z[y*W+x], nose + (rim - (u*a[2]+v*b[2]+(1-u-v)*c[2]))*.9);
        }
    }
  }
  const tmp = new Float32Array(n), r = 3;           // smooth out steps
  for (const [a,b,dx,dy] of [[z,tmp,1,0],[tmp,z,0,1]]) for (let y=0;y<H;y++) for (let x=0;x<W;x++){
    let s = 0; for (let k=-r;k<=r;k++) s += a[Math.min(H-1,Math.max(0,y+k*dy))*W+Math.min(W-1,Math.max(0,x+k*dx))]; b[y*W+x] = s/(2*r+1); }
  return z;
}
