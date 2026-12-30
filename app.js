import * as THREE from 'three';
import {LineSegments2} from './vendor/lines/LineSegments2.js';
import {LineSegmentsGeometry} from './vendor/lines/LineSegmentsGeometry.js';
import {LineMaterial} from './vendor/lines/LineMaterial.js';
import {cutout, faces, draw} from './neon.js';

const $ = id => document.getElementById(id), BG = 0x050410;
const T = {
  en:{camera:'🤳 Selfie', rear:'📷 Scene', gallery:'🖼️ Photo', save:'⤓ Save', share:'Share', back:'Whole scene', pet:'🐾 Pet in photo', detail:'Detail', start:'Take a photo or choose one.\nIt stays on your phone.',
      message:'Turn your photos into neon lines with Neon:', wa:'Share Neon on WhatsApp',
      info:'Help', help:'Turn a photo into neon lines.\n\n• 🤳 Selfie: front camera.\n• 📷 Scene: back camera, draws everything you see.\n• 🖼️ Photo: pick one from your gallery.\n• Drag to turn it, pinch to zoom, double tap to reset.\n• Detail: fewer or more polygons.\n• 🐾 Pet in photo: draws your pet’s face. Turn it on only if there is a pet.\n• Whole scene: keeps the background too.\n• ⤓ Save or Share the image.\n\nYour photos never leave your phone.',
      cut:'Cutting out the subject…', face:'Looking for faces…', lines:'Drawing the lines…', fail:'That photo could not be opened. Try another one.',
      noface:'Face finder unavailable: drawn by shapes only.', nocut:'Cut-out unavailable: the whole photo is drawn.', drag:'Drag to turn · pinch to zoom'},
  es:{camera:'🤳 Selfie', rear:'📷 Escena', gallery:'🖼️ Foto', save:'⤓ Guardar', share:'Compartir', back:'Escena completa', pet:'🐾 Hay mascota', detail:'Detalle', start:'Haz una foto o elige una.\nNo sale de tu móvil.',
      message:'Convierte tus fotos en líneas de neón con Neon:', wa:'Compartir Neon por WhatsApp',
      info:'Ayuda', help:'Convierte una foto en líneas de neón.\n\n• 🤳 Selfie: cámara delantera.\n• 📷 Escena: cámara trasera, dibuja todo lo que ves.\n• 🖼️ Foto: elige una de tu galería.\n• Arrastra para girar, pellizca para acercar, doble toque para volver.\n• Detalle: menos o más polígonos.\n• 🐾 Hay mascota: dibuja la cara de tu mascota. Actívalo solo si hay una.\n• Escena completa: dibuja también el fondo.\n• ⤓ Guarda o comparte la imagen.\n\nTus fotos no salen de tu móvil.',
      cut:'Recortando…', face:'Buscando caras…', lines:'Dibujando las líneas…', fail:'No se pudo abrir esa foto. Prueba con otra.',
      noface:'Sin detector de caras: solo formas.', nocut:'Sin recorte: se dibuja la foto entera.', drag:'Arrastra para girar · pellizca para acercar'}
};
let lang = navigator.language.startsWith('es') ? 'es' : 'en';
try { lang = localStorage.getItem('neon-lang') || lang; } catch {}
const tr = k => T[lang][k];
let savedPet = false;
try { savedPet = localStorage.getItem('neon-pet') === '1'; } catch {}

const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setClearColor(BG); $('stage').append(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(24, 1, 1, 20000);
const art = new THREE.Group(); scene.add(art);
const bold = new LineMaterial({linewidth:2, vertexColors:true}), thin = new LineMaterial({linewidth:1, vertexColors:true});
const fill = new THREE.MeshBasicMaterial({color:BG, side:THREE.DoubleSide, polygonOffset:true, polygonOffsetFactor:2, polygonOffsetUnits:4});

let photo = null, W = 1, H = 1, zoom = 1, rx = 0, ry = 0, touched = false, useBack = false, usePet = savedPet, busy = false, queued = false;

function size(){
  const w = $('stage').clientWidth, h = $('stage').clientHeight, pr = Math.min(devicePixelRatio, 2);
  renderer.setPixelRatio(pr); renderer.setSize(w, h); camera.aspect = w/h; camera.updateProjectionMatrix();
  bold.resolution.set(w, h); thin.resolution.set(w, h);
}
new ResizeObserver(size).observe($('stage'));
renderer.setAnimationLoop(t => {
  if (!touched){ ry = Math.sin(t/1600)*.22; rx = Math.sin(t/2300)*.05; }
  art.rotation.set(rx, ry, 0);
  const k = Math.tan(camera.fov*Math.PI/360)*2;
  camera.position.z = Math.max(H, W/camera.aspect) / k * 1.06 / zoom; camera.far = camera.position.z+4000; camera.updateProjectionMatrix();
  renderer.render(scene, camera);
});

function build(r){
  art.children.splice(0).forEach(o => { art.remove(o); o.geometry.dispose(); });
  const h = (x,y) => r.height[Math.min(H-1,Math.max(0,y|0))*W+Math.min(W-1,Math.max(0,x|0))];
  const P = (x,y,lift=0) => [x-W/2, H/2-y, h(x,y)+lift];
  const set = (list, material, dim) => {
    const pos = [], col = [];
    for (const [a,b,c] of list){
      const n = Math.max(1, Math.ceil(Math.hypot(b[0]-a[0], b[1]-a[1])/10));       // follow the surface
      for (let i=0;i<n;i++){
        for (const t of [i/n,(i+1)/n]) pos.push(...P(a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, 7));
        const k = new THREE.Color().setRGB(c[0]*dim, c[1]*dim, c[2]*dim, THREE.SRGBColorSpace);
        col.push(k.r,k.g,k.b,k.r,k.g,k.b);
      }
    }
    if (!pos.length) return;
    const g = new LineSegmentsGeometry(); g.setPositions(pos); g.setColors(col);
    const l = new LineSegments2(g, material); l.frustumCulled = false; art.add(l);
  };
  // dark surface that hides what is behind
  const s = 6, nx = Math.ceil(W/s), ny = Math.ceil(H/s), v = [], idx = [];
  for (let j=0;j<=ny;j++) for (let i=0;i<=nx;i++) v.push(...P(Math.min(i*s,W-1), Math.min(j*s,H-1), -1));
  for (let j=0;j<ny;j++) for (let i=0;i<nx;i++){ const a = j*(nx+1)+i, x = Math.min(W-1,i*s+3), y = Math.min(H-1,j*s+3);
    if (r.mask[y*W+x]) idx.push(a,a+nx+1,a+1, a+1,a+nx+1,a+nx+2); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v,3)); g.setIndex(idx);
  art.add(new THREE.Mesh(g, fill));
  set(r.facets, thin, .72); set(r.lines, bold, 1);
}

const wait = () => new Promise(r => setTimeout(r, 30));
const say = m => $('msg').textContent = m;
async function make(){
  if (!photo) return;
  if (busy){ queued = true; return; }
  busy = true; const p = photo, notes = [];
  try {
    if (p.found === undefined){
      say(tr('face')); await wait();
      try { p.found = await faces(p.canvas); } catch (e){ console.warn(e); p.found = []; p.noface = true; }
    }
    if (p.cut === undefined && !useBack){
      say(tr('cut')); await wait();
      try { const c = await cutout(p.canvas); p.cut = c.share > .04 && c.share < .93 ? c.mask : null; }
      catch (e){ console.warn(e); p.cut = null; p.nocut = true; }
    }
    say(tr('lines')); await wait();
    W = p.canvas.width; H = p.canvas.height;
    const data = p.canvas.getContext('2d').getImageData(0,0,W,H).data;
    const r = draw({data, W, H, mask: useBack ? null : p.cut, found: p.found, detail: +$('detail').value, pet: usePet});
    build(r);
    if (p.noface) notes.push(tr('noface')); if (p.nocut) notes.push(tr('nocut'));
    say(notes.join(' ') || tr('drag'));
    $('save').disabled = $('share').disabled = false;
    document.body.dataset.ready = '1';
  } catch (e){ console.error(e); say(tr('fail')); }
  busy = false;
  if (queued){ queued = false; make(); }
}

async function open(file){
  try {
    const img = await createImageBitmap(file, {imageOrientation:'from-image'});
    const k = Math.min(1, 720/Math.max(img.width, img.height)), c = document.createElement('canvas');
    c.width = Math.round(img.width*k); c.height = Math.round(img.height*k);
    c.getContext('2d', {willReadFrequently:true}).drawImage(img, 0, 0, c.width, c.height);
    photo = {canvas:c}; zoom = 1; touched = false; delete document.body.dataset.ready;
    $('empty').hidden = true; make();
  } catch (e){ console.error(e); say(tr('fail')); }
}
const whole = on => { useBack = on; $('back').classList.toggle('on', on); };
// each camera button starts in the mode that suits it
for (const id of ['cam','camr','pick']) $(id).onchange = e => { if (e.target.files[0]){ if (id !== 'pick') whole(id === 'camr'); open(e.target.files[0]); } e.target.value = ''; };
$('rear').onclick = () => $('camr').click();
$('camera').onclick = () => $('cam').click();
$('gallery').onclick = () => $('pick').click();
$('detail').onchange = make;
$('pet').onclick = () => { usePet = !usePet; $('pet').classList.toggle('on', usePet); try { localStorage.setItem('neon-pet', usePet ? '1' : '0'); } catch {} make(); };
$('back').onclick = () => { useBack = !useBack; $('back').classList.toggle('on', useBack); make(); };

const shot = () => new Promise(done => {
  const w = $('stage').clientWidth, h = $('stage').clientHeight;
  renderer.setPixelRatio(Math.min(4, 2160/Math.max(w,h))); renderer.setSize(w,h); renderer.render(scene,camera);
  renderer.domElement.toBlob(b => { size(); done(new File([b], 'neon.png', {type:'image/png'})); });
});
function download(f){ const a = document.createElement('a'); a.href = URL.createObjectURL(f); a.download = f.name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
let still;
$('save').onclick = async () => download(await shot());
$('share').onclick = async () => { const f = await shot();
  if (navigator.canShare?.({files:[f]})) navigator.share({files:[f]}).catch(() => {}); else download(f); };

const pointers = new Map(); let gap = 0;
const el = renderer.domElement;
el.onpointerdown = e => { pointers.set(e.pointerId, e); el.setPointerCapture(e.pointerId); touched = true; gap = 0; };
el.onpointerup = el.onpointercancel = e => { pointers.delete(e.pointerId); gap = 0; };
el.onpointermove = e => {
  const old = pointers.get(e.pointerId); if (!old) return; pointers.set(e.pointerId, e);
  if (pointers.size === 2){ const [a,b] = [...pointers.values()], d = Math.hypot(a.clientX-b.clientX, a.clientY-b.clientY);
    if (gap) zoom = Math.min(5, Math.max(.5, zoom*d/gap)); gap = d; }
  else { ry = Math.min(.8, Math.max(-.8, ry+(e.clientX-old.clientX)*.006)); rx = Math.min(.5, Math.max(-.5, rx+(e.clientY-old.clientY)*.006)); }
};
el.onwheel = e => zoom = Math.min(5, Math.max(.5, zoom*(e.deltaY<0?1.1:.9)));
el.ondblclick = () => { touched = false; zoom = 1; };

const ES_FLAG = '<svg viewBox="0 0 40 40"><path fill="#c60b1e" d="M0 0h40v40H0z"/><path fill="#ffc400" d="M0 10h40v20H0z"/></svg>';
const GB_FLAG = '<svg viewBox="0 0 40 40"><path fill="#012169" d="M0 0h40v40H0z"/><path stroke="#fff" stroke-width="8" d="M0 0l40 40M40 0L0 40"/><path stroke="#c8102e" stroke-width="3" d="M0 0l40 40M40 0L0 40"/><path stroke="#fff" stroke-width="12" d="M20 0v40M0 20h40"/><path stroke="#c8102e" stroke-width="7" d="M20 0v40M0 20h40"/></svg>';
$('info').onclick = () => $('help').showModal();
function words(){
  document.documentElement.lang = lang;
  for (const k of ['camera','rear','gallery','save','share','back','pet']) $(k).textContent = tr(k);
  // same as Lines: on phones open the WhatsApp app itself, with no web page in between
  const wa = $('wa'), text = encodeURIComponent(tr('message') + ' ' + location.origin + location.pathname.replace(/index\.html$/, ''));
  if (/Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1)) wa.href = 'whatsapp://send?text=' + text;
  else { wa.href = 'https://web.whatsapp.com/send?text=' + text; wa.target = '_blank'; wa.rel = 'noopener'; }
  $('wa').setAttribute('aria-label', tr('wa'));
  $('dlabel').textContent = tr('detail'); $('empty').textContent = tr('start'); $('lang').innerHTML = lang === 'es' ? GB_FLAG : ES_FLAG; $('lang').setAttribute('aria-label', lang === 'es' ? 'English' : 'Español');
  $('info').setAttribute('aria-label', tr('info')); $('helptext').textContent = tr('help');
}
$('lang').onclick = () => { lang = lang === 'es' ? 'en' : 'es'; try { localStorage.setItem('neon-lang', lang); } catch {} words(); say(''); };
words(); size(); $('pet').classList.toggle('on', usePet);
navigator.serviceWorker?.register('sw.js').catch(() => {});
