const CACHE = 'neon-app-v8';
const FILES = ['./', 'app.js', 'eye-apple-180.png', 'eye-192.png', 'eye-512.png', 'eye-maskable-512.png', 'index.html', 'manifest.webmanifest', 'models/u2netp.onnx', 'neon.js', 'vendor/delaunator/delaunator.js', 'vendor/delaunator/orient2d.js', 'vendor/delaunator/util.js', 'vendor/face/face_mesh.binarypb', 'vendor/face/face_mesh.js', 'vendor/face/face_mesh_solution_packed_assets.data', 'vendor/face/face_mesh_solution_packed_assets_loader.js', 'vendor/face/face_mesh_solution_simd_wasm_bin.data', 'vendor/face/face_mesh_solution_simd_wasm_bin.js', 'vendor/face/face_mesh_solution_simd_wasm_bin.wasm', 'vendor/lines/LineMaterial.js', 'vendor/lines/LineSegments2.js', 'vendor/lines/LineSegmentsGeometry.js', 'vendor/ort/ort-wasm-simd-threaded.mjs', 'vendor/ort/ort-wasm-simd-threaded.wasm', 'vendor/ort/ort.wasm.min.mjs', 'vendor/three/three.module.js'];
// keep a full copy so it works without a connection
self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES.map(f => new Request(f, {cache:'reload'})))).then(() => self.skipWaiting())));
// only clear old Neon caches: other apps share this domain
self.addEventListener('activate', e => e.waitUntil(caches.keys()
  .then(keys => Promise.all(keys.filter(k => k.startsWith('neon-app-') && k !== CACHE).map(k => caches.delete(k))))
  .then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  const big = /\/(vendor|models)\//.test(req.url);
  e.respondWith(caches.open(CACHE).then(async c => {
    const hit = await c.match(req, {ignoreSearch:true});
    if (big && hit) return hit;                                  // large files: cache first
    try { const res = await fetch(req); if (res.ok) c.put(req, res.clone()); return res; }
    catch (err) { if (hit) return hit; throw err; }
  }));
});
