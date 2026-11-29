/* Live dashboard for the nuScenes -> Autoware perception pipeline.
 * One WebSocket delivers: JSON state (~10 Hz), camera JPEG frames with overlays, and
 * occupancy grid PNGs. Everything below just draws what arrives. */
'use strict';

// ------------------------------------------------------------------ constants
const CSS = getComputedStyle(document.documentElement);
const css = (n) => CSS.getPropertyValue(n).trim();
const COL = {
  roi: css('--c-roi'), gt: css('--c-gt'), lifted: css('--c-lifted'), tracked: css('--c-tracked'),
  pred: css('--c-pred'), free: css('--c-free'), occ: css('--c-occ'), accent: css('--accent'),
  muted: css('--muted'), bad: css('--bad'),
};
// YOLOX seg16cls colour map (semseg_color_map.csv), class id -> rgb
const SEMSEG = [[0,0,0],[70,70,70],[150,150,150],[255,0,255],[250,170,30],[220,220,0],[220,20,60],
  [0,0,142],[220,20,60],[128,64,128],[244,35,232],[200,128,200],[10,0,10],[140,70,140],[107,142,35],[0,0,0]];
const BOX_EDGES = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];

const store = (() => {   // per-viewer preferences; works without storage too
  const mem = {};
  return {
    get(k, d) { try { const v = localStorage.getItem('nps.' + k); return v === null ? d : JSON.parse(v); } catch { return k in mem ? mem[k] : d; } },
    set(k, v) { mem[k] = v; try { localStorage.setItem('nps.' + k, JSON.stringify(v)); } catch { /* private mode */ } },
  };
})();

const CAM_LAYERS = [
  { id: 'rois', name: '2D boxes (YOLOX)', c: COL.roi, on: true },
  { id: 'gt', name: 'ground truth', c: COL.gt, on: true, dash: true },
  { id: 'lifted', name: 'lifted 3D', c: COL.lifted, on: true },
  { id: 'tracked', name: 'tracked', c: COL.tracked, on: false },
  { id: 'mask', name: 'semantic mask', c: '#8064a2', on: false },
  { id: 'labels', name: 'class labels', c: '#9aa7b5', on: true },
];
const BEV_LAYERS = [
  { id: 'grid', name: 'occupancy grid', c: COL.free, on: true },
  { id: 'gt', name: 'ground truth', c: COL.gt, on: true, dash: true },
  { id: 'lifted', name: 'lifted 3D', c: COL.lifted, on: true },
  { id: 'sigma', name: 'lifted uncertainty', c: '#2a7f86', on: false },
  { id: 'tracked', name: 'tracked + velocity', c: COL.tracked, on: true },
  { id: 'ids', name: 'track IDs', c: '#b58ad6', on: false },
  { id: 'pred', name: 'predicted paths', c: COL.pred, on: true },
  { id: 'fov', name: 'camera FoV', c: '#5b6b80', on: true },
];

// ------------------------------------------------------------------ pipeline stages (+ explanations)
const STAGES = [
  { id: 'replay', col: 0, row: 0, who: 'ros2 bag play', title: 'Sensor replay', stat: 'replay',
    io: [['out', '/sensing/camera/camera{0..5}/image_raw/compressed'], ['type', 'sensor_msgs/CompressedImage (JPEG)'],
         ['also', '/camera_info, /tf, /tf_static, /clock, /ground_truth/objects']],
    html: `<p>This is the "simulator". A nuScenes scene was converted once into a ROS 2 bag
      (<code>nuscenes_to_bag.py</code>); <code>ros2 bag play --clock</code> now publishes every message at the
      moment it was recorded, so the rest of the system cannot tell it from a real car.</p>
      <p><code>--clock</code> also publishes <code>/clock</code>; all nodes run with <code>use_sim_time</code>, so
      "now" means "the time in the recording". Pausing the bag pauses time for the whole system.</p>
      <h4>Why the cameras are not synchronised</h4>
      <p>nuScenes triggers each camera when the spinning LiDAR passes it, so the six images of one
      "frame" are up to ~50 ms apart. Watch the stamps in the camera tiles. Every later stage must
      handle this (the lifter does it by motion compensation). This is thesis RQ3.</p>
      <h4>Inspect</h4><pre>ros2 bag info ~/data/bags/scene-0061
ros2 topic hz /sensing/camera/camera0/image_raw/compressed
ros2 run tf2_tools view_frames</pre>` },
  { id: 'decompress', col: 1, row: 0, who: 'Autoware', aw: true, title: 'JPEG decompression', stat: 'decompress',
    io: [['package', 'autoware_image_transport_decompressor'], ['out', '/sensing/camera/camera{i}/image_raw'],
         ['type', 'sensor_msgs/Image (bgr8, 1600x900)']],
    html: `<p>Turns each JPEG back into raw pixels for the neural network. This is where the data
      volume explodes: 1600 x 900 x 3 bytes = 4.3 MB per image, ~300 MB/s for six cameras.</p>
      <p>That number is the core of the thesis: a central computer that receives raw pixels from many
      cameras saturates its memory bandwidth. Smart sensor nodes would send something much smaller
      (see the bandwidth table under Metrics).</p>
      <p class="live">The bandwidth shown on this stage is computed (width x height x 3 per received JPEG),
      not measured, because subscribing to 300 MB/s from Python would itself be the bottleneck.</p>` },
  { id: 'yolox', col: 2, row: 0, who: 'Autoware', aw: true, title: 'YOLOX detection', stat: 'yolox',
    io: [['package', 'autoware_tensorrt_yolox (6 nodes in one component container)'], ['in', '.../camera{i}/image_raw'],
         ['out', '/perception/object_recognition/detection/rois{i}'], ['out', '/perception/object_recognition/detection/mask{i}'],
         ['model', 'yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls (INT8 TensorRT)']],
    html: `<p>A single-stage CNN detector (YOLOX-s+) with an extra semantic-segmentation head, running
      on the GPU through TensorRT in INT8. Per image it outputs:</p>
      <ul><li><b>rois</b>: 2D boxes in pixels with a class (car, truck, bus, bicycle, motorbike,
      pedestrian, unknown) and a score. Type <code>tier4_perception_msgs/DetectedObjectsWithFeature</code>.</li>
      <li><b>mask</b>: one of 16 classes per pixel (road, sidewalk, vehicle, person, building, sky, ...)
      at 960 x 540. Autoware run-length encodes it: ~50 kB instead of 518 kB.</li></ul>
      <p>The image is letter-boxed to 960 x 960 for the network, so far-away objects become only a
      few pixels tall. That, not the 3D maths, limits long-range recall.</p>
      <p>The data age shown is the time <i>since capture</i>: replay + decompression + inference + transport.</p>
      <h4>Inspect</h4><pre>ros2 topic echo /perception/object_recognition/detection/rois0 --once
nvidia-smi  # GPU load of the 6 TensorRT engines
ros2 component list  # all perception nodes in one process</pre>` },
  { id: 'lifter', col: 3, row: 0, who: 'ours', title: '2D → 3D lifting', stat: 'lifter',
    io: [['node', 'camera_object_lifter.py'], ['in', 'rois{0..5}, camera_info, /tf'],
         ['out', '/perception/object_recognition/detection/objects'], ['type', 'autoware_perception_msgs/DetectedObjects (base_link)']],
    html: `<p>A 2D box says <i>in which direction</i> an object is, not how far. Assume the object stands on
      flat ground: the bottom-centre pixel of its box is where it touches the road.</p>
      <pre>d_cam = K^-1 [u, v, 1]          ray in camera frame
d     = R_base_cam d_cam        same ray in the car frame
s     = -c_z / d_z              c = camera position, ground is z = 0
p     = c + s d                 ground contact point</pre>
      <p>The centre is pushed half an object-depth further along the ray, size comes from a per-class
      prior, and orientation is assumed parallel to the ego car (flagged as untrustworthy).</p>
      <h4>Why far objects are bad</h4>
      <p>Distance r relates to the pixel row as r &asymp; f h / (v - v0). One pixel of error therefore
      moves the object by r&sup2; / (f h): ~5 cm at 10 m, ~1.3 m at 50 m (f &asymp; 1260 px, h &asymp; 1.5 m).
      This uncertainty is written into the covariance; enable "lifted uncertainty" in the BEV.</p>
      <h4>Six cameras, six timestamps</h4>
      <p>Each camera result is stored in the fixed <code>map</code> frame with the car pose of its own
      capture time. When the front camera arrives, all recent results are moved into the car frame at
      that instant (motion compensation) and duplicates from overlapping cameras are merged.</p>` },
  { id: 'tracker', col: 4, row: 0, who: 'Autoware', aw: true, title: 'Multi-object tracker', stat: 'tracker',
    io: [['package', 'autoware_multi_object_tracker'], ['in', 'detection/objects (channel camera_lifted)'],
         ['out', '/perception/object_recognition/tracking/objects'], ['type', 'autoware_perception_msgs/TrackedObjects (map)']],
    html: `<p>Connects detections over time. Each object gets a Kalman filter (a motion model per class:
      bicycle model for cars, constant velocity for pedestrians...). Every frame:</p>
      <ol><li><b>predict</b> every track to the new timestamp;</li>
      <li><b>associate</b> detections to tracks (gating + Hungarian-style assignment; we chose polar
      gating because camera range error is much larger than bearing error);</li>
      <li><b>update</b> matched tracks, <b>create</b> tracks for unmatched detections, <b>delete</b>
      tracks that have not been seen for a while.</li></ol>
      <p>Output: stable IDs, smoothed positions and, new compared to detections, a <b>velocity</b>.
      <code>config/tracker_input_channels.yaml</code> tells it not to trust our box sizes or orientation.</p>` },
  { id: 'predictor', col: 5, row: 0, who: 'ours', title: 'Motion prediction', stat: 'predictor',
    io: [['node', 'simple_predictor.py'], ['in', 'tracking/objects'],
         ['out', '/perception/object_recognition/objects'], ['type', 'autoware_perception_msgs/PredictedObjects']],
    html: `<p>Planning needs to know where objects <i>will be</i>. Autoware's real predictor
      (<code>map_based_prediction</code>) follows lanes of a Lanelet2 HD map; nuScenes has no such map, so
      this node extrapolates each track at constant velocity for 5 s (0.5 s steps).</p>
      <p><b>This topic is the main contract with planning.</b> Autoware's behaviour/motion planners
      subscribe to exactly <code>/perception/object_recognition/objects</code>.</p>` },
  { id: 'grid', col: 5, row: 1, who: 'ours', title: 'Occupancy grid', stat: 'grid',
    io: [['node', 'camera_occupancy_grid.py'], ['in', 'mask{0..5}, detection/objects, /tf'],
         ['out', '/perception/occupancy_grid_map/map'], ['type', 'nav_msgs/OccupancyGrid (map frame, 0.5 m)']],
    html: `<p>Planning's second perception input: which cells around the car are free, occupied or
      unknown. Autoware builds it from LiDAR; this node builds the same message from the semantic masks.</p>
      <ol><li><b>Inverse perspective mapping</b>: every mask pixel below the horizon is a ray that hits the
      ground at a known (x, y). Only valid for things that lie <i>on</i> the ground.</li>
      <li><b>Per image column</b>, from near to far: road/sidewalk pixels = free; the first obstacle pixel
      (vehicle, person, wall...) = where it touches the road = occupied; everything behind it is hidden
      = unknown. Lifted 3D boxes are added as occupied too.</li>
      <li><b>Bayes in log-odds</b>: each cell keeps l = log(p / (1-p)); free adds -0.4, occupied +0.85.
      The grid lives in the map frame, so it accumulates as the car drives, and slowly decays back to
      unknown so moving objects leave no permanent ghosts.</li></ol>
      <p>Metric to watch: <b>false free</b>, cells under a real object that the grid calls free. That is
      the error that makes planning drive into something.</p>` },
  { id: 'evaluator', col: 4, row: 1, who: 'ours', title: 'Evaluator', stat: 'evaluator',
    io: [['node', 'evaluator.py'], ['in', 'ground truth + lifted + tracked + grid'], ['out', '/evaluation/summary, ~/data/results/eval_*.csv']],
    html: `<p>At every annotated keyframe (2 Hz) the output of each stage closest in time is compared with
      the human-labelled nuScenes boxes. Both are moved into the map frame using the car pose at their
      own timestamps, then paired by Hungarian matching on BEV distance (gate 2 m + 5% of range).</p>
      <ul><li><b>recall</b>: matched ground truth / all ground truth within 50 m</li>
      <li><b>precision</b>: matched detections / all detections within 50 m</li>
      <li><b>error</b>: distance of matched pairs, per range bin</li></ul>
      <p>Ground truth excludes objects that are less than 40% visible and static objects (cones,
      barriers), because the detector is not trained on them.</p>` },
  { id: 'planning', col: 6, row: 0, sink: true, who: 'Autoware (not run here)', title: 'Planning & control',
    html: '' },
];

// Arrows: [from, to, stats key that tells whether data flows, label (cross-row arrows only)]
const ARROWS = [
  ['replay', 'decompress', 'replay'], ['decompress', 'yolox', 'decompress'],
  ['yolox', 'lifter', 'yolox'], ['lifter', 'tracker', 'lifter'],
  ['tracker', 'predictor', 'tracker'], ['predictor', 'planning', 'predictor'],
  ['yolox', 'grid', 'mask', 'masks'], ['lifter', 'grid', 'lifter', '3D boxes'],
  ['grid', 'planning', 'grid'],
];
// what each card shows as "output"
const OUT_STAT = { yolox: 'yolox', evaluator: 'evaluator' };

// ------------------------------------------------------------------ state
let S = null;                   // latest state from the server
let ws = null;
const cams = {};                // cam -> {el, canvas, ctx, bitmap, meta, maskCanvas}
let grid = null;                // {img, meta}
let bevRange = store.get('bevRange', 50);
const latencyHist = [];

// ------------------------------------------------------------------ helpers
const $ = (s) => document.querySelector(s);
const fmtBytes = (b) => b == null ? '-' : b >= 1e6 ? (b / 1e6).toFixed(1) + ' MB/s' : b >= 1e3 ? (b / 1e3).toFixed(1) + ' kB/s' : b.toFixed(0) + ' B/s';
const fmtPct = (x) => x == null ? '-' : (x * 100).toFixed(0) + '%';
const send = (o) => ws && ws.readyState === 1 && ws.send(JSON.stringify(o));
const playing = () => S && S.player.status === 'playing';

function chips(container, defs, key) {
  const saved = store.get(key + 'Layers', {});
  defs.forEach((d) => { if (d.id in saved) d.on = saved[d.id]; });
  container.innerHTML = '';
  defs.forEach((d) => {
    const el = document.createElement('span');
    el.className = 'chip' + (d.on ? ' on' : '');
    el.style.setProperty('--c', d.c);
    el.innerHTML = `<span class="sw${d.dash ? ' dash' : ''}"></span>${d.name}`;
    el.onclick = () => {
      d.on = !d.on; el.classList.toggle('on', d.on);
      store.set(key + 'Layers', Object.fromEntries(defs.map((x) => [x.id, x.on])));
      if (key === 'cam') Object.values(cams).forEach(drawCam); else drawBev();
    };
    container.appendChild(el);
  });
}
const on = (defs, id) => defs.find((d) => d.id === id).on;

/* Places text labels without overlap: returns false if the box would collide. */
function labelPlacer() {
  const placed = [];
  return (x, y, w, h) => {
    for (const r of placed) if (x < r[0] + r[2] && x + w > r[0] && y < r[1] + r[3] && y + h > r[1]) return false;
    placed.push([x, y, w, h]);
    return true;
  };
}
function pill(ctx, text, x, y, color, place) {
  const dpr = devicePixelRatio, padX = 3 * dpr, h = 13 * dpr;
  const w = ctx.measureText(text).width + 2 * padX;
  if (!place(x, y - h, w, h)) return;
  ctx.fillStyle = 'rgba(0,0,0,.65)'; ctx.fillRect(x, y - h, w, h);
  ctx.fillStyle = color; ctx.fillText(text, x + padX, y - 3 * dpr);
}

// ------------------------------------------------------------------ websocket
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => $('#conn-dot').classList.add('on');
  ws.onclose = () => { $('#conn-dot').classList.remove('on'); setTimeout(connect, 1500); };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'state') onState(m);
      else if (m.type === 'scenes') onScenes(m);
      return;
    }
    const buf = ev.data;
    const kind = new Uint8Array(buf, 0, 1)[0];
    const jlen = new DataView(buf).getUint32(1, true);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 5, jlen)));
    const blob = new Blob([new Uint8Array(buf, 5 + jlen)], { type: kind === 1 ? 'image/jpeg' : 'image/png' });
    createImageBitmap(blob).then((bmp) => {
      if (kind === 1) onFrame(meta, bmp); else { grid = { img: bmp, meta }; }
    });
  };
}

// ------------------------------------------------------------------ scenes / controls
function onScenes(m) {
  const sel = $('#scene');
  sel.innerHTML = m.scenes.map((s) => `<option value="${s.name}" ${s.name === m.current ? 'selected' : ''}>${s.name}${s.has_bag ? '' : ' (convert)'}: ${s.description}</option>`).join('');
  const cur = m.scenes.find((s) => s.name === m.current);
  $('#scene-desc').textContent = cur ? `${cur.name}: ${cur.description}` : m.current;
  $('#scene-desc').title = $('#scene-desc').textContent;
}
$('#scene').onchange = (e) => send({ cmd: 'scene', value: e.target.value });
$('#play').onclick = () => send({ cmd: S && S.player.paused ? 'resume' : 'pause' });
$('#restart').onclick = () => send({ cmd: 'restart' });
$('#loop').onchange = (e) => send({ cmd: 'loop', value: e.target.checked });
$('#rate').oninput = (e) => { $('#rate-v').textContent = (+e.target.value).toFixed(1) + 'x'; };
$('#rate').onchange = (e) => send({ cmd: 'rate', value: +e.target.value });
let seeking = false;
$('#seek').oninput = () => { seeking = true; };
$('#seek').onchange = (e) => { send({ cmd: 'seek', value: +e.target.value }); seeking = false; };
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !['INPUT', 'SELECT', 'BUTTON'].includes(e.target.tagName)) { e.preventDefault(); $('#play').click(); }
  if (e.key === 'Escape') closeDrawer();
});
document.querySelectorAll('.bev-zoom button').forEach((b) => b.onclick = () => {
  bevRange = Math.min(120, Math.max(10, bevRange / +b.dataset.zoom));
  store.set('bevRange', bevRange); drawBev();
});

// ------------------------------------------------------------------ state update
function onState(m) {
  const first = !S;
  S = m;
  if (first || Object.keys(cams).length !== m.cameras.length) buildCams(m);
  const p = m.player;
  $('#play').innerHTML = p.paused ? '&#9654;' : '&#10074;&#10074;';
  $('#play').title = p.paused ? 'resume the replay (space)' : 'pause the replay (space)';
  $('#status').textContent = p.status === 'playing' ? '' : p.status;
  $('#loop').checked = p.loop;
  if (p.duration) {
    $('#seek').max = p.duration.toFixed(1);
    if (!seeking && p.progress != null) $('#seek').value = p.progress;
    $('#time-v').textContent = `${(p.progress || 0).toFixed(1)} / ${p.duration.toFixed(1)} s`;
  }
  if (document.activeElement !== $('#rate')) { $('#rate').value = p.rate; $('#rate-v').textContent = (+p.rate).toFixed(1) + 'x'; }
  Object.entries(cams).forEach(([c, o]) => {
    const off = m.disabled.includes(c);
    o.el.classList.toggle('off', off);
    o.kill.textContent = off ? 'enable' : 'disable';
    o.kill.title = off ? 'switch this camera back on' : 'simulate a failed camera: its detections are ignored downstream';
  });
  updatePipeline();
  drawBev();
}
setInterval(() => { if (S) updateMetrics(); }, 1000);

// ------------------------------------------------------------------ cameras
function toggleCamera(c) {
  const dis = new Set(S.disabled);
  dis.has(c) ? dis.delete(c) : dis.add(c);
  send({ cmd: 'cameras', disabled: [...dis] });
}
function buildCams(m) {
  const box = $('#cams');
  box.innerHTML = '';
  Object.keys(cams).forEach((k) => delete cams[k]);
  m.cameras.forEach((c) => {
    const el = document.createElement('div');
    el.className = 'cam';
    el.style.gridRow = m.cam_grid[c][0] + 1;
    el.style.gridColumn = m.cam_grid[c][1] + 1;
    el.innerHTML = `<canvas></canvas><span class="wait">waiting for images...</span>
      <span class="tag"><b>${c}</b> ${m.cam_channel[c].replace('CAM_', '').replace('_', ' ')}</span>
      <button class="kill">disable</button>
      <div class="off-msg">camera disabled (simulated failure)<br>click to enable</div>
      <span class="count"></span>`;
    box.appendChild(el);
    const o = { el, canvas: el.querySelector('canvas'), kill: el.querySelector('.kill'), bitmap: null, meta: null, maskCanvas: null };
    o.ctx = o.canvas.getContext('2d');
    o.kill.onclick = (e) => { e.stopPropagation(); toggleCamera(c); };
    el.querySelector('.off-msg').onclick = () => toggleCamera(c);
    cams[c] = o;
  });
}

function onFrame(meta, bmp) {
  const o = cams[meta.cam];
  if (!o) return;
  if (o.bitmap) o.bitmap.close();
  o.bitmap = bmp;
  o.meta = meta;
  const w = o.el.querySelector('.wait'); if (w) w.remove();
  if (meta.mask) o.maskCanvas = maskToCanvas(meta.mask, o.maskCanvas);
  drawCam(o);
}

function maskToCanvas(mask, cv) {
  cv = cv || document.createElement('canvas');
  cv.width = mask.w; cv.height = mask.h;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(mask.w, mask.h);
  let p = 0;
  for (let i = 0; i < mask.rle.length; i += 2) {
    const c = SEMSEG[mask.rle[i]] || [0, 0, 0];
    const a = mask.rle[i] === 0 || mask.rle[i] === 15 ? 0 : 255;
    for (let k = 0; k < mask.rle[i + 1]; k++, p += 4) {
      img.data[p] = c[0]; img.data[p + 1] = c[1]; img.data[p + 2] = c[2]; img.data[p + 3] = a;
    }
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

function drawCam(o) {
  if (!o.bitmap) return;
  const cv = o.canvas, dpr = devicePixelRatio;
  const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
  if (!w || !h) return;
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = o.ctx;
  ctx.drawImage(o.bitmap, 0, 0, w, h);
  const sx = w / o.bitmap.width, sy = h / o.bitmap.height;
  const ov = (o.meta && o.meta.overlays) || {};
  if (on(CAM_LAYERS, 'mask') && o.maskCanvas) {
    ctx.globalAlpha = 0.45; ctx.imageSmoothingEnabled = false;
    ctx.drawImage(o.maskCanvas, 0, 0, w, h);
    ctx.globalAlpha = 1; ctx.imageSmoothingEnabled = true;
  }
  ctx.lineWidth = Math.max(1, 1.3 * dpr);
  ctx.font = `${10 * dpr}px system-ui`;
  const place = labelPlacer();
  // keep labels away from the corner tags
  place(0, 0, 150 * dpr, 22 * dpr); place(w - 70 * dpr, 0, 70 * dpr, 22 * dpr); place(0, h - 20 * dpr, w, 20 * dpr);
  const labels = on(CAM_LAYERS, 'labels');
  const box3d = (polys, color, dash, labelKey) => {
    ctx.strokeStyle = color; ctx.setLineDash(dash.map((d) => d * dpr));
    polys.forEach((pl) => {
      ctx.beginPath();
      BOX_EDGES.forEach(([a, b]) => { ctx.moveTo(pl.uv[a][0] * sx, pl.uv[a][1] * sy); ctx.lineTo(pl.uv[b][0] * sx, pl.uv[b][1] * sy); });
      ctx.stroke();
    });
    ctx.setLineDash([]);
    if (labels && labelKey) polys.forEach((pl) => pl[labelKey] && pill(ctx, pl[labelKey], pl.uv[4][0] * sx, pl.uv[4][1] * sy, color, place));
  };
  if (on(CAM_LAYERS, 'gt') && ov.gt) box3d(ov.gt, COL.gt, [4, 3]);
  if (on(CAM_LAYERS, 'lifted') && ov.lifted) box3d(ov.lifted, COL.lifted, []);
  if (on(CAM_LAYERS, 'tracked') && ov.tracked) box3d(ov.tracked, COL.tracked, [], 'id');
  if (on(CAM_LAYERS, 'rois') && ov.rois) {
    ctx.strokeStyle = COL.roi;
    // biggest boxes first, so they win the label space
    const rois = [...ov.rois].sort((a, b) => b[2] * b[3] - a[2] * a[3]);
    rois.forEach(([x, y, bw, bh]) => ctx.strokeRect(x * sx, y * sy, bw * sx, bh * sy));
    if (labels) rois.forEach(([x, y, bw, , label]) => { if (bw * sx > 24 * dpr) pill(ctx, label, x * sx, y * sy, COL.roi, place); });
  }
  o.el.querySelector('.count').textContent =
    `t = ${o.meta.stamp.toFixed(3)} s  ·  ${(ov.rois || []).length} boxes`;
}
let resizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { Object.values(cams).forEach(drawCam); layoutPipeline(); drawBev(); }, 100);
});

// ------------------------------------------------------------------ bird's-eye view
function drawBev() {
  const cv = $('#bev'), dpr = devicePixelRatio;
  const W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr);
  if (!W || !H) return;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, W, H);
  $('#bev-range').textContent = `${bevRange.toFixed(0)} m`;
  if (!S || !S.ego) {
    ctx.fillStyle = COL.muted; ctx.font = `${13 * dpr}px system-ui`;
    ctx.fillText('waiting for data...', 16 * dpr, 28 * dpr); return;
  }
  const [ex, ey, eyaw] = S.ego;
  const cx = W / 2, cy = H / 2, k = Math.min(W, H) / (2 * bevRange);
  const cs = Math.cos(eyaw), sn = Math.sin(eyaw);
  // map (x, y) -> screen: forward = up, left = left
  const P = (x, y) => { const dx = x - ex, dy = y - ey; return [cx + k * (sn * dx - cs * dy), cy - k * (cs * dx + sn * dy)]; };
  const place = labelPlacer();

  if (on(BEV_LAYERS, 'grid') && grid) {
    // one affine transform maps grid pixels straight onto the screen
    const g = grid.meta, r = g.res;
    const [e, f] = P(g.ox, g.oy);
    ctx.save();
    ctx.setTransform(k * sn * r, -k * cs * r, -k * cs * r, -k * sn * r, e, f);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(grid.img, 0, 0);
    ctx.restore();
  }
  // range rings, labelled along the top
  ctx.strokeStyle = 'rgba(139,152,168,.25)'; ctx.lineWidth = 1; ctx.fillStyle = COL.muted;
  ctx.font = `${10 * dpr}px system-ui`;
  const step = bevRange > 60 ? 20 : 10;
  for (let r = step; r <= bevRange * 1.45; r += step) {
    ctx.beginPath(); ctx.arc(cx, cy, r * k, 0, 2 * Math.PI); ctx.stroke();
    if (cy - r * k > 12 * dpr) { ctx.fillText(`${r} m`, cx + 4 * dpr, cy - r * k - 3 * dpr); place(cx + 2 * dpr, cy - r * k - 14 * dpr, 34 * dpr, 13 * dpr); }
  }
  if (on(BEV_LAYERS, 'fov') && S.cam_fov) {
    const R = Math.hypot(W, H);
    Object.entries(S.cam_fov).forEach(([cam, f]) => {
      const off = S.disabled.includes(cam);
      ctx.fillStyle = off ? 'rgba(248,81,73,.10)' : 'rgba(88,166,255,.05)';
      ctx.strokeStyle = off ? 'rgba(248,81,73,.35)' : 'rgba(88,166,255,.18)';
      ctx.beginPath(); ctx.moveTo(cx, cy);
      const a0 = -Math.PI / 2 - (f.yaw + f.hfov / 2), a1 = -Math.PI / 2 - (f.yaw - f.hfov / 2);
      ctx.arc(cx, cy, R, a0, a1); ctx.closePath(); ctx.fill(); ctx.stroke();
    });
  }
  const boxPath = (o) => {
    const ch = Math.cos(o.yaw), shh = Math.sin(o.yaw), hl = o.l / 2, hw = o.w / 2;
    ctx.beginPath();
    [[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]].forEach(([a, b], i) => {
      const [px, py] = P(o.x + ch * a - shh * b, o.y + shh * a + ch * b);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    });
    ctx.closePath();
  };
  const objs = (key) => (S.objects[key] && S.objects[key].objects) || [];
  if (on(BEV_LAYERS, 'gt')) {
    ctx.setLineDash([4 * dpr, 3 * dpr]); ctx.strokeStyle = COL.gt; ctx.lineWidth = 1.2 * dpr;
    objs('gt').forEach((o) => { boxPath(o); ctx.stroke(); });
    ctx.setLineDash([]);
  }
  if (on(BEV_LAYERS, 'sigma')) {
    ctx.fillStyle = 'rgba(57,197,207,.12)';
    objs('lifted').forEach((o) => { const [px, py] = P(o.x, o.y); ctx.beginPath(); ctx.arc(px, py, (o.sigma || 0) * k, 0, 7); ctx.fill(); });
  }
  if (on(BEV_LAYERS, 'lifted')) {
    ctx.strokeStyle = COL.lifted; ctx.fillStyle = 'rgba(57,197,207,.18)'; ctx.lineWidth = 1.4 * dpr;
    objs('lifted').forEach((o) => { boxPath(o); ctx.fill(); ctx.stroke(); });
  }
  if (on(BEV_LAYERS, 'pred')) {
    ctx.strokeStyle = 'rgba(210,124,255,.5)'; ctx.lineWidth = 1.2 * dpr; ctx.fillStyle = COL.pred;
    objs('predicted').forEach((o) => {
      if (!o.path || o.path.length < 2 || !o.v || o.v < 0.3) return;   // standing objects: no path to draw
      ctx.beginPath(); o.path.forEach(([x, y], i) => { const [px, py] = P(x, y); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.stroke();
      o.path.forEach(([x, y], i) => { if (i % 2) return; const [px, py] = P(x, y); ctx.fillRect(px - 1.5 * dpr, py - 1.5 * dpr, 3 * dpr, 3 * dpr); });
    });
  }
  if (on(BEV_LAYERS, 'tracked')) {
    ctx.strokeStyle = COL.tracked; ctx.lineWidth = 1.6 * dpr;
    ctx.font = `${10 * dpr}px system-ui`;
    const ids = on(BEV_LAYERS, 'ids');
    objs('tracked').forEach((o) => {
      boxPath(o); ctx.stroke();
      const [px, py] = P(o.x, o.y);
      if (o.v > 0.3) {   // velocity arrow: where it will be in 1 s
        const [qx, qy] = P(o.x + Math.cos(o.vyaw) * o.v, o.y + Math.sin(o.vyaw) * o.v);
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(qx, qy); ctx.stroke();
      }
      if (ids) pill(ctx, o.id, px + 5 * dpr, py - 4 * dpr, COL.tracked, place);
    });
  }
  // ego car (4.6 m long)
  ctx.fillStyle = COL.accent;
  ctx.beginPath(); ctx.moveTo(cx, cy - 2.4 * k); ctx.lineTo(cx - 0.95 * k, cy + 2.2 * k); ctx.lineTo(cx + 0.95 * k, cy + 2.2 * k); ctx.closePath(); ctx.fill();
}

// ------------------------------------------------------------------ pipeline diagram
const PIPE = { cols: 7, colMin: 150, gapX: 30, rowH: 96, gapY: 66, pad: 2 };
const geom = {};    // stage id -> {x, y, w, h}
function layoutPipeline() {
  const box = $('#pipeline'), inner = $('#pipe-inner');
  if (!inner.querySelector('.stage')) {
    STAGES.forEach((s) => {
      const el = document.createElement('div');
      el.className = 'stage' + (s.sink ? ' sink' : s.aw ? ' aw' : s.who === 'ours' ? ' ours' : '');
      el.id = 'st-' + s.id;
      const rows = s.id === 'evaluator'
        ? '<span>rate</span><b class="hz">-</b><span>keyframes</span><b class="kf">-</b><span>output</span><b class="bw">-</b>'
        : '<span>rate</span><b class="hz">-</b><span>data age</span><b class="lat">-</b><span>output</span><b class="bw">-</b>';
      el.innerHTML = `<div class="who">${s.who}</div><div class="title" title="${s.title}">${s.title}</div>` +
        (s.sink ? '<p>subscribes to the predicted objects and the occupancy grid</p>' : `<div class="nums">${rows}</div>`);
      el.title = s.sink ? '' : 'click for an explanation';
      if (!s.sink) el.onclick = () => openDrawer(s);
      inner.appendChild(el);
    });
  }
  const avail = box.clientWidth;
  const colw = Math.max(PIPE.colMin, (avail - 2 * PIPE.pad - (PIPE.cols - 1) * PIPE.gapX) / PIPE.cols);
  const width = 2 * PIPE.pad + PIPE.cols * colw + (PIPE.cols - 1) * PIPE.gapX;
  const height = 2 * PIPE.pad + 2 * PIPE.rowH + PIPE.gapY;
  inner.style.width = `${width}px`; inner.style.height = `${height}px`;
  STAGES.forEach((s) => {
    const g = {
      x: PIPE.pad + s.col * (colw + PIPE.gapX),
      y: PIPE.pad + s.row * (PIPE.rowH + PIPE.gapY),
      w: colw,
      h: s.sink ? 2 * PIPE.rowH + PIPE.gapY : PIPE.rowH,
    };
    geom[s.id] = g;
    const el = $('#st-' + s.id);
    Object.assign(el.style, { left: `${g.x}px`, top: `${g.y}px`, width: `${g.w}px`, height: `${g.h}px` });
  });
  const svg = $('#pipe-svg');
  svg.setAttribute('width', width); svg.setAttribute('height', height);
  drawArrows();
}
/* Orthogonal routing: same row -> straight right; next row -> down into the gap between the
   rows, across, and down into the target's top. Arrows never cross a card. */
function drawArrows() {
  const svg = $('#pipe-svg');
  const bandY = PIPE.pad + PIPE.rowH + PIPE.gapY / 2;
  let html = '<defs>' + ['', 'live', 'stall'].map((c) =>
    `<marker id="ah${c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${c === 'live' ? COL.accent : c === 'stall' ? COL.bad : '#4b5a6c'}"/></marker>`).join('') + '</defs>';
  const intoGrid = ARROWS.filter(([, b, , l]) => b === 'grid' && l);
  ARROWS.forEach(([a, b, statKey, label]) => {
    const A = geom[a], B = geom[b];
    if (!A || !B) return;
    const st = S && S.stats[statKey];
    const cls = !st ? '' : st.age_s != null && st.age_s > 2 ? (playing() ? 'stall' : '') : st.hz > 0 ? 'live' : '';
    let d, lx = null, ly = null;
    if (label) {                                       // row 0 -> row 1 through the band
      const i = intoGrid.findIndex((x) => x[0] === a);
      const sx = A.x + A.w / 2, ty = B.y;
      // the upper line (leftmost source) lands furthest right, so the two lines never cross
      const tx = B.x + B.w * (0.7 - 0.4 * i / Math.max(1, intoGrid.length - 1));
      const by = bandY + (i - (intoGrid.length - 1) / 2) * 24;
      d = `M${sx},${A.y + A.h} V${by} H${tx} V${ty - 2}`;
      // first line: label above it; second line: label below it (never on another line)
      lx = sx + 6; ly = i === 0 ? by - 5 : by + 14;
    } else {                                           // straight right
      const y = A.y + A.h / 2;
      d = `M${A.x + A.w},${y} H${B.x - 2}`;
    }
    html += `<path class="arrow ${cls}" d="${d}" marker-end="url(#ah${cls})"/>`;
    if (label) {
      const bw = st ? ` ${fmtBytes(st.bytes_per_s)}` : '';
      html += `<text class="arrow-label" x="${lx}" y="${ly}">${label}${bw}</text>`;
    }
  });
  svg.innerHTML = html;
}
function updatePipeline() {
  if (!$('#pipe-inner .stage')) layoutPipeline();
  STAGES.forEach((s) => {
    if (s.sink) return;
    const st = S.stats[s.stat]; const el = $('#st-' + s.id);
    if (!st) return;
    el.querySelector('.hz').textContent = `${st.hz.toFixed(1)} Hz`;
    const lat = el.querySelector('.lat');
    if (lat) lat.textContent = st.latency_ms == null ? '-' : `${st.latency_ms.toFixed(0)} ms`;
    const kf = el.querySelector('.kf');
    if (kf) kf.textContent = S.eval ? S.eval.frames : '-';
    el.querySelector('.bw').textContent = fmtBytes(st.bytes_per_s);
    el.classList.toggle('stall', st.age_s != null && st.age_s > 2 && playing());
    el.classList.toggle('idle', st.count === 0);
  });
  drawArrows();
  if (drawerStage) fillDrawerLive();
}

// ------------------------------------------------------------------ drawer
let drawerStage = null;
function openDrawer(s) {
  drawerStage = s;
  $('#drawer-body').innerHTML = `<div class="who">${s.who}</div><h2>${s.title}</h2>
    <div class="io">${(s.io || []).map(([k, v]) => `<span>${k}</span><code>${v}</code>`).join('')}</div>
    ${s.html}<h4>Live</h4><div class="live" id="drawer-live"></div>`;
  $('#drawer').classList.add('open');
  $('#drawer').setAttribute('aria-hidden', 'false');
  fillDrawerLive();
}
function closeDrawer() { drawerStage = null; $('#drawer').classList.remove('open'); $('#drawer').setAttribute('aria-hidden', 'true'); }
$('#drawer-close').onclick = closeDrawer;
function fillDrawerLive() {
  const st = S && S.stats[drawerStage.stat];
  if (!st) return;
  const key = { lifter: 'lifted', tracker: 'tracked', predictor: 'predicted' }[drawerStage.id];
  const n = key && S.objects[key] ? `${S.objects[key].objects.length} objects in the latest message. ` : '';
  $('#drawer-live').textContent = `${n}${st.hz.toFixed(1)} Hz, data age ${st.latency_ms == null ? '-' : st.latency_ms.toFixed(0) + ' ms'}, output ${fmtBytes(st.bytes_per_s)}, ${st.count} messages so far.`;
}

// ------------------------------------------------------------------ metrics
let charts = null;
function makeCharts() {
  if (!window.Chart) return null;
  Chart.defaults.color = COL.muted;
  Chart.defaults.borderColor = '#2a3441';
  Chart.defaults.font.size = 11;
  const bins = ['0-10 m', '10-20 m', '20-30 m', '30-50 m'];
  const common = { animation: false, maintainAspectRatio: false, responsive: true,
    plugins: { legend: { labels: { boxWidth: 10, boxHeight: 10 } } } };
  const bar = (id, yOpts) => new Chart($(id), {
    type: 'bar',
    data: { labels: bins, datasets: [
      { label: 'lifted', data: [], backgroundColor: COL.lifted },
      { label: 'tracked', data: [], backgroundColor: COL.tracked }] },
    options: { ...common, scales: { y: { beginAtZero: true, ...yOpts } } },
  });
  const lineCols = { yolox: COL.roi, lifter: COL.lifted, tracker: COL.tracked, predictor: '#a371f7', grid: COL.free };
  return {
    recall: bar('#ch-recall', { max: 1, ticks: { callback: (v) => `${Math.round(v * 100)}%` } }),
    error: bar('#ch-error', { suggestedMax: 2.5, ticks: { callback: (v) => `${v} m` } }),
    latency: new Chart($('#ch-latency'), {
      type: 'line',
      data: { labels: [], datasets: Object.entries(lineCols).map(([k, c]) => ({ label: k, data: [], borderColor: c, backgroundColor: c, pointRadius: 0, borderWidth: 1.5, tension: 0.25 })) },
      options: { ...common, scales: { x: { display: false }, y: { beginAtZero: true, suggestedMax: 100, ticks: { callback: (v) => `${v} ms` } } } },
    }),
  };
}
function updateMetrics() {
  const e = S.eval;
  const st = (n) => e && e.stages && e.stages[n];
  const kpi = (k, v, h, cls = '') => `<div class="kpi ${cls}"><div class="k" title="${k}">${k}</div><div class="v">${v}</div><div class="h">${h}</div></div>`;
  const pred = S.stats.predictor;
  const ff = e && e.grid ? e.grid.false_free : null;
  $('#kpi-sub').textContent = `compared with nuScenes ground truth, ${e ? e.frames : 0} keyframes so far`;
  $('#kpis').innerHTML = [
    kpi('Lifted recall / precision', st('lifted') ? `${fmtPct(st('lifted').recall)} / ${fmtPct(st('lifted').precision)}` : '-', 'objects within 50 m'),
    kpi('Tracked recall / precision', st('tracked') ? `${fmtPct(st('tracked').recall)} / ${fmtPct(st('tracked').precision)}` : '-', 'after the Autoware tracker'),
    kpi('Grid: occupied', e && e.grid ? fmtPct(e.grid.occupied_recall) : '-', 'cells under real objects marked occupied'),
    kpi('Grid: false free', ff == null ? '-' : fmtPct(ff), 'cells under real objects marked free (dangerous)', ff != null && ff > 0.2 ? 'bad' : ''),
    kpi('End-to-end delay', pred.latency_ms == null ? '-' : `${pred.latency_ms.toFixed(0)} ms`, 'camera capture to predicted objects'),
    kpi('GPU', S.gpu ? `${S.gpu.util.toFixed(0)}%` : '-', S.gpu ? `${(S.gpu.mem_mb / 1024).toFixed(1)} of ${(S.gpu.mem_total_mb / 1024).toFixed(1)} GB memory` : 'nvidia-smi not available'),
  ].join('');

  if (!charts) charts = makeCharts();
  if (charts && e && e.stages) {
    ['lifted', 'tracked'].forEach((n, i) => {
      const s = e.stages[n]; if (!s) return;
      charts.recall.data.datasets[i].data = s.by_range.map((b) => b.recall);
      charts.error.data.datasets[i].data = s.by_range.map((b) => b.err);
    });
    charts.recall.update(); charts.error.update();
  }
  if (charts) {
    latencyHist.push(S.stats);
    if (latencyHist.length > 90) latencyHist.shift();
    charts.latency.data.labels = latencyHist.map((_, i) => i);
    charts.latency.data.datasets.forEach((d) => { d.data = latencyHist.map((h) => h[d.label] && h[d.label].latency_ms); });
    // scale to the typical values; start-up spikes (engines loading) are clipped, not allowed to squash the plot
    const vals = charts.latency.data.datasets.flatMap((d) => d.data).filter((v) => v != null).sort((a, b) => a - b);
    const p90 = vals.length ? vals[Math.floor(vals.length * 0.9)] : 100;
    charts.latency.options.scales.y.max = Math.max(100, Math.ceil(p90 * 1.6 / 50) * 50);
    charts.latency.update();
  }
  // bandwidth table: the thesis question in one table (bar length is logarithmic)
  const rows = [
    ['Raw RGB images', 'decompress'], ['JPEG images', 'replay'], ['Semantic masks (RLE)', 'mask'],
    ['2D boxes', 'yolox'], ['Lifted 3D objects', 'lifter'], ['Tracked objects', 'tracker'],
    ['Predicted objects', 'predictor'], ['Occupancy grid', 'grid'],
  ];
  const raw = S.stats.decompress.bytes_per_s || 0;
  const maxLog = Math.log10(Math.max(raw, 10) + 1);
  $('#bw-table').innerHTML = '<tr><th></th><th>rate</th><th>vs raw</th><th></th></tr>' + rows.map(([name, k]) => {
      const b = S.stats[k].bytes_per_s;
      const ratio = b > 0 && raw > 0 ? raw / b : null;
      const rtxt = ratio == null ? '-' : ratio < 1.5 ? '1x' : '1/' + (ratio >= 100 ? ratio.toFixed(0) : ratio.toFixed(1));
      return `<tr><td class="nm" title="${name}">${name}</td><td>${fmtBytes(b)}</td><td>${rtxt}</td>
        <td><div class="bar" style="width:${b > 0 ? Math.min(100, Math.log10(b + 1) / maxLog * 100).toFixed(1) : 0}%"></div></td></tr>`;
    }).join('');
}

// ------------------------------------------------------------------ start
chips($('#cam-layers'), CAM_LAYERS, 'cam');
chips($('#bev-layers'), BEV_LAYERS, 'bev');
layoutPipeline();
connect();
