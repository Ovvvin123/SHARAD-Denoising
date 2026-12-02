'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const canvas = $('radarCanvas'), ctx = canvas.getContext('2d');
  const maskCanvas = $('maskCanvas'), maskCtx = maskCanvas.getContext('2d');
  const colors = {top: '#ffd56a', bottom: '#39e0cf'};
  const state = {tracks: [], data: null, image: null, regions: [], selected: null, point: null,
    mode: 'top', view: [0, 0, 1, 1], history: [], dirty: false, loading: true, saving: false,
    loadId: 0, controller: null, drag: null, dpr: 1, width: 1, height: 1};
  const clone = value => JSON.parse(JSON.stringify(value));
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const region = () => state.regions.find(r => r.id === state.selected);
  const editable = () => !!state.data && !state.loading && !state.saving;
  const fmt = n => Math.round(n).toLocaleString('en-US');

  async function api(url, body) {
    const response = await fetch(url, body === undefined ? {cache: 'no-store', signal: state.controller?.signal} :
      {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `请求失败 (${response.status})`);
    return result;
  }
  function notify(message, kind = '') { $('status').textContent = message; $('status').className = `status ${kind}`; }
  function setOverlay(message, error = false) {
    const el = $('emptyOverlay'); el.classList.remove('hidden'); el.classList.toggle('error', error);
    el.querySelector('p').textContent = message;
    el.querySelector('small').textContent = error ? '请选择另一条轨迹，或重试自动检测。' : '首次检测可能需要一些时间，数据仍保留在本机';
  }
  function busy(value) {
    state.loading = value;
    document.querySelectorAll('#autoDetect,#addRegion,#prevTrack,#nextTrack,#trackSelect,#fitSelection,#fitReflection,#fitFull,#modeTop,#modeBottom')
      .forEach(el => { el.disabled = value || state.saving; });
    ['contextPadding', 'backgroundWeight', 'notes'].forEach(id => { $(id).disabled = value || state.saving; });
    updateControls();
  }
  function updateControls() {
    const r = region(), can = editable();
    $('xLeft').disabled = $('xRight').disabled = $('deleteRegion').disabled = !can || !r;
    $('undo').disabled = !can || state.history.length === 0;
    $('reviewed').disabled = !can || !state.regions.length;
    $('save').disabled = !can || !state.regions.length || !$('reviewed').checked;
    $('save').textContent = state.saving ? '正在写入新版本…' : '确认并保存 mask 与裁剪数据';
    $('headerState').textContent = state.loading ? '正在读取与检测' : state.saving ? '正在保存' : state.dirty ? '有未保存修改' : '工作台已就绪';
    $('editState').textContent = state.loading ? '读取中…' : state.dirty ? '● 边界或导出设置已修改，尚未保存' : state.data?.annotation_source === 'saved' ? '已加载保存版本，可继续调整' : state.data?.annotation_source === 'batch_automatic' ? '已载入批量自动结果，可按需修改' : '自动连通候选，可按需调整';
    updatePointInputs();
  }
  function snapshot() { return {regions: clone(state.regions), selected: state.selected, point: clone(state.point)}; }
  function pushHistory(before = snapshot()) { state.history.push(before); if (state.history.length > 60) state.history.shift(); }
  function changed(message) {
    state.dirty = true; $('reviewed').checked = false; $('saveResult').hidden = true;
    updateControls(); renderRegionList(); updateRegionInputs(); draw(); if (message) notify(message);
  }
  function undo() {
    if (!editable() || !state.history.length) return;
    const last = state.history.pop(); state.regions = last.regions; state.selected = last.selected; state.point = last.point;
    changed('已撤销上一步边界修改。');
  }
  function valueAt(points, x) {
    if (x <= points[0][0]) return points[0][1];
    if (x >= points[points.length - 1][0]) return points[points.length - 1][1];
    let lo = 0, hi = points.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (points[m][0] <= x) lo = m; else hi = m; }
    const a = points[lo], b = points[hi]; return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]);
  }
  function validRegion(r) {
    if (!state.data) return false;
    const [h, w] = state.data.shape;
    if (!Number.isInteger(r.x0) || !Number.isInteger(r.x1) || r.x0 < 0 || r.x1 > w || r.x1 - r.x0 < 2) return false;
    for (const key of ['top', 'bottom']) {
      const pts = r[key];
      if (!Array.isArray(pts) || pts.length < 2 || pts[0][0] !== r.x0 || pts.at(-1)[0] !== r.x1 - 1) return false;
      if (pts.some((p, i) => !p.every(Number.isFinite) || p[1] < 0 || p[1] > h || (i && p[0] <= pts[i - 1][0]))) return false;
    }
    // bottom - top is piecewise linear between knots, so checking every knot
    // covers the whole interpolated region, not only the handles
    return [...r.top, ...r.bottom].every(p => valueAt(r.bottom, p[0]) - valueAt(r.top, p[0]) >= 1 - 1e-8);
  }
  function cropCurve(points, x0, x1) {
    return [[x0, valueAt(points, x0)], ...points.filter(p => p[0] > x0 && p[0] < x1 - 1).map(p => [...p]), [x1 - 1, valueAt(points, x1 - 1)]];
  }
  function renderTracks() {
    const query = $('trackSearch').value.trim().toUpperCase(), selected = state.data?.track || $('trackSelect').value;
    const filtered = state.tracks.filter(t => !query || t.id.includes(query));
    const display = filtered.slice();
    if (selected && !display.some(t => t.id === selected)) { const t = state.tracks.find(t => t.id === selected); if (t) display.unshift(t); }
    $('trackSelect').replaceChildren(...display.map(t => {
      const option = document.createElement('option'); option.value = t.id;
      option.textContent = `${t.reviewed ? '✓ ' : ''}${t.id} · ${t.split}`; return option;
    }));
    if (selected) $('trackSelect').value = selected;
    $('trackCount').textContent = `${filtered.length} / ${state.tracks.length}`;
  }
  function renderRegionList() {
    $('regionCount').textContent = state.regions.length;
    $('regionList').replaceChildren();
    if (!state.regions.length) {
      const msg = document.createElement('div'); msg.className = 'region-empty';
      msg.textContent = state.loading ? '正在寻找候选区域…' : '暂无候选，可手动添加区域'; $('regionList').append(msg);
    }
    state.regions.forEach((r, index) => {
      const el = document.createElement('button'); el.className = `region-card${r.id === state.selected ? ' active' : ''}`;
      const strong = document.createElement('strong'); strong.textContent = `区域 ${String(index + 1).padStart(2, '0')}`;
      if (r.id === state.selected) { const badge = document.createElement('span'); badge.className = 'badge'; badge.textContent = '编辑中'; strong.append(badge); }
      const small = document.createElement('small'); small.textContent = `列 ${fmt(r.x0)} → ${fmt(r.x1)} · ${fmt(r.x1 - r.x0)} 列`;
      el.append(strong, small); el.onclick = () => { if (editable()) selectRegion(r.id); }; $('regionList').append(el);
    });
  }
  function selectRegion(id) { state.selected = id; state.point = null; renderRegionList(); updateRegionInputs(); updateControls(); draw(); }
  function updateRegionInputs() {
    const r = region(), i = state.regions.findIndex(x => x.id === state.selected);
    $('regionTitle').textContent = r ? `编辑区域 ${String(i + 1).padStart(2, '0')}` : '编辑当前区域';
    $('xLeft').value = r ? r.x0 : ''; $('xRight').value = r ? r.x1 : '';
    if (state.data) { $('xLeft').max = state.data.shape[1] - 2; $('xRight').max = state.data.shape[1]; }
    updatePointInputs();
  }
  function updatePointInputs() {
    const r = region(), selected = state.point, p = r && selected ? r[selected.curve]?.[selected.index] : null;
    $('pointX').disabled = $('pointY').disabled = !editable() || !p;
    if (!p) { $('pointLabel').textContent = '选中一个圆点，精确调整坐标'; $('pointX').value = $('pointY').value = ''; return; }
    $('pointLabel').textContent = `${selected.curve === 'top' ? '上' : '下'}边界 · 第 ${selected.index + 1} 个控制点`;
    $('pointX').value = Math.round(p[0]); $('pointY').value = Math.round(p[1]);
    const pts = r[selected.curve]; $('pointX').disabled = !editable() || selected.index === 0 || selected.index === pts.length - 1;
    $('pointX').min = selected.index > 0 ? pts[selected.index - 1][0] + 1 : r.x0;
    $('pointX').max = selected.index < pts.length - 1 ? pts[selected.index + 1][0] - 1 : r.x1 - 1;
    $('pointY').min = 0; $('pointY').max = state.data.shape[0];
  }
  const reviewLabels = {
    not_geologic_classification: '候选区域不等于已确认冰区、陆地边界或冰底。',
    bottom_boundary_requires_review: '下边界需要人工核查，尤其留意深部弱反射。',
    noise_reference_unverified: '自动检测的背景参考带仍为试验设定。',
    background_reference_has_missing_data: '背景参考带存在缺测，候选可能不稳定。',
    surface_discontinuities: '候选地表有跳变，请检查上边界。',
    no_layer_packet_detected: '未检测到满足规则的反射层，可手动添加选区。',
    candidate_reaches_recording_bottom: '有候选接近记录底部，请确认下边界。',
    candidate_gaps_connected_by_continuity_prior: '已按冰盖反射层连续的假设，连接原候选区域之间的间隙。',
    short_shallow_boundary_notches_filled: '已补齐下边界中短距离向上凹入的缺口，保留连续反射层范围。',
    long_gap_bridged: '连接间隙较长：超过 400 列，或超过选区宽度的 25%，建议优先查看。',
    long_gap_connected_requires_spot_check: '此图包含较长的补接范围，建议浏览时重点检查连接是否合理。',
    // Ice-body mask (roi_editor.batch_icebody); the same reasons appear in the gallery and in attention.md.
    data_gap_inside_ice_body: '选区跨过了没有数据的空白列，这些列不该在 mask 里，请把选区在空白列处断开。',
    no_ice_body_but_previous_mask_had_one: '新算法没有找到冰体，而旧 mask 有选区，请确认是否漏选。',
    region_base_almost_all_inferred: '有选区的冰底八成以上是推测的，请重点检查这个选区该不该保留、下边界够不够深。',
    covers_less_than_half_of_previous_mask: '新 mask 覆盖不到旧 mask 列范围的一半，请确认是否漏选。',
    narrower_than_previous_mask: '新 mask 比旧 mask 明显变窄，请确认是旧 mask 多选了还是新算法漏了。',
    region_base_mostly_inferred: '有选区的冰底六成到八成是推测的，请检查下边界。',
    base_largely_inferred: '整条轨迹的冰底有四成以上是推测的，请检查下边界。',
    no_ice_body_detected: '没有找到冰体，可手动添加选区。',
    no_ground_reference: '两侧都没有地面可参照，下边界只依据看得见的界面。',
    ice_body_only_in_new_mask: '旧 mask 没有选区，新算法找到了冰体。',
    much_wider_than_previous_mask: '新 mask 的列数超过旧 mask 的两倍。',
    ice_body_reaches_track_end: '冰体延伸到了轨迹的端点。'
  };
  async function loadTrack(track, mode) {
    if (!track || state.saving) return;
    if (state.dirty && !window.confirm('当前有未保存修改。确定放弃这些修改并重新加载吗？')) { $('trackSelect').value = state.data.track; return; }
    const loadId = ++state.loadId; state.controller?.abort(); state.controller = new AbortController();
    busy(true); setOverlay(mode === 'auto' ? '正在重新识别反射层候选…' : `正在读取 ${track}…`);
    notify('正在读取原始雷达数据并生成预览。', 'busy'); $('saveResult').hidden = true; $('reviewed').checked = false;
    try {
      const data = await api(`/api/track?track=${encodeURIComponent(track)}${mode ? `&mode=${mode}` : ''}`);
      if (loadId !== state.loadId) return;
      const img = new Image();
      await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = () => reject(new Error('雷达预览图加载失败，请重试。')); img.src = data.image_url + (data.image_url.includes('?') ? '&' : '?') + 'preview=' + loadId; });
      if (loadId !== state.loadId) return;
      state.data = data; state.image = img; state.regions = clone(data.regions || []); state.selected = state.regions[0]?.id || null;
      state.point = null; state.history = []; state.dirty = false; state.view = [...data.view_bbox];
      $('contextPadding').value = data.context_padding ?? 32; $('backgroundWeight').value = data.background_weight ?? .1; $('notes').value = data.notes ?? '';
      $('viewerTitle').textContent = data.track; $('viewerSubtitle').textContent = '原始坐标 · 对数显示预览 · 拖动圆点修正边界';
      if (data.fixture) { $('viewerTitle').textContent += ' · 合成测试数据'; $('viewerSubtitle').textContent = '测试模式：仅用于验证交互与导出，不是实际轨迹标注'; document.querySelector('.local-pill').lastChild.textContent = ' 合成测试模式'; }
      $('shapeLabel').textContent = `${fmt(data.shape[0])} × ${fmt(data.shape[1])}`; $('splitLabel').textContent = data.split;
      $('sourceLabel').textContent = data.annotation_source === 'saved' ? '已保存的人工确认版本' : data.annotation_source === 'batch_automatic' ? '批量自动结果 · 未人工复核': '自动连通候选';
      $('reviewReasons').replaceChildren(...(data.review_reasons || []).map(reason => { const li = document.createElement('li'); li.textContent = reviewLabels[reason] || reason; return li; }));
      renderTracks(); renderRegionList(); updateRegionInputs(); constrainView(); busy(false); $('emptyOverlay').classList.add('hidden'); draw();
      notify(data.annotation_source === 'saved' ? `已加载 ${data.track} 的保存版本，可继续编辑后另存新版本。` : data.annotation_source === 'batch_automatic' ? `已加载 ${data.track} 的批量自动结果。可按需修改边界，保存为新的人工修改版本。`: `已生成 ${state.regions.length} 个连通候选区域。需要修改时可调整边界，再保存修改版本。`);
    } catch (error) {
      if (loadId !== state.loadId || error.name === 'AbortError') return;
      state.image = null; state.data = null; state.regions = []; state.selected = null; state.point = null; state.dirty = false;
      busy(false); renderRegionList(); updateRegionInputs(); setOverlay('读取或检测失败', true); notify(error.message, 'error'); draw();
    }
  }
  function setMode(mode) {
    state.mode = mode; if (state.point?.curve !== mode) state.point = null;
    $('modeTop').classList.toggle('active', mode === 'top'); $('modeBottom').classList.toggle('active', mode === 'bottom');
    $('modeTop').setAttribute('aria-pressed', mode === 'top'); $('modeBottom').setAttribute('aria-pressed', mode === 'bottom');
    updatePointInputs(); draw();
  }
  function constrainView() {
    if (!state.data) return;
    const [h, w] = state.data.shape; let [x0, y0, x1, y1] = state.view;
    const vw = clamp(x1 - x0, Math.min(48, w), w), vh = clamp(y1 - y0, Math.min(40, h), h);
    x0 = clamp(x0, 0, w - vw); y0 = clamp(y0, 0, h - vh); state.view = [x0, y0, x0 + vw, y0 + vh];
  }
  function regionBox(r, padding = 0) {
    const [h, w] = state.data.shape;
    const y0 = Math.min(...r.top.map(p => p[1])), y1 = Math.max(...r.bottom.map(p => p[1]));
    return [Math.max(0, r.x0 - padding), Math.max(0, y0 - padding), Math.min(w, r.x1 + padding), Math.min(h, y1 + padding)];
  }
  function fit(which) {
    if (!state.data) return;
    if (which === 'full') state.view = [0, 0, state.data.shape[1], state.data.shape[0]];
    else if (which === 'reflection') state.view = [...state.data.view_bbox];
    else if (region()) { const r = region(), box = regionBox(r), p = Math.max(50, (box[2] - box[0]) * .07); state.view = regionBox(r, p); }
    constrainView(); draw();
  }
  function screenPoint(x, y) { const v = state.view; return [(x - v[0]) / (v[2] - v[0]) * state.width, (y - v[1]) / (v[3] - v[1]) * state.height]; }
  function dataPoint(x, y) { const v = state.view; return [v[0] + x / state.width * (v[2] - v[0]), v[1] + y / state.height * (v[3] - v[1])]; }
  function eventPoint(e) { const rect = canvas.getBoundingClientRect(); return [e.clientX - rect.left, e.clientY - rect.top]; }
  function tickStep(span) { const ideal = span / 6, power = 10 ** Math.floor(Math.log10(ideal)); return [1, 2, 5, 10].find(v => v * power >= ideal) * power; }
  function drawCurve(r, key, active) {
    const points = r[key]; ctx.beginPath(); points.forEach((p, i) => { const s = screenPoint(...p); i ? ctx.lineTo(...s) : ctx.moveTo(...s); });
    ctx.strokeStyle = colors[key]; ctx.lineWidth = active ? 1.7 : 1; ctx.globalAlpha = active ? 1 : .65; ctx.stroke(); ctx.globalAlpha = 1;
  }
  function visibleHandles(r) {
    // the full curve is kept, but at overview scale only some handles are drawn;
    // zooming in shows the remaining knots
    const points = r[state.mode], result = [], threshold = 13;
    let lastScreen = null;
    points.forEach((p, index) => {
      const s = screenPoint(...p), forced = index === 0 || index === points.length - 1 || (state.point?.curve === state.mode && state.point.index === index);
      if (s[0] < -9 || s[0] > state.width + 9 || s[1] < -9 || s[1] > state.height + 9) return;
      if (forced || !lastScreen || Math.hypot(s[0] - lastScreen[0], s[1] - lastScreen[1]) >= threshold) { result.push(index); lastScreen = s; }
    });
    return result;
  }
  function polygonPath(context, r, transform) {
    context.beginPath(); r.top.forEach((p, i) => { const q = transform(...p); i ? context.lineTo(...q) : context.moveTo(...q); });
    const lastTop = r.top.at(-1), lastBottom = r.bottom.at(-1);
    context.lineTo(...transform(r.x1, lastTop[1])); context.lineTo(...transform(r.x1, lastBottom[1]));
    r.bottom.slice().reverse().forEach(p => context.lineTo(...transform(...p))); context.closePath();
  }
  function draw() {
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0); ctx.clearRect(0, 0, state.width, state.height);
    ctx.fillStyle = '#101816'; ctx.fillRect(0, 0, state.width, state.height);
    if (!state.data || !state.image) { drawMask(); return; }
    const [h, w] = state.data.shape, [x0, y0, x1, y1] = state.view;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(state.image, x0 / w * state.image.width, y0 / h * state.image.height, (x1 - x0) / w * state.image.width, (y1 - y0) / h * state.image.height, 0, 0, state.width, state.height);
    state.regions.forEach(r => {
      const active = r.id === state.selected;
      polygonPath(ctx, r, screenPoint); ctx.fillStyle = active ? '#38ddb91c' : '#38ddb90d'; ctx.fill();
      drawCurve(r, 'top', active); drawCurve(r, 'bottom', active);
      ctx.setLineDash([4, 4]); ctx.strokeStyle = active ? '#a7e9d49c' : '#a7e9d450'; ctx.lineWidth = 1;
      for (const x of [r.x0, r.x1]) { const top = screenPoint(x, valueAt(r.top, x)), bottom = screenPoint(x, valueAt(r.bottom, x)); ctx.beginPath(); ctx.moveTo(...top); ctx.lineTo(...bottom); ctx.stroke(); }
      ctx.setLineDash([]);
      const label = screenPoint(r.x0, valueAt(r.top, r.x0));
      if (label[0] > -80 && label[0] < state.width && label[1] > -20 && label[1] < state.height) {
        ctx.font = '10px system-ui'; ctx.fillStyle = '#102a20cf'; ctx.fillRect(label[0] + 4, label[1] - 21, 43, 16);
        ctx.fillStyle = '#ceeee0'; ctx.fillText(`区域 ${state.regions.indexOf(r) + 1}`, label[0] + 8, label[1] - 10);
      }
      if (active) visibleHandles(r).forEach(index => {
        const p = r[state.mode][index];
        const s = screenPoint(...p); if (s[0] < -9 || s[0] > state.width + 9 || s[1] < -9 || s[1] > state.height + 9) return;
        const selected = state.point?.curve === state.mode && state.point?.index === index;
        ctx.beginPath(); ctx.arc(...s, selected ? 5.5 : 4, 0, Math.PI * 2); ctx.fillStyle = selected ? '#fff' : '#18372b'; ctx.fill();
        ctx.strokeStyle = colors[state.mode]; ctx.lineWidth = selected ? 2 : 1.5; ctx.stroke();
      });
    });
    // a few ticks in raw coordinates, drawn outside the image
    ctx.font = '9px system-ui'; ctx.fillStyle = '#e4ede2b3'; ctx.strokeStyle = '#d9e7d74a'; ctx.lineWidth = 1;
    const stepX = tickStep(x1 - x0), stepY = tickStep(y1 - y0);
    for (let x = Math.ceil(x0 / stepX) * stepX; x <= x1; x += stepX) { const s = screenPoint(x, y1); ctx.beginPath(); ctx.moveTo(s[0], state.height - 4); ctx.lineTo(s[0], state.height); ctx.stroke(); if (s[0] > 35 && s[0] < state.width - 70) ctx.fillText(fmt(x), s[0] - 12, state.height - 8); }
    for (let y = Math.ceil(y0 / stepY) * stepY; y <= y1; y += stepY) { const s = screenPoint(x0, y); ctx.beginPath(); ctx.moveTo(0, s[1]); ctx.lineTo(4, s[1]); ctx.stroke(); if (s[1] > 35 && s[1] < state.height - 20) { ctx.fillStyle = '#12261b90'; ctx.fillRect(5, s[1] - 7, 32, 13); ctx.fillStyle = '#e4ede2b3'; ctx.fillText(fmt(y), 7, s[1] + 3); } }
    $('zoomLabel').textContent = `显示 ${fmt(x1 - x0)} 列 × ${fmt(y1 - y0)} 行`;
    drawMask();
  }
  function drawMask() {
    const rect = maskCanvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    if (maskCanvas.width !== Math.round(rect.width * dpr) || maskCanvas.height !== Math.round(rect.height * dpr)) { maskCanvas.width = Math.round(rect.width * dpr); maskCanvas.height = Math.round(rect.height * dpr); }
    const cw = rect.width, ch = rect.height; maskCtx.setTransform(dpr, 0, 0, dpr, 0, 0); maskCtx.fillStyle = '#13231c'; maskCtx.fillRect(0, 0, cw, ch);
    const r = region(); if (!r || !state.data) { maskCtx.fillStyle = '#6d8c78'; maskCtx.font = '11px system-ui'; maskCtx.fillText('选择区域后预览 mask', 20, ch / 2 + 4); $('maskSize').textContent = '—'; return; }
    const pad = clamp(parseInt($('contextPadding').value, 10) || 0, 0, 512), box = regionBox(r, pad);
    const transform = (x, y) => [(x - box[0]) / (box[2] - box[0]) * cw, (y - box[1]) / (box[3] - box[1]) * ch];
    if (state.image) { const [h, w] = state.data.shape; maskCtx.globalAlpha = .22; maskCtx.drawImage(state.image, box[0] / w * state.image.width, box[1] / h * state.image.height, (box[2] - box[0]) / w * state.image.width, (box[3] - box[1]) / h * state.image.height, 0, 0, cw, ch); maskCtx.globalAlpha = 1; }
    polygonPath(maskCtx, r, transform); maskCtx.fillStyle = '#ade8ce'; maskCtx.fill(); maskCtx.strokeStyle = '#d4f2df'; maskCtx.lineWidth = 1; maskCtx.stroke();
    $('maskSize').textContent = `约 ${fmt(box[3] - box[1])} × ${fmt(box[2] - box[0])}`;
  }
  function resize() { const rect = canvas.getBoundingClientRect(); state.dpr = window.devicePixelRatio || 1; state.width = rect.width; state.height = rect.height; canvas.width = Math.round(rect.width * state.dpr); canvas.height = Math.round(rect.height * state.dpr); draw(); }
  function nearestHandle(point, max = 12) {
    const r = region(); if (!r) return null;
    let best = null, distance = max;
    visibleHandles(r).forEach(index => { const s = screenPoint(...r[state.mode][index]), d = Math.hypot(point[0] - s[0], point[1] - s[1]); if (d < distance) { distance = d; best = {curve: state.mode, index}; } });
    return best;
  }
  function modifyPoint(r, selected, x, y) {
    const pts = r[selected.curve], i = selected.index, h = state.data.shape[0], old = [...pts[i]];
    const nx = i === 0 ? r.x0 : i === pts.length - 1 ? r.x1 - 1 : clamp(Math.round(x), pts[i - 1][0] + 1, pts[i + 1][0] - 1);
    pts[i] = [nx, clamp(Math.round(y), 0, h)];
    if (!validRegion(r)) { pts[i] = old; return false; } return true;
  }
  canvas.addEventListener('pointerdown', e => {
    if (!editable() || e.button !== 0) return;
    canvas.focus({preventScroll: true}); const p = eventPoint(e), hit = !e.shiftKey ? nearestHandle(p) : null;
    if (hit) { state.point = hit; state.drag = {kind: 'point', pointer: e.pointerId, start: p, before: snapshot(), moved: false}; updatePointInputs(); draw(); }
    else {
      if (!e.shiftKey) {
        const [x, y] = dataPoint(...p), selected = [...state.regions].reverse().find(r => x >= r.x0 && x < r.x1 && y >= valueAt(r.top, x) && y < valueAt(r.bottom, x));
        if (selected && selected.id !== state.selected) selectRegion(selected.id);
        else { state.point = null; updatePointInputs(); draw(); }
      }
      state.drag = {kind: 'pan', pointer: e.pointerId, start: p, view: [...state.view], moved: false}; canvas.style.cursor = 'grabbing';
    }
    canvas.setPointerCapture(e.pointerId); e.preventDefault();
  });
  canvas.addEventListener('pointermove', e => {
    if (!state.data) return;
    const p = eventPoint(e), raw = dataPoint(...p); $('coordinateLabel').textContent = `x ${fmt(raw[0])} · y ${fmt(raw[1])}`;
    const drag = state.drag;
    if (!drag) { canvas.style.cursor = nearestHandle(p) ? 'grab' : 'crosshair'; return; }
    if (drag.kind === 'point') {
      if (modifyPoint(region(), state.point, ...raw)) { drag.moved = true; $('reviewed').checked = false; updatePointInputs(); draw(); }
    } else {
      const dx = (p[0] - drag.start[0]) / state.width * (drag.view[2] - drag.view[0]), dy = (p[1] - drag.start[1]) / state.height * (drag.view[3] - drag.view[1]);
      state.view = [drag.view[0] - dx, drag.view[1] - dy, drag.view[2] - dx, drag.view[3] - dy]; constrainView(); draw();
    }
  });
  function finishPointer(e) {
    const drag = state.drag; if (!drag) return;
    if (drag.kind === 'point' && drag.moved) { pushHistory(drag.before); changed('边界已更新。可以继续调整其他控制点。'); }
    state.drag = null; if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId); canvas.style.cursor = 'crosshair';
  }
  canvas.addEventListener('pointerup', finishPointer); canvas.addEventListener('pointercancel', finishPointer);
  canvas.addEventListener('dblclick', e => {
    if (!editable() || !region()) return;
    const r = region(), p = dataPoint(...eventPoint(e)), x = Math.round(p[0]), y = Math.round(p[1]);
    if (x <= r.x0 || x >= r.x1 - 1) { notify('请在当前区域左右边界之间添加控制点。', 'error'); return; }
    const pts = r[state.mode]; if (pts.some(p => p[0] === x)) return;
    if (pts.length >= 500) { notify('当前边界已有 500 个控制点。请先删除不需要的点。', 'error'); return; }
    const before = snapshot(), candidate = [...pts, [x, clamp(y, 0, state.data.shape[0])]].sort((a, b) => a[0] - b[0]);
    r[state.mode] = candidate;
    if (!validRegion(r)) { r[state.mode] = pts; notify('上下边界不能相交。请在另一边界的正确一侧添加点。', 'error'); return; }
    pushHistory(before); state.point = {curve: state.mode, index: candidate.findIndex(p => p[0] === x)}; changed('已添加控制点。');
  });
  canvas.addEventListener('contextmenu', e => {
    e.preventDefault(); if (!editable()) return;
    const hit = nearestHandle(eventPoint(e)); if (!hit) return;
    const r = region(), pts = r[hit.curve];
    if (hit.index === 0 || hit.index === pts.length - 1) { notify('左右端点需保留。请通过左右范围调整端点位置。'); return; }
    const before = snapshot(), old = pts.splice(hit.index, 1)[0];
    if (!validRegion(r)) { pts.splice(hit.index, 0, old); notify('删除此点会使上下边界相交，请先调整附近边界。', 'error'); return; }
    pushHistory(before); state.point = null; changed('已删除控制点。');
  });
  canvas.addEventListener('wheel', e => {
    if (!editable()) return; e.preventDefault();
    const p = eventPoint(e), raw = dataPoint(...p), factor = Math.exp(clamp(e.deltaY, -180, 180) * .0015);
    const vw = (state.view[2] - state.view[0]) * factor, vh = (state.view[3] - state.view[1]) * factor;
    const x0 = raw[0] - p[0] / state.width * vw, y0 = raw[1] - p[1] / state.height * vh;
    state.view = [x0, y0, x0 + vw, y0 + vh]; constrainView(); draw();
  }, {passive: false});
  $('xLeft').addEventListener('change', updateRange); $('xRight').addEventListener('change', updateRange);
  function updateRange() {
    const r = region(); if (!editable() || !r) return;
    const x0 = Number($('xLeft').value), x1 = Number($('xRight').value), w = state.data.shape[1];
    if (!Number.isInteger(x0) || !Number.isInteger(x1) || x0 < 0 || x1 > w || x1 - x0 < 2) { updateRegionInputs(); notify(`左右范围应满足 0 ≤ x₀ < x₁ ≤ ${w}，且至少保留 2 列。`, 'error'); return; }
    const before = snapshot(), next = {...r, x0, x1, top: cropCurve(r.top, x0, x1), bottom: cropCurve(r.bottom, x0, x1)};
    if (!validRegion(next)) { updateRegionInputs(); notify('新范围导致边界无效，请调整后重试。', 'error'); return; }
    pushHistory(before); Object.assign(r, next); state.point = null; changed('左右范围已更新，边界在新增列中按端点高度延伸。');
  }
  $('pointX').addEventListener('change', updatePoint); $('pointY').addEventListener('change', updatePoint);
  function updatePoint() {
    if (!editable() || !state.point || !region()) return;
    const before = snapshot(), x = Number($('pointX').value), y = Number($('pointY').value);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !modifyPoint(region(), state.point, x, y)) { updatePointInputs(); notify('该位置会使上下边界相交，或超出有效范围。', 'error'); return; }
    pushHistory(before); changed('控制点坐标已更新。');
  }
  $('addRegion').onclick = () => {
    if (!editable()) return;
    const [h, w] = state.data.shape, view = state.view, width = Math.max(32, Math.min(w, (view[2] - view[0]) * .45));
    const x0 = clamp(Math.round((view[0] + view[2] - width) / 2), 0, w - 2), x1 = Math.min(w, Math.max(x0 + 2, Math.round(x0 + width)));
    const xs = Array.from(new Set(Array.from({length: 7}, (_, i) => Math.round(x0 + i / 6 * (x1 - x0 - 1)))));
    const surface = state.data.surface || [], top = xs.map(x => [x, Math.round(clamp(surface.length >= 2 ? valueAt(surface, x) + 5 : (view[1] + view[3]) / 2 - 100, 0, h - 40))]);
    const bottom = top.map(([x, y]) => [x, Math.min(h, y + 250)]);
    pushHistory(); const r = {id: `manual-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`, x0, x1, top, bottom};
    state.regions.push(r); state.selected = r.id; state.point = null; changed('已添加手动区域。请调整左右范围和上下边界。'); fit('selection');
  };
  $('deleteRegion').onclick = () => {
    if (!editable() || !region()) return;
    pushHistory(); state.regions = state.regions.filter(r => r.id !== state.selected); state.selected = state.regions[0]?.id || null; state.point = null;
    changed('已删除当前区域；如需恢复，可撤销。');
  };
  async function save() {
    if (!editable() || !$('reviewed').checked || !state.regions.length) return;
    if (!state.regions.every(validRegion)) { notify('存在相交或超出图像范围的边界，请先修正。', 'error'); return; }
    const padding = Number($('contextPadding').value), weight = Number($('backgroundWeight').value);
    if (!Number.isInteger(padding) || padding < 0 || padding > 512 || !Number.isFinite(weight) || weight < 0 || weight > 1) { notify('留边应为 0–512 的整数，ROI 外权重应在 0–1 之间。', 'error'); return; }
    state.saving = true; busy(false); notify('正在保存原始裁剪、mask 和坐标信息…', 'busy');
    try {
      const result = await api('/api/save', {track: state.data.track, regions: state.regions, reviewed: true, context_padding: padding, background_weight: weight, notes: $('notes').value});
      state.dirty = false; state.data.annotation_source = 'saved'; state.data.latest_version = result.version;
      const track = state.tracks.find(t => t.id === state.data.track); if (track) track.reviewed = true;
      $('sourceLabel').textContent = '已保存的人工确认版本'; $('savedPath').textContent = result.output_dir;
      $('savedFiles').textContent = `${result.files.length} 个文件 · ${result.version}`; $('saveResult').hidden = false; renderTracks();
      notify(`已保存 ${state.regions.length} 个区域的新版本 ${result.version}。可切换下一条轨迹继续标注。`, 'success');
      $('reviewed').checked = false;
    } catch (error) { notify(`保存失败：${error.message}`, 'error'); }
    finally { state.saving = false; busy(false); }
  }
  $('save').onclick = save; $('reviewed').onchange = updateControls; $('undo').onclick = undo;
  $('modeTop').onclick = () => setMode('top'); $('modeBottom').onclick = () => setMode('bottom');
  $('fitSelection').onclick = () => fit('selection'); $('fitReflection').onclick = () => fit('reflection'); $('fitFull').onclick = () => fit('full');
  $('autoDetect').onclick = () => loadTrack(state.data?.track || $('trackSelect').value, 'auto');
  $('trackSelect').onchange = () => loadTrack($('trackSelect').value); $('trackSearch').oninput = renderTracks;
  function stepTrack(delta) { const options = [...$('trackSelect').options], i = options.findIndex(t => t.value === state.data?.track); const next = options[clamp(i + delta, 0, options.length - 1)]; if (next && next.value !== state.data?.track) loadTrack(next.value); }
  $('prevTrack').onclick = () => stepTrack(-1); $('nextTrack').onclick = () => stepTrack(1);
  for (const id of ['contextPadding', 'backgroundWeight', 'notes']) $(id).addEventListener('input', () => { if (editable()) changed(); });
  $('copyPath').onclick = async () => {
    try { await navigator.clipboard.writeText($('savedPath').textContent); $('copyPath').textContent = '已复制'; setTimeout(() => { $('copyPath').textContent = '复制保存路径'; }, 1800); }
    catch (_) { const range = document.createRange(); range.selectNodeContents($('savedPath')); const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range); notify('已选中保存路径，可按 Ctrl+C 复制。'); }
  };
  document.addEventListener('keydown', e => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
    else if (!e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 't') setMode('top');
    else if (!e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'b') setMode('bottom');
  });
  window.addEventListener('beforeunload', e => { if (state.dirty || state.saving) { e.preventDefault(); e.returnValue = ''; } });
  new ResizeObserver(resize).observe($('canvasWrap'));
  async function init() {
    try {
      const result = await api('/api/tracks'); state.tracks = result.tracks; renderTracks();
      if (!state.tracks.length) throw new Error('没有找到可读取的雷达轨迹。请检查原始数据目录。');
      const requested = new URLSearchParams(location.search).get('track');
      const selected = requested && state.tracks.some(t => t.id === requested) ? requested : result.default_track || state.tracks[0].id;
      $('trackSelect').value = selected; await loadTrack(selected);
    } catch (error) { busy(false); setOverlay('无法连接本地工作台', true); notify(error.message, 'error'); }
  }
  init();
})();
