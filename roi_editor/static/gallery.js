'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const pageSize = 24;
  const state = {batch: null, items: [], filtered: [], page: 1, detailTrack: null, loading: false, timer: null, request: 0};
  const number = value => Number(value || 0).toLocaleString('en-US');
  // Two kinds of batch share this page: the earlier connected ROI and the ice-body mask (mask_kind = 'icebody').
  // For the ice-body mask the "gap" fields count columns whose ice base is inferred, and flags say what to check.
  // The batch summary brings the meaning of every flag and the weight from which a track is listed for a look.
  const icebody = () => Boolean(state.batch && state.batch.mask_kind === 'icebody');
  const reasons = () => (state.batch && state.batch.flag_meanings) || {};
  const attention = item => (item.flags || []).filter(flag => reasons()[flag]).map(flag => reasons()[flag]);
  const brief = text => text.replace(/（[^）]*）/g, '');
  const listed = item => Number(item.attention || 0) >= Number((state.batch && state.batch.attention_listed_from) ?? 30);
  const statusText = item => item.reviewed ? '已人工修改' : ({automatic: icebody() ? '自动冰体 mask' : '自动连通', no_candidate: icebody() ? '未找到冰体' : '未检出候选', failed: '处理失败'}[item.status] || '等待处理');
  function localUrl(value) { try { const u = new URL(value, location.origin); return u.origin === location.origin ? u.pathname + u.search + u.hash : ''; } catch (_) { return ''; } }
  function editUrl(item) { return localUrl(item.editor_url || `/?track=${encodeURIComponent(item.track)}`) || '/'; }
  function hasLongGap(item) { if (icebody()) return listed(item); return Number(item.largest_gap_columns || 0) > 400 || (item.flags || []).some(flag => ['long_gap_bridged', 'long_gap_connected_requires_spot_check'].includes(flag)); }
  function relabel() {
    if (!icebody() || document.body.dataset.kind === 'icebody') return;
    document.body.dataset.kind = 'icebody';
    const set = (selector, text) => { const el = document.querySelector(selector); if (el) el.textContent = text; };
    document.title = '冰体 mask 结果 · 雷达图总览';
    set('h1', '冰体 mask 结果总览'); set('.description', '每张图上面是旧 mask，下面是新 mask。先浏览结果，再修改需要调整的图。');
    set('#automaticCount + span', '已生成冰体 mask'); set('#emptyCount + span', '未找到冰体');
    set('#statusFilter option[value=automatic]', '有冰体 mask'); set('#statusFilter option[value=no_candidate]', '未找到冰体');
    set('label[for=gapFilter]', '需要检查'); set('#gapFilter option[value=all]', '全部'); set('#gapFilter option[value=bridged]', '下界有推测段');
    set('#gapFilter option[value=long]', '需要留意（最可疑的排在前面）'); set('#gapHelp', '需要留意：按规则自动列出的轨迹，例如选区跨过没有数据的空白列、冰底大部分是推测的、比旧 mask 明显变窄、地表追踪有跳变、没有找到冰体。完整清单在批次目录的 attention.md。');
    // A pruned batch holds only the tracks nothing spoke against; the listed ones were deleted (removed_tracks.md).
    const removed = Number(state.batch.removed_count || 0);
    if (removed) {
      set('.description', `这里只有留下的 ${number(state.batch.total)} 条轨迹：原有 ${number(state.batch.original_total)} 条，有疑问的 ${number(removed)} 条已经剔除。每张图上面是旧 mask，下面是新 mask。`);
      set('#gapHelp', `有疑问的 ${number(removed)} 条轨迹已经从这个批次里剔除，所以“需要留意”一项通常是空的。剔除清单和原因在批次目录的 removed_tracks.md。`);
    }
  }
  function message(text, error = false) { $('message').textContent = text; $('message').hidden = !text; $('message').classList.toggle('error', error); }
  function element(tag, className, text) { const el = document.createElement(tag); if (className) el.className = className; if (text !== undefined) el.textContent = text; return el; }

  function stats() {
    const b = state.batch, processed = Number(b.processed || 0), total = Number(b.total || 0);
    relabel();
    const complete = ['completed', 'complete', 'finished'].includes(b.status) || (total > 0 && processed >= total);
    $('batchTitle').textContent = complete ? '批量处理完成，开始浏览结果' : b.status === 'not_started' ? '尚未生成批量结果' : ['failed', 'interrupted', 'stopped'].includes(b.status) ? '处理已停止，已完成的结果保留' : icebody() ? '正在生成冰体 mask' : '正在自动检测并连接候选区域';
    $('progressText').textContent = `${number(processed)} / ${number(total)}`;
    const percent = total ? Math.min(100, processed / total * 100) : 0;
    $('progressFill').style.width = percent + '%'; document.querySelector('[role=progressbar]').setAttribute('aria-valuenow', percent.toFixed(1));
    $('automaticCount').textContent = number(b.counts?.automatic); $('emptyCount').textContent = number(b.counts?.no_candidate); $('failedCount').textContent = number(b.counts?.failed);
    $('batchId').textContent = `批次 ${b.batch_id || '—'}`;
    const date = b.updated_at ? new Date(b.updated_at) : null;
    $('updatedAt').textContent = date && !Number.isNaN(date.getTime()) ? `更新于 ${date.toLocaleString('zh-CN', {timeZone:'America/Tijuana'})}` : complete ? '全部结果已生成' : '处理期间每 10 秒刷新';
    $('outputPath').textContent = b.output_root ? `保存于 ${b.output_root}` : '';
    return complete || ['failed', 'stopped', 'cancelled'].includes(b.status);
  }

  function filter(reset = false) {
    if (reset) state.page = 1;
    const q = $('search').value.trim().toUpperCase(), status = $('statusFilter').value, split = $('splitFilter').value, gap = $('gapFilter').value;
    state.filtered = state.items.filter(item => (!q || String(item.track).includes(q)) &&
      (status === 'all' || (status === 'reviewed' ? item.reviewed : item.status === status)) &&
      (split === 'all' || item.split === split) && (gap === 'all' || (gap === 'bridged' ? item.connected_gap_columns > 0 : hasLongGap(item))));
    // Ice-body tracks listed for a look come most suspicious first; ties keep the track order.
    if (icebody() && gap === 'long') state.filtered = state.filtered.map((item, i) => [item, i]).sort((a, b) => (b[0].attention || 0) - (a[0].attention || 0) || a[1] - b[1]).map(pair => pair[0]);
    state.page = Math.max(1, Math.min(state.page, Math.ceil(state.filtered.length / pageSize) || 1));
    render();
    if ($('detailDialog').open) {
      if (state.filtered.some(i => i.track === state.detailTrack)) showDetail(state.detailTrack, false);
      else closeDetail();
    }
  }

  function card(item) {
    const article = element('article', 'card'), header = element('div', 'card-heading'), title = element('div', 'card-track');
    title.append(element('h3', '', item.track), element('span', 'split-badge', item.split || 'unknown'));
    header.append(title, element('span', `status-badge ${item.reviewed ? 'reviewed' : item.status}`, statusText(item)));
    const imageButton = element('button', 'image-button'); imageButton.setAttribute('aria-label', `放大查看 ${item.track}`);
    const url = localUrl(item.thumbnail_url || item.preview_url || '');
    if (url && (item.thumbnail_url || item.preview_url)) {
      const img = element('img'); img.src = url; img.loading = 'lazy'; img.decoding = 'async'; img.alt = `${item.track} 自动反射层连通预览`;
      img.onerror = () => { img.remove(); imageButton.prepend(element('span', 'empty-image', '预览暂不可用，点击查看详情')); };
      imageButton.append(img);
    } else imageButton.append(element('span', 'empty-image', item.status === 'failed' ? '此轨迹处理失败' : '预览正在生成'));
    imageButton.append(element('span', 'zoom-hint', '放大查看 ↗')); imageButton.onclick = () => showDetail(item.track);
    const meta = element('div', 'card-meta'), row = element('div', 'card-meta-line');
    const candidateText = item.status === 'automatic' ? (icebody() ? `${number(item.candidate_count)} 个冰体选区` : `${number(item.candidate_count)} 个候选 → 1 个连通区域`) : item.status === 'no_candidate' ? '保留原图供检查，可手动添加区域' : '可在标注工具中查看原图';
    row.append(element('strong', '', candidateText), element('span', '', item.connected_gap_columns ? `${icebody() ? '下界推测' : '补接'} ${number(item.connected_gap_columns)} 列` : ''));
    meta.append(row);
    if (hasLongGap(item)) meta.append(element('span', 'gap-warn', icebody() ? `需要留意：${attention(item).map(brief).join('；')}` : `较长连接间隙：${number(item.largest_gap_columns)} 列`));
    if (item.error) { const error = element('p', 'gap-warn', String(item.error)); error.title = String(item.error); meta.append(error); }
    const footer = element('div', 'card-footer'), open = element('button', 'text-button', '放大查看'), edit = element('a', 'edit-link', '修改边界 ↗');
    open.onclick = () => showDetail(item.track); edit.href = editUrl(item); footer.append(open, edit); meta.append(footer);
    article.append(header, imageButton, meta); return article;
  }

  function render() {
    const total = state.filtered.length, pages = Math.ceil(total / pageSize) || 1, start = (state.page - 1) * pageSize;
    $('resultCount').textContent = number(total); $('rangeLabel').textContent = total ? `当前显示 ${number(start + 1)}–${number(Math.min(start + pageSize, total))} / ${number(total)} 张` : '暂无匹配图像';
    $('galleryGrid').replaceChildren(...state.filtered.slice(start, start + pageSize).map(card));
    $('pageLabel').textContent = `第 ${state.page} / ${pages} 页`; $('pageInput').value = state.page; $('pageInput').max = pages;
    $('prevPage').disabled = state.page <= 1; $('nextPage').disabled = state.page >= pages;
    if (!total) message(state.items.length ? '没有符合当前筛选条件的图像。可调整轨迹、状态或数据划分。' : '第一批图像正在生成，结果会自动出现在这里。');
    else message('');
  }

  function goPage(page) { state.page = Math.max(1, Math.min(page, Math.ceil(state.filtered.length / pageSize) || 1)); render(); $('galleryGrid').scrollIntoView({behavior:'smooth', block:'start'}); }

  function showDetail(track, open = true) {
    const index = state.filtered.findIndex(item => item.track === track); if (index < 0) return;
    const item = state.filtered[index]; state.detailTrack = track;
    $('detailTitle').textContent = item.track; $('detailIndex').textContent = `${statusText(item)} / ${item.split || 'unknown'}`;
    $('detailEdit').href = editUrl(item); $('detailPosition').textContent = `${number(index + 1)} / ${number(state.filtered.length)}`;
    $('prevImage').disabled = index === 0; $('nextImage').disabled = index === state.filtered.length - 1;
    const noted = attention(item), remark = noted.length ? `${listed(item) ? '需要留意' : '备注'}：${noted.join('；')}。` : '';
    const info = item.status === 'automatic' ? (icebody()
        ? `${number(item.candidate_count)} 个冰体选区。下界推测 ${number(item.connected_gap_columns)} 列，最长一段 ${number(item.largest_gap_columns)} 列。${remark}`
        : `${number(item.candidate_count)} 个候选已连接为一个区域。补接 ${number(item.connected_gap_columns)} 列，最长间隙 ${number(item.largest_gap_columns)} 列。`)
      : item.status === 'no_candidate' ? (icebody() ? `没有找到冰体。${remark}可打开标注工具添加区域。` : '自动规则未找到满足条件的反射层候选。可打开标注工具添加区域。') : `处理失败：${item.error || '请在标注工具中检查此轨迹。'}`;
    $('detailInfo').textContent = info + (item.reviewed ? ' 此图已有人工修改版本。' : '');
    const image = $('detailImage'), error = $('detailError'), url = localUrl(item.preview_url || item.thumbnail_url || '');
    error.hidden = true; image.hidden = !url; image.alt = `${item.track} 原始雷达图及自动连通边界`;
    if (url && (item.preview_url || item.thumbnail_url)) {
      if (image.getAttribute('src') !== url) {
        image.onload = () => { image.hidden = false; error.hidden = true; };
        image.onerror = () => { image.hidden = true; error.hidden = false; error.textContent = '预览暂不可用。可直接打开标注工具查看原图。'; };
        image.src = url;
      }
    } else { image.hidden = true; image.removeAttribute('src'); error.hidden = false; error.textContent = item.error || '此轨迹尚未生成预览。'; }
    if (open && !$('detailDialog').open) { $('detailDialog').showModal(); document.body.classList.add('modal-open'); }
  }
  function closeDetail() { $('detailDialog').close(); document.body.classList.remove('modal-open'); state.detailTrack = null; }
  function stepImage(delta) { const index = state.filtered.findIndex(item => item.track === state.detailTrack), item = state.filtered[index + delta]; if (item) showDetail(item.track, false); }

  async function load() {
    if (state.loading) return;
    state.loading = true; $('refresh').disabled = true; clearTimeout(state.timer); const request = ++state.request;
    try {
      const response = await fetch('/api/batch', {cache:'no-store'}), result = await response.json();
      if (!response.ok) throw new Error(result.error || `读取结果失败 (${response.status})`);
      if (request !== state.request) return;
      state.batch = result; state.items = Array.isArray(result.items) ? result.items : [];
      const finished = stats(); filter();
      if (!finished) state.timer = setTimeout(load, 10000);
    } catch (error) {
      $('batchTitle').textContent = state.batch ? '暂时无法刷新，已保留当前结果' : '暂未读取到批量结果';
      message(`${error.message}。稍后自动重试，也可以点击“刷新结果”。`, true); state.timer = setTimeout(load, 15000);
    } finally { state.loading = false; $('refresh').disabled = false; }
  }
  $('refresh').onclick = load;
  $('search').addEventListener('input', () => filter(true));
  for (const id of ['statusFilter', 'splitFilter', 'gapFilter']) $(id).addEventListener('change', () => filter(true));
  $('prevPage').onclick = () => goPage(state.page - 1); $('nextPage').onclick = () => goPage(state.page + 1);
  $('pageInput').addEventListener('change', () => goPage(parseInt($('pageInput').value, 10) || 1));
  $('closeDetail').onclick = closeDetail; $('prevImage').onclick = () => stepImage(-1); $('nextImage').onclick = () => stepImage(1);
  $('detailDialog').addEventListener('cancel', event => { event.preventDefault(); closeDetail(); });
  $('detailDialog').addEventListener('click', event => { if (event.target === $('detailDialog')) { const r = $('detailDialog').getBoundingClientRect(); if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) closeDetail(); } });
  document.addEventListener('keydown', event => { if (!$('detailDialog').open || ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return; if (event.key === 'ArrowLeft') { event.preventDefault(); stepImage(-1); } if (event.key === 'ArrowRight') { event.preventDefault(); stepImage(1); } });
  window.addEventListener('pageshow', event => { if (event.persisted) load(); });
  load();
})();
