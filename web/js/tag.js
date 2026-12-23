/* 04 标签反推：WD14 / 本地自然语言（ToriiGate、JoyCaption、Qwen3-VL abliterated）/ WD14+自然语言 / API；触发词 */
(function () {
  const { $, esc, h, api } = App;
  let jobId = null, timer = null;

  const MODES = [
    { id: 'wd14', name: 'WD14 标签', desc: 'danbooru 标签，速度快，适合二次元。' },
    { id: 'vlm', name: '本地自然语言', desc: 'ToriiGate / JoyCaption / Qwen3-VL，本机显卡运行，不上传图片。' },
    { id: 'hybrid', name: 'WD14 + 自然语言', desc: '先打标签，再把标签交给自然语言模型参考写描述，两者合在一起。' },
    { id: 'api', name: 'API 自然语言', desc: 'OpenAI / Gemini / 通义 / 硅基流动等，不占显卡，按量计费。' },
  ];
  // 视频 / 编辑配对能用的方式
  const MODES_VIDEO = [
    { id: 'vlm', name: 'Qwen3-VL 看画面', desc: '本地抽帧看视频写描述；勾「转写对白」时用 Whisper 把说的话写成 <d>[语言] …</d>。' },
    { id: 'omni', name: '全模态（画面 + 声音）', desc: 'Qwen2.5-Omni / Qwen3-Omni 同时看画面、听声音，音乐、环境声、人声都能写进 sound:。' },
    { id: 'api', name: 'API', desc: '每个视频均匀抽 8 帧发给支持多图的 API 模型。' },
  ];
  const MODES_PAIR = [
    { id: 'vlm', name: 'Qwen3-VL 写编辑指令', desc: '原图和目标图一起看，写出「把原图改成目标图」的指令。' },
    { id: 'api', name: 'API 写编辑指令', desc: '原图和目标图一起发给支持多图的 API 模型。' },
    { id: 'fixed', name: '统一指令', desc: '整批是同一种编辑（上色、线稿转彩图、去背景…），全部写同一句指令，不用跑模型。' },
  ];
  const TARGETS = [['image', '图片'], ['video', '视频'], ['pair', '编辑配对（原图 → 目标图）']];
  const VIDEO_PRESET_NAMES = [['h3', 'MiniMax H3 格式（画面 + 镜头 + sound:）'], ['detailed', '详细描述'], ['short', '简短描述'],
    ['style', '练画风（不描述画风）'], ['zh', '中文描述'], ['custom', '自定义']];
  const EDIT_PRESET_NAMES = [['short', '简短指令（推荐）'], ['detailed', '详细指令（写清楚改了什么、保留什么）'], ['zh', '中文指令'],
    ['multi', '多张原图合成（Picture 1 / 2 …）'], ['custom', '自定义']];
  const specTarget = () => { const s = App.spec() || {}; return s.media === 'video' ? 'video' : (s.control === 'edit' ? 'pair' : 'image'); };
  // 给自然语言模型的提示词模板（文字在 captionutil.PROMPT_PRESETS）。练画风不写画风、练人物不写人物固有特征，留给触发词去学
  const PRESETS = [
    ['moss', 'MOSS 官方风格（通用 / 练人物，保留图中文字）'], ['moss_style', 'MOSS · 练画风（不描述画风）'],
    ['detailed', '详细描述（通用）'], ['short', '简短描述'], ['style', '练画风（不描述画风）'], ['character', '练人物（不描述人物固有特征）'], ['custom', '自定义'],
  ];

  const T = () => App.draft.tag;
  // 底模推荐的反推方式。没手动选过时每次打开本页都跟着当前底模走（第一次打开训练器时还没选底模，不能把那时的默认值存死）
  const specMode = () => ({ natural: 'vlm', tags: 'wd14' })[(App.spec() || {}).caption_style] || 'hybrid';
  const defaults = () => ({
    mode: specMode(),
    wd14: { model: 'eva02-large', general_threshold: 0.35, character_threshold: 0.85, replace_underscore: true, include_rating: false, exclude: '' },
    vlm: { model: ['krea2', 'moss'].includes((App.spec() || {}).id) ? 'qwen3vl8b' : 'toriigate', quant: 'auto',
      preset: (App.spec() || {}).id === 'moss' ? 'moss' : 'detailed', prompt: App.state.tagger.prompts[(App.spec() || {}).id === 'moss' ? 'moss' : 'detailed'],
      max_tokens: 512, torii_format: 'long', feed_tags: true, use_names: true, temperature: 0.6 },
    api: { preset: 'Google Gemini', base_url: App.state.tagger.api_presets[1].base_url, model: App.state.tagger.api_presets[1].model, api_key: '', concurrency: 4,
      fallback_local: true, fallback_model: 'qwen3vl8b' },
    hybrid_keep_tags: true, trigger: '', existing: 'overwrite', ext: '.txt',
    target: specTarget(), vmode: 'vlm', pmode: 'vlm',
    media: { preset: 'h3', edit_preset: 'short', prompt: '', video_fps: 2, max_frames: 24, dialogue: true, whisper_model: 'large-v3-turbo',
      whisper_lang: '', omni_model: 'qwen25omni7b', control_dir: '', describe_target: false, fixed_text: '' },
  });

  const P = App.pages.tag = {
    init() {
      const d = App.draft.tag = Object.assign(defaults(), App.draft.tag || {});
      ['wd14', 'vlm', 'api', 'media'].forEach(k => d[k] = Object.assign(defaults()[k], d[k] || {}));
      $('#tag-dir').onchange = e => { d.dir = e.target.value.trim(); App.saveDraft(); P.dirHint(); App.syncDataset(d.dir, 'tag'); };
      $('#tag-dir-browse').onclick = async () => { const p = await App.pick({ title: '选择要反推的训练集', start: $('#tag-dir').value }); if (p) { $('#tag-dir').value = p; $('#tag-dir').onchange({ target: { value: p } }); } };
      $('#tag-dir-sync').onclick = () => { const p = App.params().dataset_dir; if (p) { $('#tag-dir').value = p; $('#tag-dir').onchange({ target: { value: p } }); } };
      $('#tag-trigger').onchange = e => { T().trigger = e.target.value; App.saveDraft(); };
      $('#tag-autotrig').onchange = e => { T().auto_trigger = e.target.checked; App.saveDraft(); };
      App.$$('#tag-trigmode button').forEach(b => b.onclick = () => { T().trigger_mode = b.dataset.v; App.saveDraft(); P.renderSeg(); });
      $('#tag-ext').onchange = e => { T().ext = e.target.value.trim() || '.txt'; App.saveDraft(); };
      App.$$('#tag-existing button').forEach(b => b.onclick = () => { T().existing = b.dataset.v; App.saveDraft(); P.renderSeg(); });
      $('#tag-start').onclick = P.start;
      $('#tag-stop').onclick = () => jobId && api('jobs.stop', { id: jobId });
      $('#tag-goedit').onclick = () => P.goEdit();
      $('#tag-resume').onclick = P.resume;
    },
    show() {
      const d = T();
      if (!d.mode_chosen) d.mode = specMode();
      if (!d.target_chosen || d.target_spec !== (App.spec() || {}).id) d.target = specTarget();   // 手动选的只对当时的底模有效
      if (!d.dir) d.dir = App.params().dataset_dir || App.state.tagger.last_dir || '';
      $('#tag-dir').value = d.dir || ''; $('#tag-trigger').value = d.trigger || ''; $('#tag-ext').value = d.ext || '.txt';
      P.dirHint(); P.renderModes(); P.renderOpts(); P.renderSeg();
      const run = (App.jobs || []).find(j => j.kind === 'tag' && j.status === 'running');
      if (run) { jobId = run.id; P.watch(); } else P.refreshResume();
    },
    // 上次停止 / 出错时没做完的图：显示「继续反推」，只做剩下的，设置沿用上次的
    async refreshResume() {
      const r = await api('tag.resume_info').catch(() => null), b = $('#tag-resume');
      b.style.display = r ? '' : 'none';
      if (!r) return;
      b.textContent = `继续反推（还剩 ${r.left} 张）`;
      b.title = `${r.dataset_dir}
上次做到 ${r.done} / ${r.total}，用上次的设置接着做剩下的图`;
      if (!$('#tag-prog-text').textContent) $('#tag-prog-text').textContent = `上次停在 ${r.done} / ${r.total}：${r.dataset_dir}`;
    },
    async resume() {
      const training = (App.queue ? App.queue.tasks : []).some(t => t.status === 'running');
      if (training && !(await App.confirm('正在训练', '现在有任务在训练，本地反推会和训练抢显存，可能导致训练显存不足报错。仍然继续吗？', '仍然继续', true))) return;
      try { jobId = await api('tag.resume'); } catch (e) { App.toast(e.message, 'bad'); return; }
      $('#tag-log').innerHTML = ''; P.watch();
    },
    hide() { },
    renderSeg() {
      App.$$('#tag-existing button').forEach(b => b.classList.toggle('on', b.dataset.v === T().existing));
      App.$$('#tag-trigmode button').forEach(b => b.classList.toggle('on', b.dataset.v === (T().trigger_mode || 'freq')));
      $('#tag-autotrig').checked = T().auto_trigger === true;
    },
    async dirHint() {
      const d = T().dir; const el = $('#tag-dir-hint');
      if (!d) { el.textContent = ''; return; }
      try {
        const r = await api('fs.list', { path: d }), tgt = T().target;
        el.textContent = tgt === 'video' ? `文件夹里有 ${r.videos} 个视频（包括子文件夹的会一起处理）` : `文件夹里有 ${r.images} 张图片（包括子文件夹的会一起处理）`
          + (tgt === 'pair' ? '，原图在「原图文件夹」或 _原图 子文件夹里同名配对' : '');
        el.className = 'hint';
      }
      catch (e) { el.textContent = e.message; el.className = 'hint bad'; }
    },
    // 当前反推对象下选的方式：图片用 mode，视频用 vmode，编辑配对用 pmode
    curMode() { const d = T(); return d.target === 'video' ? d.vmode : (d.target === 'pair' ? d.pmode : d.mode); },
    // 视频训练集工具：体检 / 统一转 24 fps / 切片（只在反推对象是视频时显示）
    renderVideoTools() {
      let el = $('#tag-vtools');
      if (!el) {
        el = h(`<div id="tag-vtools" class="row" style="gap:6px;margin-top:8px;flex-wrap:wrap"><span class="muted">视频工具</span>
          <button class="btn btn-sm" data-vt="check" title="时长、帧率、分辨率、音轨、时间戳、音画起点">检查视频</button>
          <button class="btn btn-sm" data-vt="fix" title="转成 24 fps 恒定帧率并修音频时间戳，输出到「训练集_24fps」文件夹，标签一起复制">统一转 24 fps</button>
          <button class="btn btn-sm" data-vt="split" title="按镜头切换 + 固定时长切成小段（帧数对齐 H3 的 17n+5），输出到「训练集_切片」文件夹">切片</button>
          <span class="muted">每段</span><input type="number" id="tag-vt-sec" value="5.2" step="0.1" min="5.17" max="15" style="width:70px"><span class="muted">秒</span>
          <label class="chk-row"><input type="checkbox" id="tag-vt-scene" checked><i></i><span>按镜头切换切</span></label></div>`);
        $('#tag-dir-hint').after(el);
        App.$$('[data-vt]', el).forEach(b => b.onclick = () => P.videoTool(b.dataset.vt));
      }
      el.hidden = T().target !== 'video';
    },
    async videoTool(mode) {
      const d = T(); if (!d.dir) { App.toast('先选择训练集文件夹', 'bad'); return; }
      let id;
      try { id = await api('video.tools', { dir: d.dir, mode, seconds: parseFloat($('#tag-vt-sec').value) || 5.2, scene: $('#tag-vt-scene').checked, ext: d.ext }); }
      catch (e) { App.toast(e.message, 'bad'); return; }
      $('#tag-log').innerHTML = '';
      const timer = setInterval(async () => {
        const j = await api('jobs.get', { id, log: 300 }).catch(() => null); if (!j) return;
        $('#tag-prog i').style.width = (j.progress || 0) * 100 + '%'; $('#tag-prog-text').textContent = j.title + ' · ' + (j.progress_text || '');
        const box = $('#tag-log'); box.innerHTML = (j.log || []).filter(l => !/^\d\d:\d\d:\d\d \$ /.test(l)).map(l => `<div class="${/失败|⚠/.test(l) ? 'l-err' : ''}">${esc(l)}</div>`).join(''); box.scrollTop = box.scrollHeight;
        if (j.status !== 'running') {
          clearInterval(timer);
          if (j.status === 'done' && j.result && j.result.out_dir) App.toast(`完成：${j.result.made} 个视频在 ${j.result.out_dir}`, 'ok', '用这个文件夹', () => { $('#tag-dir').value = j.result.out_dir; $('#tag-dir').onchange({ target: { value: j.result.out_dir } }); }, 12000);
          else if (j.status === 'done') App.toast(j.result.problems ? `检查完：${j.result.problems} 个问题，详见下面日志` : '检查完：没有问题', j.result.problems ? 'warn' : 'ok');
          else App.toast(j.error || '失败', 'bad');
        }
      }, 1000);
    },
    // 编辑训练集：从目标图自动造原图（只在反推对象是编辑配对时显示）
    renderPairTools() {
      let el = $('#tag-ptools');
      if (!el) {
        el = h(`<div id="tag-ptools" class="row" style="gap:6px;margin-top:8px;flex-wrap:wrap"><span class="muted">自动造原图</span>
          <select id="tag-pt-mode" style="width:auto"><option value="gray">灰度（练上色）</option><option value="lineart">线稿（练线稿上色）</option>
          <option value="mosaic">打码（练去码）</option><option value="blur">模糊（练清晰化）</option><option value="lowres">降分辨率（练超分）</option>
          <option value="jpeg">JPEG 压缩（练去压缩痕迹）</option></select>
          <span class="muted">强度</span><input type="number" id="tag-pt-str" value="0.5" step="0.1" min="0" max="1" style="width:64px">
          <button class="btn btn-sm" id="tag-pt-go" title="训练集里的图当目标图，造出的原图存到训练集的 _原图 子文件夹（同名）">生成到 _原图</button></div>`);
        $('#tag-dir-hint').after(el);
        $('#tag-pt-go').onclick = P.makeControls;
      }
      el.hidden = T().target !== 'pair';
    },
    async makeControls() {
      const d = T(); if (!d.dir) { App.toast('先选择训练集文件夹', 'bad'); return; }
      const mode = $('#tag-pt-mode').value;
      if (!(await App.confirm('自动造原图', `把 ${esc(d.dir)} 里的图当目标图，生成原图存到它的 _原图 子文件夹（同名的会被覆盖）。`, '开始'))) return;
      let id;
      try { id = await api('edit.make_controls', { dir: d.dir, mode, strength: parseFloat($('#tag-pt-str').value) || 0.5 }); }
      catch (e) { App.toast(e.message, 'bad'); return; }
      const timer = setInterval(async () => {
        const j = await api('jobs.get', { id, log: 50 }).catch(() => null); if (!j) return;
        $('#tag-prog i').style.width = (j.progress || 0) * 100 + '%'; $('#tag-prog-text').textContent = j.title + ' · ' + (j.progress_text || '');
        if (j.status !== 'running') {
          clearInterval(timer);
          if (j.status === 'done') { App.toast(`已生成 ${j.result.made} 张原图到 ${j.result.out_dir}`, 'ok'); P.dirHint(); }
          else App.toast(j.error || '失败', 'bad');
        }
      }, 800);
    },
    renderTargets() {
      let el = $('#tag-targets');
      if (!el) { el = h('<div id="tag-targets" class="row" style="gap:8px;margin-bottom:10px"><span class="muted">反推对象</span><div class="seg"></div></div>'); $('#tag-modes').before(el); }
      const seg = el.querySelector('.seg'), d = T();
      seg.innerHTML = TARGETS.map(([k, n]) => `<button data-v="${k}" class="${d.target === k ? 'on' : ''}">${n}</button>`).join('');
      App.$$('button', seg).forEach(b => b.onclick = () => { d.target = b.dataset.v; d.target_chosen = true; d.target_spec = (App.spec() || {}).id; App.saveDraft(); P.dirHint(); P.renderModes(); P.renderOpts(); });
    },
    renderModes() {
      P.renderTargets(); P.renderVideoTools(); P.renderPairTools();
      const d0 = T();
      if (d0.target !== 'image') {
        const el = $('#tag-modes'); el.innerHTML = '';
        $('#tag-mode-hint').textContent = d0.target === 'video' ? '视频训练集（mp4 / mov / webm …）：每个视频写一段描述，存成同名 .txt。'
          : '编辑模型训练集：目标图（修改后）旁边写编辑指令；原图放「原图文件夹」或训练集里的 _原图 子文件夹，同名配对。';
        (d0.target === 'video' ? MODES_VIDEO : MODES_PAIR).forEach(m => {
          const key = d0.target === 'video' ? 'vmode' : 'pmode';
          const c = h(`<div class="mode-card ${d0[key] === m.id ? 'on' : ''}"><b>${esc(m.name)}</b><span>${esc(m.desc)}</span></div>`);
          c.onclick = () => { d0[key] = m.id; App.saveDraft(); P.renderModes(); P.renderOpts(); };
          el.append(c);
        });
        return;
      }
      const el = $('#tag-modes'), spec = App.spec(); el.innerHTML = '';
      $('#tag-mode-hint').textContent = spec ? ({ natural: `${spec.label} 用自然语言描述效果最好`,
        tags: `${spec.label} 用 D 站标签（WD14）效果最好` + (spec.id === 'sdxl' ? '，Illustrious / NoobAI 就是用 D 站标签训练的' : '') }[spec.caption_style]
        || `${spec.label} 推荐「标签 + 自然语言」混合打标`) : '';
      MODES.forEach(m => {
        const c = h(`<div class="mode-card ${T().mode === m.id ? 'on' : ''}"><b>${m.name}</b><span>${m.desc}</span></div>`);
        c.onclick = () => { T().mode = m.id; T().mode_chosen = true; App.saveDraft(); P.renderModes(); P.renderOpts(); };
        el.append(c);
      });
    },
    renderOpts() {
      const d = T(), el = $('#tag-opts'), mode = P.curMode(); el.innerHTML = '';
      $('#tag-opt-title').textContent = { wd14: 'WD14 选项', vlm: '自然语言模型', hybrid: 'WD14 + 自然语言选项', api: 'API 设置', omni: '全模态模型', fixed: '统一指令' }[mode];
      const tg = App.state.tagger;
      const grid = h('<div class="form-grid"></div>'); el.append(grid);
      const row = (label, node, help) => { grid.append(h(`<label>${esc(label)}</label>`)); grid.append(node); if (help) grid.append(h(`<div class="fg-help">${esc(help)}</div>`)); };
      const sel = (obj, key, opts, onch) => { const s = h(`<select>${opts.map(o => `<option value="${esc(o[0])}">${esc(o[1])}</option>`).join('')}</select>`); s.value = obj[key]; s.onchange = () => { obj[key] = s.value; App.saveDraft(); onch && onch(); }; return s; };
      const num = (obj, key, step = 'any') => { const i = h(`<input type="number" step="${step}" style="width:110px">`); i.value = obj[key]; i.onchange = () => { obj[key] = parseFloat(i.value); App.saveDraft(); }; return i; };
      const txt = (obj, key, ph = '', type = 'text') => { const i = h(`<input type="${type}" placeholder="${esc(ph)}">`); i.value = obj[key] || ''; i.onchange = () => { obj[key] = i.value; App.saveDraft(); }; return i; };
      const chk = (obj, key, label) => { const c = h(`<label class="chk-row" style="justify-self:start"><input type="checkbox"><i></i><span>${esc(label)}</span></label>`); const cb = c.querySelector('input'); cb.checked = !!obj[key]; cb.onchange = () => { obj[key] = cb.checked; App.saveDraft(); }; return c; };

      if (d.target !== 'image') { P.renderMediaOpts(grid, row, sel, num, txt, chk, mode); return; }
      if (mode === 'wd14' || mode === 'hybrid') {
        const w = d.wd14;
        // 启动器「WD14 反推」已经下载过的模型直接用，不重复下载
        const lw = tg.launcher_wd14 || {};
        const inLauncher = k => lw[(tg.wd14[k] || {}).launcher || (tg.wd14[k] || {}).repo.split('/').pop()];
        let prevModel = w.model;
        row('WD14 模型', sel(w, 'model', Object.entries(tg.wd14).map(([k, v]) => [k, v.label + (inLauncher(k) ? ' · 启动器已下载' : '')]), () => {
          // PixAI 官方推荐的通用阈值是 0.3：换过去时跟着换，换回 WD 时还原成 0.35（自己改过的阈值不动）
          const was = (tg.wd14[prevModel] || {}).general_threshold || 0.35, now = (tg.wd14[w.model] || {}).general_threshold || 0.35;
          if (w.general_threshold === was) { w.general_threshold = now; App.saveDraft(); }
          prevModel = w.model; P.renderOpts();
        }),
          inLauncher(w.model) ? `直接用 WWY 启动器里下好的模型：${inLauncher(w.model)}`
            : (tg.launcher_wd14_dir && (tg.wd14[w.model] || {}).launcher ? `第一次使用会下载到 WWY 启动器的模型目录，启动器也能直接用：${tg.launcher_wd14_dir}`
              : '第一次使用会自动下载到训练器的 models/taggers'));
        row('通用标签阈值', num(w, 'general_threshold', 0.01), '越低标签越多（也越容易有错的），0.3–0.4 常用');
        row('角色标签阈值', num(w, 'character_threshold', 0.01));
        row('排除标签', txt(w, 'exclude', '逗号分隔，例如 simple background, white background'));
        row('', chk(w, 'replace_underscore', '下划线换成空格（Anima 用空格格式）'));
        row('', chk(w, 'include_rating', '加上分级标签（general / sensitive …）'));
      }
      // 选的是预设（不是自定义）就始终用当前版本的预设文字：草稿里存的可能是旧版本或者加载失败时留下的空指令
      const vp = d.vlm;
      if (vp && vp.preset !== 'custom' && tg.prompts[vp.preset] && vp.prompt !== tg.prompts[vp.preset]) { vp.prompt = tg.prompts[vp.preset]; App.saveDraft(); }
      if (mode === 'vlm' || mode === 'hybrid') {
        const v = d.vlm;
        if (mode === 'hybrid') grid.append(h('<div style="grid-column:1/-1;border-top:1px solid var(--line);margin:4px 0"></div>'));
        // 启动器「图片反推」已经下载过的自然语言模型直接用，不重复下载
        const lv = tg.launcher_vlm || {};
        const vlmInLauncher = k => lv[((tg.vlm[k] || {}).repo || '').replace('/', '__')];
        row('自然语言模型', sel(v, 'model', Object.entries(tg.vlm).map(([k, x]) => [k, `${x.label} · 约 ${x.size_gb} GB` + (vlmInLauncher(k) ? ' · 启动器已下载' : '')]), () => P.renderOpts()),
          vlmInLauncher(v.model) ? `直接用 WWY 启动器里下好的模型：${vlmInLauncher(v.model)}` : '');
        row('精度', sel(v, 'quant', [['auto', '自动（按剩余显存选，推荐）'], ['bf16', 'bf16（质量最好，显存够就选它）'], ['8bit', '8bit（显存减半）'], ['4bit', '4bit（显存最小，略降质量）']]),
          '第一次使用会自动下载模型到 models/taggers；训练时不要同时反推，会抢显存');
        if (v.model === 'toriigate') {
          row('描述格式', sel(v, 'torii_format', [['long', '详细（2–5 段）'], ['short', '简短']]));
          row('', chk(v, 'use_names', '识别并写出角色名'));
        } else {
          const pre = sel(v, 'preset', PRESETS,
            () => { if (v.preset !== 'custom') { v.prompt = tg.prompts[v.preset]; App.saveDraft(); } P.renderOpts(); });
          row('提示词模板', pre);
          const ta = h('<textarea rows="4"></textarea>'); ta.value = v.prompt || ''; ta.onchange = () => { v.prompt = ta.value; v.preset = 'custom'; App.saveDraft(); };
          row('给模型的指令', ta);
        }
        row('最长输出', num(v, 'max_tokens', 1), 'token 数，详细描述 400–600 足够');
        if (mode === 'hybrid') {
          row('', chk(v, 'feed_tags', '把 WD14 标签交给自然语言模型参考（描述更准）'));
          row('', chk(d, 'hybrid_keep_tags', '标签文件里保留 WD14 标签（关掉则只写自然语言）'));
        }
      }
      if (mode === 'api') {
        const a = d.api;
        const pre = h(`<select>${tg.api_presets.map(x => `<option>${esc(x.name)}</option>`).join('')}<option>自定义</option></select>`);
        pre.value = a.preset || '自定义';
        pre.onchange = () => { const x = tg.api_presets.find(x => x.name === pre.value); a.preset = pre.value; if (x) { a.base_url = x.base_url; a.model = x.model; } App.saveDraft(); P.renderOpts(); };
        row('服务商', pre);
        row('接口地址', txt(a, 'base_url', 'https://…/v1'), 'OpenAI 兼容格式（…/v1/chat/completions）');
        row('API Key', txt(a, 'api_key', 'sk-…', 'password'), '只保存在本机 data/draft.json');
        row('模型名', txt(a, 'model', '必须是支持图片输入的模型'));
        row('同时请求数', num(a, 'concurrency', 1));
        row('', chk(a, 'fallback_local', 'API 拒答时用本地模型补上'));
        row('补拒答的本地模型', sel(a, 'fallback_model', Object.entries(tg.vlm).map(([k, x]) => [k, `${x.label} · 约 ${x.size_gb} GB`])),
          '拒答的图在 API 跑完后统一用它反推，用上面同一段指令（ToriiGate 用它自己的格式）；需要训练环境，第一次用会下载模型');
        const v = d.vlm;
        const pre2 = sel(v, 'preset', PRESETS,
          () => { if (v.preset !== 'custom') { v.prompt = tg.prompts[v.preset]; App.saveDraft(); } P.renderOpts(); });
        row('提示词模板', pre2);
        const ta = h('<textarea rows="4"></textarea>'); ta.value = v.prompt || ''; ta.onchange = () => { v.prompt = ta.value; v.preset = 'custom'; App.saveDraft(); };
        row('给模型的指令', ta);
        const tb = h('<div class="row"><button class="btn btn-sm">测试连接</button><span class="hint" style="margin:0"></span></div>');
        tb.querySelector('button').onclick = async () => {
          tb.querySelector('span').textContent = '测试中…';
          const r = await api('tag.test_api', { api: a });
          tb.querySelector('span').textContent = r.message; tb.querySelector('span').className = 'hint ' + (r.ok ? 'ok' : 'bad');
        };
        row('', tb);
      }
    },
    renderMediaOpts(grid, row, sel, num, txt, chk, mode) {
      const d = T(), m = d.media, tg = App.state.tagger, v = d.vlm, video = d.target === 'video';
      const qwen = Object.entries(tg.vlm).filter(([k]) => /^qwen3vl/.test(k));
      if (mode === 'vlm') {
        if (!/^qwen3vl/.test(v.model)) { v.model = 'qwen3vl8b'; App.saveDraft(); }
        row('看图模型', sel(v, 'model', qwen.map(([k, x]) => [k, `${x.label} · 约 ${x.size_gb} GB`])), video ? '看视频 / 一次看几张图要用 Qwen3-VL' : '原图和目标图一起看，要用 Qwen3-VL');
        row('精度', sel(v, 'quant', [['auto', '自动（按剩余显存选，推荐）'], ['bf16', 'bf16'], ['8bit', '8bit'], ['4bit', '4bit']]));
      }
      if (mode === 'omni') {
        row('全模态模型', sel(m, 'omni_model', Object.entries(tg.omni).map(([k, x]) => [k, `${x.label} · 下载约 ${x.size_gb} GB`])),
          '能直接听视频里的声音，sound: 写得更准；都用 4bit 加载。Qwen3-Omni 效果最好但慢、下载大，24 GB 显卡只适合 30 秒以内的片段。');
      }
      if (mode === 'api') P.renderApiRows(row, txt, num, chk, sel);
      if (mode === 'fixed') {
        const ta = h('<textarea rows="3" placeholder="例如：Colorize this black-and-white line art with vivid colors."></textarea>'); ta.value = m.fixed_text || '';
        ta.onchange = () => { m.fixed_text = ta.value; App.saveDraft(); };
        row('指令内容', ta, '每张目标图都写这一句（前面会加上触发词）。');
        return;
      }
      if (video) {
        row('描述格式', sel(m, 'preset', VIDEO_PRESET_NAMES, () => P.renderOpts()));
        if (m.preset === 'custom') { const ta = h('<textarea rows="4"></textarea>'); ta.value = m.prompt || tg.video_prompts.h3; ta.onchange = () => { m.prompt = ta.value; App.saveDraft(); }; row('给模型的指令', ta); }
        else row('', h(`<div class="hint" style="margin:0">${esc(tg.video_prompts[m.preset] || '')}</div>`));
        if (mode !== 'api') {
          row('抽帧频率（每秒几帧）', num(m, 'video_fps', 0.5), '默认每秒 2 帧；短片段可以调到 4');
          row('最多看几帧', num(m, 'max_frames', 1), '帧越多越准，也越吃显存；24 GB 显卡 24–32 帧');
        }
        row('', chk(m, 'dialogue', '转写对白（Whisper），写成 H3 的 <d>[语言] …</d>'));
        row('转写模型', sel(m, 'whisper_model', Object.entries(tg.whisper).map(([k, x]) => [k, x.label])), '第一次使用自动下载（约 1.6 GB）。');
        row('对白语言', txt(m, 'whisper_lang', '留空自动识别；例如 zh / en / ja'));
      } else {
        row('原图文件夹', (() => {
          const w = h('<div class="row" style="gap:6px"><input type="text" placeholder="留空：用训练集里的 _原图 子文件夹" style="flex:1"><button class="btn sm">选择</button></div>');
          const i = w.querySelector('input'); i.value = m.control_dir || '';
          i.onchange = () => { m.control_dir = i.value.trim(); App.saveDraft(); P.dirHint(); };
          w.querySelector('button').onclick = async () => { const p = await App.pick({ title: '选择原图文件夹', start: m.control_dir || d.dir }); if (p) { m.control_dir = p; App.saveDraft(); P.renderOpts(); P.dirHint(); } };
          return w;
        })(), '原图和目标图同名（扩展名可以不同）；多张原图用 名字_0、名字_1 …');
        row('指令格式', sel(m, 'edit_preset', EDIT_PRESET_NAMES, () => P.renderOpts()));
        if (m.edit_preset === 'custom') { const ta = h('<textarea rows="4"></textarea>'); ta.value = m.prompt || tg.edit_prompts.short; ta.onchange = () => { m.prompt = ta.value; App.saveDraft(); }; row('给模型的指令', ta); }
        else row('', h(`<div class="hint" style="margin:0">${esc(tg.edit_prompts[m.edit_preset] || '')}</div>`));
        row('', chk(m, 'describe_target', '指令后面再加一句描述目标图'));
      }
      row('最长输出', num(v, 'max_tokens', 1), 'token 数');
    },
    renderApiRows(row, txt, num, chk, sel) {
      const d = T(), a = d.api, tg = App.state.tagger;
      const pre = h(`<select>${tg.api_presets.map(x => `<option>${esc(x.name)}</option>`).join('')}<option>自定义</option></select>`);
      pre.value = a.preset || '自定义';
      pre.onchange = () => { const x = tg.api_presets.find(x => x.name === pre.value); a.preset = pre.value; if (x) { a.base_url = x.base_url; a.model = x.model; } App.saveDraft(); P.renderOpts(); };
      row('服务商', pre);
      row('接口地址', txt(a, 'base_url', 'https://…/v1'), 'OpenAI 兼容格式（…/v1/chat/completions），要支持一次发多张图');
      row('API Key', txt(a, 'api_key', 'sk-…', 'password'), '只保存在本机 data/draft.json');
      row('模型名', txt(a, 'model', '必须是支持图片输入的模型'));
      row('同时请求数', num(a, 'concurrency', 1));
    },
    async start() {
      const d = T();
      if (!d.mode_chosen) d.mode = specMode();
      if (!d.target_chosen || d.target_spec !== (App.spec() || {}).id) d.target = specTarget();   // 手动选的只对当时的底模有效
      const mode = P.curMode();
      if (!d.dir) { App.toast('先选择训练集文件夹', 'bad'); return; }
      if (mode !== 'api' && !App.state.env.env) {
        const st = await api('env.status'); App.state.env = st;
        if (!st.env) { App.toast('本地反推需要先安装训练环境；API 反推不需要', 'bad', '去安装', () => App.go('settings'), 10000); return; }
      }
      const training = (App.queue ? App.queue.tasks : []).some(t => t.status === 'running');
      if (training && mode !== 'api' && !(await App.confirm('正在训练', '现在有任务在训练，本地反推会和训练抢显存，可能导致训练显存不足报错。仍然开始吗？', '仍然开始', true))) return;
      let hasTags = true;   // 文件夹里一个标签文件都没有（也没有子文件夹）就不用问「覆盖」了
      if (d.existing === 'overwrite') {
        try { const r = await api('fs.list', { path: d.dir, exts: [d.ext || '.txt'] }); hasTags = r.files.length > 0 || r.dirs.length > 0; } catch (e) { /* 查不到就照常确认 */ }
      }
      if (d.existing === 'overwrite' && hasTags && !(await App.confirm('覆盖已有标签', '已有的标签文件会被覆盖（不会备份）。确定开始吗？', '开始反推'))) return;
      const media = Object.assign({}, d.media, d.target === 'pair' ? { preset: d.media.edit_preset } : {});
      const cfg = { dataset_dir: d.dir, mode, target: d.target, media, wd14: d.wd14, vlm: d.vlm, api: d.api, hybrid_keep_tags: d.hybrid_keep_tags,
        out: { trigger: d.trigger, existing: d.existing, ext: d.ext } };
      try { jobId = await api('tag.start', { cfg }); } catch (e) { App.toast(e.message, 'bad'); return; }
      $('#tag-log').innerHTML = ''; P.watch();
    },
    watch() {
      clearInterval(timer);
      $('#tag-start').disabled = true; $('#tag-stop').disabled = false; $('#tag-resume').style.display = 'none';
      timer = setInterval(App.poll(async () => {
        const j = await api('jobs.get', { id: jobId, log: 300 }).catch(() => null);
        if (!j) return;
        $('#tag-prog i').style.width = (j.progress || 0) * 100 + '%';
        $('#tag-prog').classList.toggle('indet', j.status === 'running' && !j.progress);
        $('#tag-prog-text').textContent = j.progress_text || '';
        const box = $('#tag-log'); box.innerHTML = (j.log || []).map(l => `<div class="${/失败|出错|Error/.test(l) ? 'l-err' : ''}">${esc(l)}</div>`).join(''); box.scrollTop = box.scrollHeight;
        if (j.status !== 'running') {
          clearInterval(timer); $('#tag-start').disabled = false; $('#tag-stop').disabled = true;
          P.refreshResume();
          if (j.status === 'done') {
            $('#tag-prog-text').textContent = `完成：写入 ${j.result.count} 个标签文件${j.result.refused ? `（${j.result.refused} 张被 API 拒答，本地模型补上 ${j.result.local} 张）` : ''}${j.result.failed ? `，${j.result.failed} 张失败` : ''}`;
            App.toast('反推完成', 'ok', '去编辑标签', () => P.goEdit(), 10000);
            // 用这次反推的文件夹和触发词（反推途中界面上可能已经换到别的文件夹了）
            const dir = j.result.dataset_dir || T().dir;
            App.draft.editor_dir = dir; App.saveDraft();
            if (T().auto_trigger === true) App.autoTrigger(dir, j.result.trigger);
          } else if (j.status === 'failed') {
            App.modal({ title: '反推失败', bad: true, body: `<div class="issue"><b>${esc(j.error)}</b></div><div class="code-box" style="max-height:240px">${esc((j.log || []).slice(-25).join('\n'))}</div>`, buttons: [{ label: '关闭' }] });
          }
        }
      }), 1000);
    },
    goEdit() { App.draft.editor_dir = T().dir; App.saveDraft(true); App.go('editor'); },
  };
})();
