/* 06 训练中测试：每 N 步用固定提示词 / 种子出一组图，表格对比不同步数的效果 */
(function () {
  const { $, esc, h, api } = App;
  let timer = null, curTask = null;
  const comparisonTypes = new Set(['anima', 'anima29', 'moss', 'krea2']);
  const comparisonChoices = new Map();
  const hasTrainingPreview = spec => !['AI Toolkit', 'DiffSynth'].includes(spec.engine);

  function prependMainTrigger(prompts, main) {
    const normalize = text => text.replaceAll('_', ' ').trim().toLowerCase();
    const key = normalize(main);
    for (const row of prompts) {
      if (!row.prompt?.trim()) continue;
      const rest = row.prompt.split(',').filter(part => normalize(part) !== key).join(',').trim().replace(/^,+\s*/, '');
      row.prompt = rest ? `${main}, ${rest}` : main;
    }
  }

  async function browseOutputFolder(path, samples) {
    const title = samples ? '本地测试图文件夹' : 'LoRA 文件夹';
    const body = h(`<div><div class="row"><input class="grow" readonly aria-label="文件夹路径"><button class="btn btn-sm" type="button">复制路径</button></div><div data-output-files style="margin-top:12px">正在读取…</div></div>`);
    const field = body.querySelector('input');
    field.value = path;
    body.querySelector('button').onclick = async () => {
      field.select();
      try { await navigator.clipboard.writeText(path); App.toast('已复制文件夹路径', 'ok'); }
      catch (e) { field.focus(); field.select(); App.toast('路径已选中，可按 Ctrl+C 复制'); }
    };
    App.modal({ title, body, wide: true, buttons: [{ label: '关闭' }] });
    const list = body.querySelector('[data-output-files]');
    try {
      const { files } = await api('fs.list', { path, exts: samples ? ['.png', '.jpg', '.jpeg', '.webp', '.mp4'] : ['.safetensors'] });
      list.replaceChildren();
      if (!files.length) { list.textContent = samples ? '这个文件夹还没有测试图。' : '这个文件夹还没有 LoRA 权重。'; return; }
      const rows = document.createElement('ul');
      for (const file of files) {
        const item = document.createElement('li');
        if (samples) {
          const link = document.createElement('a');
          link.href = '/file?path=' + encodeURIComponent(file.path);
          link.target = '_blank';
          link.rel = 'noopener';
          link.textContent = file.name;
          item.append(link);
        } else item.textContent = file.name;
        rows.append(item);
      }
      list.append(rows);
    } catch (e) { list.textContent = e.message; }
  }

  async function openOutputFolder(path, samples = false) {
    const browse = () => browseOutputFolder(path, samples);
    try {
      await App.openDir(path, true);
      if (!App.noDesk) App.toast('已请求打开文件夹。如果窗口没有弹出，可在页面查看。', '', '在页面查看', browse, 9000);
    } catch (e) { await browse(); }
  }

  function comparisonSelect(select, type, path, trainingModel) {
    if (!comparisonChoices.has(type)) {
      comparisonChoices.set(type, api('samples.comparison_models', { model_type: type }).catch(error => {
        comparisonChoices.delete(type);
        throw error;
      }));
    }
    comparisonChoices.get(type).then(items => {
      if (!select.isConnected) return;
      for (const item of items) {
        if (item.path !== trainingModel) select.add(new Option(item.name, item.path));
      }
      if (path && !items.some(x => x.path === path)) select.add(new Option(App.base(path), path));
      select.value = path || '';
      select.disabled = false;
    }).catch(() => {
      if (select.isConnected) select.options[0].textContent = '暂时无法读取底模，刷新后重试';
    });
  }

  function turboBlock(spec, params = {}, models = {}) {
    if (spec?.id !== 'krea2') return '';
    if (!models.turbo) return '这个任务没有配置 Turbo 模型';
    const reasons = [];
    if (Number(params.blocks_to_swap) > 0) reasons.push(`开启了 ${params.blocks_to_swap} 层块交换`);
    if (params.quant === 'convrot' || /convrot|int8/i.test(App.base(models.dit || ''))) reasons.push('使用 INT8 ConvRot');
    return reasons.join('，');
  }

  async function taskTurboBlock(task, spec) {
    const block = turboBlock(spec, task.params, task.models);
    if (block || spec?.id !== 'krea2' || task.status !== 'running') return block;
    const log = await api('queue.log', { id: task.id, tail: 4000 }).catch(() => []);
    const command = log.findLast(line => line.startsWith('$ ') && line.includes('krea2_train_network.py'));
    return command && !/\s--turbo_dit\s/.test(command) ? '这个任务开训时没有加载 Turbo' : '';
  }

  function promptsForModel(prompts, spec, block, useTurbo = false) {
    if (!block || spec?.id !== 'krea2') return prompts;
    return prompts.map(p => {
      if (p.sample_dit || (p.model !== 'turbo' && !useTurbo)) return p;
      const { model, ...raw } = p;
      if (Number(raw.steps) === 8 && Number(raw.cfg) === 1) {
        raw.steps = spec.sample_defaults.steps;
        raw.cfg = spec.sample_defaults.cfg;
      }
      return raw;
    });
  }

  const P = App.pages.sample = {
    init() {
      const bind = (id, key, conv) => { $(id).onchange = e => { const s = App.cur().sample; s[key] = conv(e.target); App.saveDraft(); P.hint(); }; };
      bind('#s-enabled', 'enabled', t => t.checked);
      bind('#s-steps', 'every_n_steps', t => parseInt(t.value || '0', 10));
      bind('#s-epochs', 'every_n_epochs', t => parseInt(t.value || '0', 10));
      bind('#s-first', 'at_first', t => t.checked);
      bind('#s-clear-old', 'clear_old', t => t.checked);
      // 训练中途改提示词：把这里的提示词写进正在训练的任务，下一次出测试图起生效
      $('#s-apply').onclick = App.poll(async () => {
        const t = P.running(); if (!t) return;
        const spec = App.spec(t.model_type), sample = App.cur().sample;
        const input = sample.prompts.map(p => ({ ...p }));
        try {
          const block = input.some(p => p.model === 'turbo') || t.sample.use_turbo ? await taskTurboBlock(t, spec) : '';
          const prompts = promptsForModel(input, spec, block, t.sample.use_turbo);
          await api('samples.update_prompts', { id: t.id, prompts });
          App.toast(`已用到「${t.name}」，下一组按新提示词出图${block ? `，使用训练底模（${block}）` : ''}`, 'ok');
        } catch (e) { App.toast(e.message, 'bad'); }
        App.tick();
      });
      $('#s-clear').onclick = async () => {
        const t = P.task(); if (!t) return;
        if (!(await App.confirm('清空测试图', `删除「${esc(t.name)}」保存位置里的全部测试图：<br>${esc(t.output_dir + App.sep(t.output_dir))}sample<br><br>LoRA 文件不受影响。`, '删除', true))) return;
        try { const n = await api('samples.clear', { id: t.id }); App.toast(`已删除 ${n} 张测试图`, 'ok'); } catch (e) { App.toast(e.message, 'bad'); }
        P._gridSig = null; P.loadGrid();
      };
      App.$$('#s-mode button').forEach(b => b.onclick = () => {
        App.cur().sample.follow_save = b.dataset.v === 'follow'; App.saveDraft(); P.renderMode(); P.hint();
      });
      $('#s-turbo').onchange = e => {
        const s = App.cur().sample; s.use_turbo = e.target.checked;
        const spec = App.spec(); const d = e.target.checked ? { steps: 8, cfg: 1 } : { steps: spec.sample_defaults.steps, cfg: spec.sample_defaults.cfg };
        s.prompts.forEach(p => Object.assign(p, d)); App.saveDraft(); P.renderPrompts(); P.hint();
      };
      $('#s-add').onclick = () => { const s = App.cur().sample; const last = s.prompts[s.prompts.length - 1] || App.spec().sample_defaults; s.prompts.push(Object.assign({}, last, { prompt: '' })); s.auto_default = false; App.saveDraft(); P.renderPrompts(); };
      $('#s-defaults').onclick = () => P.loadDefaults(true);
      $('#s-trigger').onclick = async () => {
        const config = App.cur();
        if (!config.sample.prompts.some(p => p.prompt?.trim())) {
          App.toast('请先填写正向提示词', 'bad');
          return;
        }
        const dir = App.params().dataset_dir;
        try {
          const info = dir ? await api('trigger.get', { dir }) : null;
          if (App.cur() !== config || App.params().dataset_dir !== dir) return;
          const main = (info?.main || '').trim();
          if (!main) { App.toast('当前训练集还没有保存主触发词，请先在「标签编辑 → 触发词」里应用。', 'warn'); return; }
          prependMainTrigger(config.sample.prompts, main);
          config.sample.auto_default = false;
          App.saveDraft(); P.renderPrompts();
          App.toast(`已把主触发词「${main}」放在开头`, 'ok');
        } catch (error) { App.toast(error.message, 'bad'); }
      };
      $('#s-task').onchange = e => { curTask = e.target.value; P.loadGrid(); };
      $('#s-edit-task').onclick = () => P.editTaskPrompts();
      $('#s-refresh').onclick = () => P.loadGrid();
      $('#s-open-samples').onclick = () => {
        const dir = P.task()?.output_dir;
        if (dir) openOutputFolder(dir + App.sep(dir) + 'sample', true);
      };
      $('#s-open-lora').onclick = () => {
        const dir = P.task()?.output_dir;
        if (dir) openOutputFolder(dir);
      };
      App.on('model_type', () => { if (App.page === 'sample') P.show(); });
    },
    show() {
      const spec = App.spec();
      if (!spec) { $('#s-prompts').innerHTML = '<div class="hint">先到「模型设置」选择底模。</div>'; return; }
      const s = App.cur().sample;
      const available = hasTrainingPreview(spec);
      $('#s-enabled').checked = available && !!s.enabled; $('#s-steps').value = s.every_n_steps || 0; $('#s-epochs').value = s.every_n_epochs || 0;
      App.$$('#s-enabled, #s-steps, #s-epochs, #s-first, #s-clear-old, #s-add, #s-defaults, #s-trigger, #s-mode button')
        .forEach(control => { control.disabled = !available; });
      $('#s-first').checked = !!s.at_first; $('#s-clear-old').checked = !!s.clear_old;
      P.renderMode();
      const hasTurbo = spec.slots.some(x => x.key === 'turbo');
      $('#s-turbo-wrap').hidden = !hasTurbo; $('#s-turbo').checked = !!s.use_turbo;
      const hasAlt = spec.slots.some(x => x.key === 'sample_dit');
      $('#s-model-wrap').hidden = !hasAlt;
      if (hasAlt) P.loadSampleModels();
      P.renderPrompts(); P.hint(); P.renderTasks();
      // 旧版本存下的默认提示词（没有 auto_default 标记）：内容还是当时的默认值就当作没改过，换成新的标准写法
      const OLD = ['a photo of a young woman standing on a city street at dusk, natural light', 'masterpiece, best quality, 1girl, solo, looking at viewer, upper body'];
      if (s.auto_default === undefined && s.prompts.length === 1 && OLD.includes((s.prompts[0].prompt || '').trim())) s.auto_default = true;
      if (available && s.auto_default) P.loadDefaults(false);
      const grid = App.poll(() => P.loadGrid());
      clearInterval(timer); timer = setInterval(() => { const t = P.task(); if (t && t.status === 'running') return grid(); }, 5000);
    },
    hide() { clearInterval(timer); },
    // 测试出图用的主模型（MOSS：比如用 Base 练、用 SFT 出图）；和「模型设置」里的「测试出图用的主模型」是同一个设置
    async loadSampleModels() {
      const spec = App.spec(), c = App.cur(), sel = $('#s-model');
      const cur = c.models.sample_dit || '';
      sel.innerHTML = `<option value="">和训练用的主模型一样</option>${cur ? `<option value="${esc(cur)}">${esc(App.base(cur))}</option>` : ''}`;
      sel.value = cur;
      sel.onchange = () => { c.models.sample_dit = sel.value; App.saveDraft(); P.hint(); };
      let res; try { res = await api('models.list', { model_type: spec.id }); } catch (e) { return; }
      if (App.spec() !== spec) return;
      const cands = (res.slots && res.slots.sample_dit) || [];   // 允许选择未验证的量化出图模型
      sel.innerHTML = '<option value="">和训练用的主模型一样</option>' + cands.map(x => `<option value="${esc(x.path)}">${esc(x.name)}</option>`).join('')
        + (cur && !cands.some(x => x.path === cur) ? `<option value="${esc(cur)}">自选：${esc(cur)}</option>` : '');
      sel.value = c.models.sample_dit || '';
    },
    // 标准正向 / 负向提示词：按底模和选的主模型系列（SDXL 的 Illustrious / NoobAI / Pony 写法不同）向后端要
    async loadDefaults(force) {
      const spec = App.spec(), c = App.cur(); if (!spec) return;
      const d = await api('sample.defaults', { model_type: spec.id, models: c.models })
        .catch(() => spec.sample_defaults);
      const s = c.sample;
      if (!force && !s.auto_default) return;   // 等结果期间用户改过了
      if (force && s.prompts.length) {
        // 恢复提示词只改第一条的文案，保留对照行和每行的采样参数。
        Object.assign(s.prompts[0], { prompt: d.prompt || '', negative: d.negative || '' });
        App.saveDraft();
        if (App.page === 'sample') P.renderPrompts();
        return;
      }
      const keep = s.use_turbo ? { steps: 8, cfg: 1 } : {};
      const next = [Object.assign({}, d, keep)];
      if (!force && JSON.stringify(next) === JSON.stringify(s.prompts)) return;
      s.prompts = next; s.auto_default = true; App.saveDraft();
      if (App.page === 'sample') P.renderPrompts();
    },
    // 默认跟随「每几轮保存一次」：每存一个 LoRA 出一组图，测试图和保存的文件一一对应
    renderMode() {
      const s = App.cur().sample, p = App.params(), follow = s.follow_save !== false;
      App.$$('#s-mode button').forEach(b => b.classList.toggle('on', (b.dataset.v === 'follow') === follow));
      $('#s-custom').hidden = follow;
      const n = parseInt(p.save_every_n_epochs || 0, 10);
      $('#s-follow-text').hidden = !follow;
      $('#s-follow-text').innerHTML = n > 0
        ? `每 <b>${n}</b> 轮出一组，和保存的 LoRA 一一对应<span class="muted">（在「高级参数 → 每几轮保存一次」里改）</span>`
        : '「每几轮保存一次」是 0（只保存最终结果），训练结束时出一组';
    },
    hint() {
      const spec = App.spec(), s = App.cur().sample, c = App.cur(), p = App.params();
      const msgs = [];
      const alternate = comparisonTypes.has(spec.id) && s.prompts[1]?.sample_dit;
      $('#s-turbo').checked = !alternate && !!s.use_turbo;
      $('#s-turbo').disabled = !!alternate;
      $('#s-model').disabled = !!alternate;
      if (alternate) {
        msgs.push(`每到测试点，第 1 条用训练底模，第 2 条用 ${App.base(alternate)}。两条各用自己的提示词、共用这次测试点的 LoRA。若开了训练前对照图，初次出图还没有训练更新。跑起来后，可在下方选任务并点「编辑测试提示词」修改下一组。`);
      } else if (spec.id === 'krea2') {
        if (s.use_turbo && !c.models.turbo) msgs.push('没有选择 Turbo 模型，会改用 RAW 出图（到「模型设置」可以选或下载 Turbo）。');
        if (s.use_turbo && c.models.turbo && (p.blocks_to_swap > 0)) msgs.push('开了块交换，Turbo 出图不能和块交换同时用，会自动改用 RAW 出图。');
        if (!s.use_turbo) msgs.push('RAW 出图需要 CFG（约 5.5）和 28 步左右，比较慢；不开 CFG 会糊。');
        const rowsTurbo = (s.prompts || []).map((x, i) => (i > 0 && x.model === 'turbo') ? i + 1 : 0).filter(Boolean);
        if (rowsTurbo.length && !s.use_turbo) {
          const who = `第 ${rowsTurbo.join('、')} 条`, tp = (c.models || {}).turbo || '';
          if (!tp) msgs.push(`${who}选了 Turbo，但「模型设置」里没有选 Turbo 模型，出图时那几条仍用训练底模。`);
          else if ((p.blocks_to_swap || 0) > 0 || p.quant === 'convrot' || /convrot|int8/i.test((c.models || {}).dit || ''))
            msgs.push(`${who}选了 Turbo，但当前是 int8 ConvRot / 开了块交换，Turbo 用不了，出图时仍用训练底模（要用 Turbo：换 fp8 或 bf16 主模型、关掉块交换）。`);
          else msgs.push(`${who}出图时会临时换成 Turbo 模型（只换这一条的底模，训练不受影响；首次换权重会多等一会儿）。`);
        }
      } else if (spec.id === 'moss') {
        if (s.use_turbo) msgs.push('加速出图用 8 步加速 LoRA（' + (c.models.turbo ? '模型设置里选的那个' : '没选就自动在模型库的 loras 文件夹里找 MOSS-SFT-8step-DMD') + '），8 步、CFG 1。');
        if (c.models.sample_dit) msgs.push('测试图用「模型设置 → 测试出图用的主模型」里选的主模型出（只在 bf16、不开 int8 时生效）。');
        if (!s.use_turbo) msgs.push('MOSS-Image 测试图按官方方式出：CFG 3、出图时跳过第 22 层，反向提示词用官方推荐的负面 tag；官方默认 50 步，测试用 40 步（28 步细节不够）。提示词用英文自然语言长句效果最好（也支持中文和 tag 串）。');
      } else if (spec.id === 'moss_native') {
        msgs.push('MOSS 专用引擎：每次只用第 1 条提示词出 1 张，固定 50 步；只能按轮出（自定义间隔填「每几轮」）。');
      } else if (spec.id === 'sdxl') {
        msgs.push('SDXL 测试图用训练中的大模型 + 当前 LoRA 生成，28 步、CFG 5–7 即可；采样器在「高级参数 → 其他」里改。');
        if (/pony/i.test(c.models.dit || '') && !/score_\d/.test(s.prompts.map(x => x.prompt).join(' ')))
          msgs.push('Pony 模型的提示词建议在前面加 score_9, score_8_up, score_7_up。');
      } else if (/^minimax_h3/.test(spec.id)) {
        msgs.push(spec.id === 'minimax_h3' ? 'H3 测试出 mp4 视频（带声音），帧数跟随「每段帧数」；没有 CFG 和反向提示词（CFG 这一格不起作用）。出一段 5 秒视频在 3090 上要几分钟，间隔别设太密。'
          : 'H3 图像模式出 png；没有 CFG 和反向提示词。提示词结尾写 sound: silence，和训练集一致。');
        if (p.loss_method === 'adapter') msgs.push('⚠ 用训练适配器训练时，测试图是去蒸馏后的模型出的，偏淡、像低 CFG，不代表最终效果。');
        msgs.push('出图前要先加载文本编码器 Qwen3-VL-32B，开了分层交换时第一次出图要多等一两分钟。');
      } else if (spec.id === 'qwen_image_edit') {
        msgs.push('编辑模型的测试图要给原图：每条提示词下面选一张原图，提示词写编辑指令，没填原图的那条不出图。CFG 4 左右、30 步。');
      } else if (spec.engine === 'AI Toolkit') {
        msgs.push(`${spec.label} 用 AI Toolkit 训练，训练中不出测试图；按步数保存的 LoRA 拿到 ComfyUI / WebUI 里出图对比。`);
      } else if (spec.id === 'zimage' || spec.id === 'flux2') {
        msgs.push(`${spec.label} 测试图：base 版要 CFG（4 左右）和 25–30 步。`);
      } else if (spec.id === 'qwen_image21') {
        msgs.push('Qwen-Image-2.1 用 DiffSynth-Studio 训练，训练中不出测试图；每轮保存的 LoRA 拿到 ComfyUI / WebUI 里出图对比。');
      } else if (spec.id === 'qwen_image') {
        msgs.push('Qwen-Image 测试图：CFG 4 左右、30 步；中英文提示词都可以。');
      } else msgs.push('Anima 测试图用训练中的模型 + 当前 LoRA 直接生成，30 步左右即可。');
      if (s.enabled && s.follow_save === false && !(s.every_n_steps > 0) && !(s.every_n_epochs > 0)) msgs.push('⚠ 没设置间隔，只会在训练开始前（如果勾了）出图。');
      $('#s-hint').textContent = msgs.join(' ');
    },
    // 底模需要的额外输入：编辑模型要原图，H3 首尾帧训练要首帧 / 尾帧
    promptExtras(spec, p) {
      if (spec.control === 'edit') return [{ k: 'control_image', ph: '测试用的原图（必填，多张用 ; 分隔）' }];
      if (spec.id === 'minimax_h3' && p.h3_task === 'ref2va') return [{ k: 'control_image', ph: '参考图 / 参考视频（Ref2VA 测试要用，多个用 ; 分隔）' }];
      if (spec.id === 'minimax_h3' && p.h3_task === 'fl2va') return [{ k: 'first_frame', ph: '首帧图片（首尾帧训练出测试视频要用）' }, { k: 'last_frame', ph: '尾帧图片（可选）' }];
      return [];
    },
    // 每条提示词下面的「出图底模」选择框。哪些底模可选由该底模的 Spec 声明（sample_model_choices）；
    // 没声明的底模（没有加速/备用出图模型）不显示这个框。第 1 条固定训练底模，其余条可以另选。
    modelSelect(i, p, s, spec, models, block) {
      if (comparisonTypes.has(spec.id)) {
        if (i === 1) {
          const base = p.model === 'turbo' && !p.sample_dit ? '沿用已设置的 Turbo' : '沿用训练中预览底模';
          return `<div class="pmodel"><label class="pm-tag">对照底模</label><select data-comparison disabled aria-label="第 2 条出图底模"><option value="">${base}</option></select></div>`;
        }
        if (i === 0 && (s.prompts[1]?.sample_dit || (!s.use_turbo && !(spec.id === 'moss' && models.sample_dit)))) {
          return `<div class="pmodel"><span class="pm-tag">底模</span><select disabled><option>${esc(models.dit ? App.base(models.dit) : '训练底模')}（训练底模）</option></select></div>`;
        }
      }
      const choices = spec.sample_model_choices || [];
      if (!choices.length) return '';
      if (block) {
        return `<div class="pmodel"><span class="pm-tag">底模</span><select disabled title="${esc(block)}"><option>训练底模（当前配置无法使用 Turbo）</option></select></div>`;
      }
      if (s.use_turbo) {
        return `<div class="pmodel"><span class="pm-tag">底模</span><select disabled title="开了「加速出图」，所有提示词都用加速模型出图"><option>加速出图（全部用加速模型）</option></select></div>`;
      }
      if (i === 0) {
        return `<div class="pmodel"><span class="pm-tag">底模</span><select disabled title="第 1 条固定用训练底模出图"><option>训练底模（固定）</option></select></div>`;
      }
      const opts = ['<option value="">训练底模</option>'].concat(choices.map(c => {
        const path = models[c.slot] || '';
        const label = c.label + (path ? '（' + App.base(path) + '）' : '（未在「模型设置」里选择）');
        return `<option value="${esc(c.value)}"${path ? '' : ' disabled'}>${esc(label)}</option>`;
      })).join('');
      return `<div class="pmodel"><span class="pm-tag">底模</span><select data-k="model" title="这一条出图时用哪个底模（只影响出图，训练仍用训练底模）">${opts}</select></div>`;
    },
    renderPrompts() {
      const c = App.cur();
      if (!hasTrainingPreview(App.spec() || {})) {
        $('#s-prompts').textContent = '此训练引擎使用保存的 LoRA 在 ComfyUI 或 WebUI 里测试。';
        P.renderApply();
        return;
      }
      P.drawPrompts({ s: c.sample, el: $('#s-prompts'), spec: App.spec() || {}, params: App.params(), models: c.models || {}, changed: rerender => {
        c.sample.auto_default = false;
        App.saveDraft(); P.renderApply();
        if (rerender) P.hint();
      } });
      P.renderApply();
    },
    drawPrompts(options) {
      const { s, el, spec, params, models, changed } = options;
      const block = options.turboBlock ?? turboBlock(spec, params, models);
      el.innerHTML = '';
      const extra = P.promptExtras(spec, params), noNeg = /^minimax_h3/.test(spec.id || '');
      const dflt = spec.sample_defaults || {};
      const refresh = () => { P.drawPrompts(options); changed(true); };
      s.prompts.forEach((p, i) => {
        const r = h(`<div class="prompt-row"><div class="pi">${i + 1}</div>
          <div><textarea data-k="prompt" placeholder="提示词"></textarea>${noNeg ? '' : '<input type="text" data-k="negative" placeholder="反向提示词（可选）" style="margin-top:4px">'}
          ${extra.map(x => `<div class="row" style="margin-top:4px;gap:4px"><input type="text" data-k="${x.k}" placeholder="${x.ph}" style="flex:1"><button class="btn sm" data-pick="${x.k}" title="选择图片">选择</button></div>`).join('')}</div>
          <div class="pparams">
            <div class="pnums"><input type="number" data-k="width" step="64"><input type="number" data-k="height" step="64"><input type="number" data-k="steps"><input type="number" data-k="cfg" step="0.5"><input type="number" data-k="seed"><button class="icon-btn" title="删除">✕</button></div>
            ${P.modelSelect(i, p, s, spec, models, block)}
          </div></div>`);
        const comparison = r.querySelector('[data-comparison]');
        if (comparison) {
          const setComparison = path => {
            if (path) {
              p.sample_dit = path;
              if (s.use_turbo) {
                s.use_turbo = false;
                const first = s.prompts[0];
                if (Number(first.steps) === 8 && Number(first.cfg) === 1) {
                  first.steps = dflt.steps;
                  first.cfg = dflt.cfg;
                }
              }
            } else delete p.sample_dit;
            delete p.model;
            if (spec.id === 'krea2' && /turbo/i.test(App.base(path))) {
              p.steps = 8;
              p.cfg = 1;
            } else if (spec.id === 'krea2' && Number(p.steps) === 8 && Number(p.cfg) === 1) {
              p.steps = dflt.steps;
              p.cfg = dflt.cfg;
            }
            refresh();
          };
          if (options.comparisonBlocked) {
            comparison.options[0].textContent = options.comparisonBlocked;
            comparison.title = options.comparisonBlocked;
          } else {
            comparisonSelect(comparison, spec.id, p.sample_dit, models.dit);
            comparison.onchange = () => setComparison(comparison.value);
            const browse = h('<button type="button" class="btn btn-sm">选文件</button>');
            comparison.after(browse);
            browse.onclick = async () => {
              const result = await App.pick({ title: '选择第 2 条的同架构对照底模', dir: false,
                exts: ['.safetensors', '.sft'], start: p.sample_dit || models.dit || '' });
              if (!result || !r.isConnected) return;
              try {
                const response = await api('models.check', { model_type: spec.id, slot: 'dit', path: result });
                if (!response.ok || response.info?.kind === 'unknown')
                  throw new Error(response.message || '无法确认这个文件与训练底模的架构相同');
                if (result === models.dit) throw new Error('请选择另一个同架构底模');
                setComparison(result);
              } catch (error) { App.toast(error.message, 'bad'); }
            };
          }
        }
        App.$$('[data-k]', r).forEach(inp => {
          const k = inp.dataset.k;
          if (inp.disabled) return;   // 固定显示的「训练底模」/ 全局加速时的框只作展示
          inp.value = p[k] == null ? '' : p[k];
          inp.onchange = () => {
            if (k === 'model') {
              const v = inp.value;
              if (v) p.model = v; else delete p.model;
              const ch = (spec.sample_model_choices || []).find(x => x.value === v);
              if (ch) {   // 换到 Turbo 这类模型：这一行自动用它的出图参数（如 8 步、CFG 1）
                if (ch.steps) p.steps = ch.steps;
                if (ch.cfg != null) p.cfg = ch.cfg;
              } else if (Number(p.steps) === 8 && Number(p.cfg) === 1) {   // 换回训练底模：把上次自动填的改回默认
                if (dflt.steps) p.steps = dflt.steps;
                if (dflt.cfg != null) p.cfg = dflt.cfg;
              }
              refresh();
              return;
            }
            p[k] = inp.type === 'number' ? (inp.value === '' ? '' : Number(inp.value)) : inp.value;
            changed(false);
          };
        });
        r.querySelector('.icon-btn').onclick = () => { s.prompts.splice(i, 1); refresh(); };
        App.$$('[data-pick]', r).forEach(b => b.onclick = async () => {
          const k = b.dataset.pick, f = await App.pick({ title: '选择图片', dir: false, exts: ['.png', '.jpg', '.jpeg', '.webp', '.bmp'], start: p[k] || App.params().dataset_dir || '' });
          if (!f) return;
          p[k] = k === 'control_image' && p[k] && /2509|2511/.test((App.cur().models || {}).dit || '') ? p[k] + ';' + f : f;
          refresh();
        });
        el.append(r);
      });
      if (!s.prompts.length) el.innerHTML = '<div class="hint">没有提示词，点「添加一条」。</div>';
    },
    task() { return ((App.queue && App.queue.tasks) || []).find(t => t.id === curTask); },
    canEditTask(t) {
      return !!(t?.sample?.enabled && hasTrainingPreview(App.spec(App.visibleType(t.model_type)) || {})
        && ['queued', 'checking', 'blocked', 'running', 'paused', 'stopped', 'failed'].includes(t.status));
    },
    async editTaskPrompts() {
      const task = P.task();
      if (!P.canEditTask(task)) return;
      const type = App.visibleType(task.model_type), spec = type && App.spec(type);
      if (!spec) { App.toast('当前训练器无法识别这个任务的底模类型', 'bad'); return; }
      const block = await taskTurboBlock(task, spec);
      if (P.task()?.id !== task.id || App.page !== 'sample') return;
      const sample = { ...task.sample, prompts: JSON.parse(JSON.stringify(task.sample.prompts || [])) };
      sample.prompts = promptsForModel(sample.prompts, spec, block, sample.use_turbo);
      const comparisonBlocked = task.status === 'running' && !task.comparison_live
        ? '此任务开训时未启用按条对照' : '';
      const body = h(`<div>
        <div class="hint" style="margin:0 0 10px">${task.status === 'running' ? '保存后，从这个任务的下一组测试图起生效。' : '保存后，这个任务下次开训会使用这里的提示词。'}
          ${task.params?.dataset_dir ? `<br>该任务的训练集 · <span title="${esc(task.params.dataset_dir)}">${esc(App.base(task.params.dataset_dir))}</span>（从这里读取触发词）` : ''}
          ${task.models?.dit ? `<br>训练底模 · ${esc(App.base(task.models.dit))}` : ''}
          ${block && !sample.prompts[1]?.sample_dit ? `<br>训练引擎内的预览使用训练底模。${esc(block)}。` : ''}
          ${comparisonTypes.has(spec.id) ? `<br>${comparisonBlocked ? '可以修改提示词。要设置对照底模，请在下次开训前选好第 2 条。' : '第 1 条用训练底模；第 2 条可写不同提示词并选择同架构底模。两张图使用同一次测试点的 LoRA。'}` : ''}</div>
        <div class="prompt-head"><span>#</span><span>提示词 / 反向提示词</span><span class="pnums"><span>宽</span><span>高</span><span>步数</span><span>CFG</span><span>种子</span><span></span></span></div>
        <div data-task-prompts></div>
        <div class="action-row" style="margin-top:10px">
          <button type="button" class="btn btn-sm" data-task-add>＋ 添加一条</button>
          <button type="button" class="btn btn-sm" data-task-copy>复制第 1 条为新一条</button>
          <button type="button" class="btn btn-sm" data-task-defaults title="恢复第 1 条的正向和反向提示词">恢复默认提示词</button>
          <button type="button" class="btn btn-sm" data-task-trigger title="把这个训练集的主触发词加到每条已填写的正向提示词开头">在开头加触发词</button>
        </div>
      </div>`);
      const copy = body.querySelector('[data-task-copy]');
      const defaults = body.querySelector('[data-task-defaults]');
      const trigger = body.querySelector('[data-task-trigger]');
      const changed = () => { copy.disabled = !sample.prompts.length; };
      const draw = () => {
        P.drawPrompts({ s: sample, el: body.querySelector('[data-task-prompts]'), spec, params: task.params || {}, models: task.models || {}, changed, turboBlock: block, comparisonBlocked });
        changed();
      };
      body.querySelector('[data-task-add]').onclick = () => {
        const last = sample.prompts[sample.prompts.length - 1] || spec.sample_defaults;
        sample.prompts.push({ ...last, prompt: '' });
        draw();
      };
      copy.onclick = () => { sample.prompts.push({ ...sample.prompts[0] }); draw(); };
      defaults.onclick = async () => {
        if (trigger.disabled) return;
        defaults.disabled = true;
        try {
          const d = await api('sample.defaults', { model_type: task.model_type, models: task.models || {} })
            .catch(() => spec.sample_defaults);
          if (!body.isConnected || !d) return;
          if (sample.prompts.length) {
            Object.assign(sample.prompts[0], { prompt: d.prompt || '', negative: d.negative || '' });
          } else sample.prompts.push({ ...d });
          draw();
        } finally { defaults.disabled = false; }
      };
      trigger.onclick = async () => {
        if (defaults.disabled) return;
        if (!sample.prompts.some(p => p.prompt?.trim())) {
          App.toast('请先填写正向提示词', 'bad');
          return;
        }
        trigger.disabled = true;
        try {
          const dir = task.params?.dataset_dir;
          const info = dir ? await api('trigger.get', { dir }) : null;
          if (!body.isConnected) return;
          const main = (info?.main || '').trim();
          if (!main) { App.toast('这个任务的训练集还没有保存主触发词。', 'warn'); return; }
          prependMainTrigger(sample.prompts, main);
          draw();
        } catch (e) { App.toast(e.message, 'bad'); }
        finally { trigger.disabled = false; }
      };
      draw();
      let saving = false;
      App.modal({ title: `测试提示词 · ${task.name}`, body, wide: true, buttons: [
        { label: '取消' },
        { label: '保存到这个任务', cls: 'btn-primary', fn: async () => {
          if (saving || defaults.disabled || trigger.disabled) return false;
          const current = ((App.queue && App.queue.tasks) || []).find(t => t.id === task.id);
          if (!P.canEditTask(current)) { App.toast('这个任务已结束或暂时不能编辑', 'bad'); return false; }
          saving = true;
          try {
            const currentBlock = current.status === task.status ? block : await taskTurboBlock(current, spec);
            const prompts = promptsForModel(sample.prompts, spec, currentBlock, current.sample.use_turbo);
            await api('samples.update_prompts', { id: task.id, prompts });
          }
          catch (e) { App.toast(e.message, 'bad'); return false; }
          finally { saving = false; }
          App.toast(`已保存「${task.name}」的测试提示词`, 'ok');
          await App.tick();
          if (curTask === task.id) P.loadGrid();
        } }
      ] });
    },
    // 正在训练、开了测试出图、和当前选的底模一样的任务：这里改的提示词可以用到它上面
    running() {
      const spec = App.spec();
      return spec && hasTrainingPreview(spec)
        ? ((App.queue && App.queue.tasks) || []).find(t => t.status === 'running' && t.sample?.enabled && t.model_type === spec.id)
        : undefined;
    },
    renderApply() {
      const t = P.running(), b = $('#s-apply'), hint = $('#s-apply-hint');
      b.hidden = hint.hidden = !t;
      if (!t) return;
      const same = JSON.stringify(t.sample.prompts || []) === JSON.stringify(App.cur().sample.prompts);
      b.disabled = same;
      hint.textContent = same ? `和正在训练的「${t.name}」一致` : `和正在训练的「${t.name}」不一样，点按钮后从下一次出图起生效`;
    },
    renderTasks() {
      const ts = ((App.queue && App.queue.tasks) || []).filter(t => t.sample && t.sample.enabled);
      const sel = $('#s-task');
      if (!curTask || !ts.find(t => t.id === curTask)) curTask = ((ts.find(t => t.status === 'running') || ts[ts.length - 1]) || {}).id;
      sel.innerHTML = ts.map(t => `<option value="${t.id}">${esc(t.name)} · ${{ running: '训练中', done: '完成', failed: '失败', queued: '排队', paused: '已冻结', stopped: '已停止', blocked: '待确认', checking: '检查中' }[t.status] || t.status}</option>`).join('') || '<option value="">（还没有开了测试出图的任务）</option>';
      if (curTask) sel.value = curTask;
      P.loadGrid();
    },
    async loadGrid() {
      const el = $('#s-grid'), t = P.task();
      $('#s-open-samples').disabled = $('#s-open-lora').disabled = !t?.output_dir;
      $('#s-clear').disabled = !t || ['running', 'checking'].includes(t.status);
      $('#s-edit-task').disabled = !P.canEditTask(t);
      if (!t) { el.innerHTML = '<div class="q-empty">开了测试出图的任务训练后，测试图会显示在这里。</div>'; return; }
      let result;
      try { result = await api('samples.list', { id: t.id, with_outputs: true }); }
      catch (e) {
        if (P.task()?.id === t.id) el.textContent = '无法读取测试图：' + e.message;
        return;
      }
      if (P.task()?.id !== t.id) return;
      const list = result.samples;
      const warning = t.comparison_error ? `<div class="q-empty">第 2 条最近一次出图失败：${esc(t.comparison_error)}。训练日志包含完整错误。</div>` : '';
      if (!list.length) {
        const why = t.status === 'running' ? '' : await api('samples.why', { id: t.id }).catch(() => '');
        if (P.task() !== t && (P.task() || {}).id !== t.id) return;   // 查原因期间切到别的任务了
        el.innerHTML = warning + `<div class="q-empty">${t.status === 'running' ? '训练到第一个测试点后会出现测试图…' : '这个任务还没有测试图'}${why ? '<br>' + esc(why) : ''}</div>`;
        return;
      }
      const sig = JSON.stringify([t.id, t.comparison_error, list.map(x => x.name), result.outputs.map(x => x.name), t.sample.prompts]);
      if (sig === P._gridSig && el.querySelector('table')) return;   // 没有新图就不重画，避免闪烁
      P._gridSig = sig;
      // 列 = 步数 / 轮数，行 = 提示词序号
      const cols = [...new Set(list.map(x => (x.epoch ? 'e' : '') + x.num))].sort((a, b) => parseInt(a.replace('e', '')) - parseInt(b.replace('e', '')));
      const rows = [...new Set(list.map(x => x.prompt).concat(warning ? [1] : []))].sort((a, b) => a - b);
      const cell = {}; list.forEach(x => cell[(x.epoch ? 'e' : '') + x.num + ':' + x.prompt] = x);
      const prompts = (t.sample.prompts || []).filter(p => (p.prompt || '').trim());
      const type = App.visibleType(t.model_type);
      const choices = (type && App.spec(type)?.sample_model_choices) || [];
      // 这一行用了别的出图底模（如第 2 条走走 Turbo）时，行头挂个小标
      const modelTag = r => {
        const pr = prompts[r] || {};
        if (r === 1 && pr.sample_dit) return `<span class="smtag">${esc(App.base(pr.sample_dit))}</span>`;
        if (t.sample.use_turbo || r === 0 || !pr.model) return '';
        const ch = choices.find(x => x.value === pr.model);
        return ch ? `<span class="smtag">${esc(ch.tag || ch.label)}</span>` : '';
      };
      const flat = [];
      const outputs = new Map(result.outputs.map(x => [x.name, x.path]));
      const name = t.params.output_name || 'lora';
      const columns = cols.map(c => {
        if (!c.startsWith('e')) return `<th>${parseInt(c) === 0 ? '训练前' : parseInt(c) + ' 步'}</th>`;
        const epoch = Number(c.slice(1));
        if (!epoch) return '<th>训练前</th>';
        const path = outputs.get(name + '-' + String(epoch).padStart(6, '0') + '.safetensors');
        const send = path && !App.noDesk ? ` <button class="btn btn-sm" data-send="${esc(path)}" title="把这一轮的 LoRA 和示例图送到 WWY 启动器">送到启动器</button>` : '';
        return `<th>第 ${epoch} 轮${send}</th>`;
      });
      let html = '<table><tr><th></th>' + columns.join('') + '</tr>';
      rows.forEach(r => {
        html += `<tr><td class="pl" title="${esc((prompts[r] || {}).prompt || '')}">#${r + 1} ${modelTag(r)}${esc(((prompts[r] || {}).prompt || '').slice(0, 80))}</td>`;
        cols.forEach(c => {
          const x = cell[c + ':' + r];
          if (x) { flat.push({ file: x.file, cap: `${c.startsWith('e') ? '第 ' + parseInt(c.slice(1)) + ' 轮' : parseInt(c) + ' 步'} · #${r + 1} ${(prompts[r] || {}).prompt || ''}` }); }
          html += `<td>${x ? (/\.mp4$/i.test(x.file) ? `<video controls preload="metadata" style="width:100%" src="/file?path=${encodeURIComponent(x.file)}"></video>`
            : `<img loading="lazy" data-f="${flat.length - 1}" src="/file?path=${encodeURIComponent(x.file)}">`) : ''}</td>`;
        });
        html += '</tr>';
      });
      el.innerHTML = warning + html + '</table>';
      App.$$('img', el).forEach(img => img.onclick = () => App.lightbox(flat, +img.dataset.f));
      App.$$('[data-send]', el).forEach(b => b.onclick = () => App.sendToLauncher(t.id, b.dataset.send));
    },
  };
  // 任务列表（增删、状态变化）变了才刷新下拉框和表格；训练中的新图由上面的 5 秒定时器加载
  App.on('tick', ({ q }) => {
    if (App.page !== 'sample') return;
    const key = q.tasks.filter(t => t.sample && t.sample.enabled).map(t => t.id + t.status).join('|');
    if (key !== P._taskKey) { P._taskKey = key; P.renderTasks(); }
    P.renderApply();
  });
})();
