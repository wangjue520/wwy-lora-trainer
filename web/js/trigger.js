/* 触发词整理：主触发词 + 角色特征 + 服装（出现最多 / 典型图片两种选法）
   App.triggerDialog(dir, { typical })：标签编辑页「触发词」按钮
   App.autoTrigger(dir)：反推完自动整理（无感），结果用 toast 告诉用户，可点开修改 */
(function () {
  const { esc, h, api } = App;

  const sameDir = (a, b) => (a || '').replace(/[\\/]+$/, '').toLowerCase() === (b || '').replace(/[\\/]+$/, '').toLowerCase();
  // 主触发词的备选（标签里没有角色名时用）：反推页给这个文件夹填的触发词。
  // 没填时后台用这个文件夹实际爬图时搜的标签——不能看爬图页的保存位置，它会跟着训练集位置同步变成别的文件夹
  const hints = (dir, trigger) => {
    const t = App.draft.tag || {};
    const tr = trigger !== undefined ? trigger : (!dir || sameDir(t.dir, dir) ? t.trigger : '');
    return tr ? tr.split(/[,，]/) : [];
  };
  const ext = () => ((App.draft.tag || {}).ext) || '.txt';
  // 删标设置：上次在弹窗里选的（反推完自动整理也照这个来）；null = 全标
  const lastPrune = () => (App.draft.tag || {}).trigger_prune;
  const NOPRUNE = { features: false, outfit: false };

  // 触发词定下来后，用这个训练集的各底模配置里的测试提示词开头都换成「用 LoRA 时写」的那一串
  // （全标要写上特征 / 服装，删标只写触发词；测试提示词和标法对不上，测试图就没法看）
  App.syncSamplePrompts = async function (dir) {
    const same = d => sameDir(d, dir);
    let n = 0;
    for (const c of Object.values(App.draft.by_model || {})) {
      if (!c.sample || !(c.sample.prompts || []).length || !same((c.params || {}).dataset_dir || App.params().dataset_dir)) continue;
      // 只改已经写了触发词的；没写触发词的标准提示词不动（要加就点测试页的「在提示词前加上触发词」）
      const r = await api('trigger.sync_prompts', { dir, prompts: c.sample.prompts, only_with_main: true }).catch(() => null);
      if (r && r.changed) { c.sample.prompts = r.prompts; n += r.changed; }
    }
    if (n) { App.saveDraft(); if (App.page === 'sample') App.pages.sample.renderPrompts(); }
    return n;
  };

  App.autoTrigger = async function (dir, trigger) {
    if (!dir) return;
    let r;
    // auto：不沿用这个训练集上次记下的触发词（标签刚重新反推过）
    try { r = await api('trigger.analyze', { dir, ext: ext(), mode: (App.draft.tag || {}).trigger_mode || 'freq', hints: hints(dir, trigger), auto: true }); } catch (e) { return; }
    if (!r.main) {
      // 没填触发词、标签里也没有角色名：不加触发词；标签是覆盖重写的，旧的触发词记录也一起作废
      if (((App.draft.tag || {}).existing || 'overwrite') === 'overwrite') await api('trigger.clear', { dir }).catch(() => null);
      App.toast('没填触发词，标签里也没有角色名：没有加触发词', '', '设置触发词', () => App.triggerDialog(dir), 8000);
      return;
    }
    const style = r.kind === 'style';   // 画风训练集只要主触发词
    const res = await api('trigger.apply', { dir, ext: ext(), main: r.main, features: style ? [] : r.features.map(x => x.tag), outfit: style ? [] : r.outfit.map(x => x.tag),
      prune: lastPrune() || r.prune, mode: r.mode, typical: r.typical }).catch(() => null);
    if (res) {
      const n = await App.syncSamplePrompts(dir);
      App.toast(`已自动整理触发词：${res.prompt.length > 60 ? res.prompt.slice(0, 60) + '…' : res.prompt}${n ? `；${n} 条测试提示词已同步` : ''}`, 'ok', '查看 / 修改', () => App.triggerDialog(dir), 12000);
    }
  };

  App.triggerDialog = async function (dir, opt = {}) {
    if (!dir) { App.toast('先选择训练集', 'bad'); return; }
    let saved;
    try { saved = await api('trigger.get', { dir }); }
    catch (e) { App.toast(e.message, 'bad'); return; }
    const groups = ['features', 'outfit'];
    const st = { mode: opt.typical ? 'typical' : saved?.mode || (App.draft.tag || {}).trigger_mode || 'freq',
      typical: opt.typical || saved?.typical || null, main: saved?.main || '', sel: { features: new Set(), outfit: new Set() },
      prune: lastPrune() ? Object.assign({}, lastPrune()) : null };
    let r = null, loadId = 0, ready = false;
    const body = h(`<div class="trig">
      <div class="trig-ai"><button class="btn btn-sm btn-primary" data-ai>✦ AI 自动整理</button>
        <span class="hint" data-ai-msg style="margin:0">让大模型看整个训练集的标签，判断主触发词、角色特征、服装和标法，结果填到下面，确认后再点「应用」<br><span data-ai-api class="muted"></span></span></div>
      <div class="trig-row"><label>选法</label><div class="seg" data-mode><button data-v="freq">出现最多（按比例自动选）</button><button data-v="typical">一张典型图片</button></div></div>
      <div class="hint" data-kind style="margin:0"></div>
      <div class="trig-row"><label>主触发词</label><div><input type="text" data-main style="width:100%" placeholder="角色名，例如 hatsune miku"><div class="trig-cands" data-cands></div></div></div>
      <div class="trig-row" data-typ-row><label>典型图片</label><div class="row" style="align-items:flex-start;gap:10px"><img data-typ class="trig-typ"><div><div class="row" style="gap:8px;flex-wrap:wrap"><button class="btn btn-sm" data-typ-cur>换成标签编辑右边正在看的这张</button><button class="btn btn-sm" data-typ-auto>自动挑一张</button></div>
        <div class="hint" style="margin:6px 0 0">自动挑的是特征和服装最有代表性的一张。想换：先在标签编辑里点开那张图（右边会显示它），再点上面的按钮；也可以按住 Ctrl 选中一张图后再点「触发词」。</div></div></div></div>
      <div class="trig-row"><label>角色特征</label><div class="trig-chips" data-g="features"></div></div>
      <div class="trig-row"><label>服装</label><div class="trig-chips" data-g="outfit"></div></div>
      <div class="trig-row"><label>标法</label><div>
        <div class="seg" data-tm><button data-v="all">全标（都保留）</button><button data-v="prune">删标（删掉的记到主触发词上）</button></div>
        <div class="row" data-prune-row style="gap:8px;margin-top:8px;flex-wrap:wrap">
          <label class="sw"><input type="checkbox" data-pf><i></i><span>删除人物特征（发色、瞳色、兽耳……只写主触发词就能出）</span></label>
          <label class="sw"><input type="checkbox" data-po><i></i><span>删除服装（只写主触发词就穿原装；换衣服会难一些）</span></label>
        </div>
        <div class="hint" data-tm-hint style="margin:6px 0 0"></div></div></div>
      <div class="trig-row"><label>用 LoRA 时写</label><div class="code-box" data-prompt style="margin:0;white-space:normal"></div></div>
      <div class="hint">点标签切换选中 / 不选；百分比是在多少比例的图里出现。应用后每张图最前面是主触发词，其余标签保持原来的顺序（删标时删掉的那组不出现），可以在标签编辑里撤销。</div>
    </div>`);
    const $b = s => body.querySelector(s);
    const pr = () => st.prune || NOPRUNE;
    const prompt = () => {
      const f = r ? r.features.concat(r.more_features).filter(x => st.sel.features.has(x.tag)).map(x => x.tag) : [];
      const o = r ? r.outfit.concat(r.more_outfit).filter(x => st.sel.outfit.has(x.tag)).map(x => x.tag) : [];
      // 删掉的那组已经记在主触发词上，用的时候不用再写
      $b('[data-prompt]').textContent = [st.main, ...(pr().features ? [] : f), ...(pr().outfit ? [] : o)].filter(Boolean).join(', ') || '—';
      return { f, o };
    };
    const renderTm = () => {
      const on = !!st.prune;
      App.$$('[data-tm] button', body).forEach(b => b.classList.toggle('on', b.dataset.v === (on ? 'prune' : 'all')));
      $b('[data-prune-row]').hidden = !on;
      $b('[data-pf]').checked = pr().features; $b('[data-po]').checked = pr().outfit;
      $b('[data-tm-hint]').textContent = !on ? '所有标签都留着，顺序不变，只把主触发词放在最前面。用 LoRA 时要把特征词、服装一起写上。'
        : pr().features && pr().outfit ? '特征和服装都删掉：只写主触发词就是原装的完整造型；换衣服时要写清楚新衣服。'
        : pr().features ? '只删特征（人物 LoRA 最常用）：只写主触发词就有发色、兽耳等；衣服照常靠服装标签控制，换装容易。'
        : pr().outfit ? '只删服装：只写主触发词就穿原装，特征还要写出来。' : '两项都没勾，等于全标。';
      App.$$('[data-g]', body).forEach(el => el.classList.toggle('pruned', !!pr()[el.dataset.g]));
      prompt();
    };
    const render = () => {
      App.$$('[data-mode] button', body).forEach(b => b.classList.toggle('on', b.dataset.v === st.mode));
      $b('[data-typ-row]').hidden = st.mode !== 'typical';
      if (!r) return;
      $b('[data-main]').value = st.main;
      $b('[data-cands]').innerHTML = r.main_candidates.map(c => `<a data-c="${esc(c.tag)}">${esc(c.tag)}${c.zh ? ' ' + esc(c.zh) : ''} · ${c.count}</a>`).join('');
      App.$$('[data-c]', body).forEach(a => a.onclick = () => { st.main = a.dataset.c; render(); });
      $b('[data-typ]').src = r.typical ? '/thumb?path=' + encodeURIComponent(r.typical) + '&size=256' : '';
      for (const g of groups) {
        const box = $b(`[data-g=${g}]`); box.innerHTML = '';
        const all = r[g].concat(r['more_' + g]);
        if (!all.length) box.innerHTML = '<span class="muted">没有找到</span>';
        all.forEach(x => {
          const selected = st.sel[g].has(x.tag);
          const zh = x.zh && x.zh !== x.tag ? `<span class="trig-zh" lang="zh-CN">${esc(x.zh)}</span>` : '';
          const frequency = x.pct == null ? '上次已选' : `${x.pct}%`;
          const c = h(`<button type="button" class="chip trig-chip ${selected ? 'on' : ''}" aria-pressed="${selected}">
            <span class="trig-label"><span>${esc(x.tag)}</span>${zh}</span><em>${frequency}</em>
          </button>`);
          c.onclick = () => {
            const tags = st.sel[g];
            if (tags.has(x.tag)) tags.delete(x.tag); else tags.add(x.tag);
            c.classList.toggle('on', tags.has(x.tag));
            c.setAttribute('aria-pressed', String(tags.has(x.tag)));
            renderTm();
          };
          box.append(c);
        });
      }
      renderTm();
    };
    const load = async (restore = null) => {
      const id = ++loadId;
      ready = false;
      let result;
      try { result = await api('trigger.analyze', { dir, ext: ext(), mode: st.mode, typical: st.typical, main: st.main || null, hints: hints(dir) }); }
      catch (e) { if (id === loadId) App.toast(e.message, 'bad'); return; }
      if (restore) {
        // 删标后词可能已不在统计里，仍保留上次选中项，并按保存时的顺序恢复。
        const rows = Object.fromEntries(groups.map(g => [g, new Map(result[g].concat(result['more_' + g]).map(item => [item.tag, item]))]));
        const missing = groups.flatMap(g => (restore[g] || []).filter(tag => !rows[g].has(tag)));
        const translations = missing.length ? (await api('dict.zh', { tags: missing }).catch(() => null))?.items : null;
        for (const g of groups) {
          const picked = new Set(restore[g] || []);
          result[g] = [...picked].map(tag => rows[g].get(tag) || { tag, zh: translations?.[tag]?.zh });
          result['more_' + g] = [...rows[g].values()].filter(item => !picked.has(item.tag));
        }
      }
      if (id !== loadId || !body.isConnected) return;
      r = result;
      st.main = st.main || r.main; st.typical = r.typical;
      if (restore) st.prune = r.prune.features || r.prune.outfit ? { ...r.prune } : null;
      const style = !restore && r.kind === 'style' && !opt.typical && st.mode === 'freq';
      st.sel = { features: new Set(style ? [] : r.features.map(x => x.tag)), outfit: new Set(style ? [] : r.outfit.map(x => x.tag)) };
      $b('[data-kind]').textContent = restore ? '已恢复这个训练集上次应用的设置' :
        r.kind === 'style' ? '看起来是画风训练集（没有统一的角色），默认只用主触发词；需要的话可以点下面的标签加上' : '看起来是人物训练集';
      ready = true;
      render();
    };
    // 用的是「训练器设置 → AI 设置」的 API（和报错诊断共用）：窗口里写明是哪个，没填 Key 给入口
    api('diag.info').then(d => {
      const el = $b('[data-ai-api]'); if (!el || !d) return;
      const a = d.ai || {};
      const pv = (a.providers || []).find(p => p.id === a.provider) || {};
      if (a.has_key) { el.textContent = `用「训练器设置 → AI 设置」的 API（${pv.name || pv.label || a.provider} · ${a.model || pv.model || '默认模型'}），和报错诊断共用`; return; }
      el.innerHTML = '「训练器设置 → AI 设置」还没填 API Key（和报错诊断共用一个），不填也能用本地模型 / 规则整理。 <a data-go-ai style="cursor:pointer;text-decoration:underline">去填</a>';
      el.querySelector('[data-go-ai]').onclick = () => { const mk = body.closest('.modal-mask'); if (mk) mk.querySelector('.x').click(); App.go('settings'); setTimeout(() => { const c = document.getElementById('st-diag-card'); if (c) c.scrollIntoView({ block: 'center' }); }, 300); };
    }).catch(() => {});
    // AI 自动整理：后台作业，结果填进窗口；拒答 / 出错时后台依次换模型，最后退回规则整理（app/trigger_ai.py）
    $b('[data-ai]').onclick = async () => {
      const btn = $b('[data-ai]'), msg = $b('[data-ai-msg]');
      let id;
      try { id = await api('trigger.ai', { dir, ext: ext(), api: (App.draft.tag || {}).api, hints: hints(dir) }); }
      catch (e) { App.toast(e.message, 'bad'); return; }
      btn.disabled = true; msg.textContent = 'AI 正在看标签…';
      let j;
      for (;;) {
        await new Promise(res => setTimeout(res, 1200));
        if (!body.isConnected) return;   // 窗口已经关了
        j = await api('jobs.get', { id, log: 3 }).catch(() => null);
        if (!j) continue;
        if (j.status !== 'running') break;
        // 只显示「正在问哪个模型 / 为什么换下一个」，模型加载的原始日志不显示
        const last = (j.log || []).map(x => x.replace(/^\d\d:\d\d:\d\d /, '').trim()).filter(x => /^问 |拒答|出错|没给出|用规则/.test(x)).pop();
        if (last) msg.textContent = last + (/^问 本地/.test(last) ? '（第一次要加载模型，约 1～2 分钟）' : '');
      }
      btn.disabled = false;
      if (j.status !== 'done' || !j.result) { msg.textContent = 'AI 整理失败：' + (j.error || ''); return; }
      const a = j.result;
      if (!r) await load();
      // AI 选的标签不在列表里的（规则没认出来的），加到备选里显示出来
      for (const g of ['features', 'outfit']) {
        const have = new Set(r[g].concat(r['more_' + g]).map(x => x.tag));
        a[g].forEach(x => { if (!have.has(x.tag)) r['more_' + g].unshift(x); });
        st.sel[g] = new Set(a[g].map(x => x.tag));
      }
      st.main = a.main;
      st.prune = a.prune && (a.prune.features || a.prune.outfit) ? Object.assign({}, a.prune) : null;
      const kind = { character: '人物', style: '画风', concept: '概念' }[a.kind] || a.kind;
      msg.innerHTML = `<b>${esc(a.rule ? '已用规则整理' : 'AI 整理完成')}</b>（${esc(a.engine)} · 判断为${esc(kind)}训练集）：${esc(a.reason || '')}`
        + ((a.notes || []).length ? `<br><span class="muted">${a.notes.map(esc).join('；')}</span>` : '') + '<br>标法默认「全标」（标签都保留）；要删标在下面「标法」里切换。确认没问题再点「应用到全部标签」。';
      $b('[data-kind]').textContent = a.kind === 'character' ? '看起来是人物训练集' : `看起来是${kind}训练集，默认只用主触发词`;
      render();
    };
    App.$$('[data-mode] button', body).forEach(b => b.onclick = () => {
      st.mode = b.dataset.v; App.draft.tag = App.draft.tag || {}; App.draft.tag.trigger_mode = st.mode; App.saveDraft(); load();
    });
    $b('[data-main]').oninput = e => { st.main = e.target.value.trim(); prompt(); };
    const typCur = $b('[data-typ-cur]');
    typCur.hidden = !opt.cur;
    typCur.onclick = () => { st.mode = 'typical'; st.typical = opt.cur; load(); };
    $b('[data-typ-auto]').onclick = () => { st.mode = 'typical'; st.typical = null; load(); };
    App.$$('[data-tm] button', body).forEach(b => b.onclick = () => {
      st.prune = b.dataset.v === 'prune' ? (st.prune || { features: true, outfit: false }) : null; renderTm();
    });
    $b('[data-pf]').onchange = e => { st.prune = Object.assign({}, pr(), { features: e.target.checked }); renderTm(); };
    $b('[data-po]').onchange = e => { st.prune = Object.assign({}, pr(), { outfit: e.target.checked }); renderTm(); };
    App.modal({ title: '触发词 · ' + App.base(dir), body, wide: true, buttons: [
      { label: '取消' },
      { label: '应用到全部标签', cls: 'btn-primary', fn: async () => {
        if (!ready) { App.toast('请等标签分析完成后再应用', 'bad'); return false; }
        if (!st.main) { App.toast('请填写主触发词', 'bad'); return false; }
        const { f, o } = prompt();
        try {
          const prune = pr();
          const res = await api('trigger.apply', { dir, ext: ext(), main: st.main, features: f, outfit: o, prune, mode: st.mode, typical: st.typical });
          App.draft.tag = App.draft.tag || {};   // 记住这次的标法，反推完自动整理也照这个来
          App.draft.tag.trigger_prune = prune.features || prune.outfit ? prune : null; App.saveDraft();
          const n = await App.syncSamplePrompts(dir);
          App.toast(`已整理 ${res.changed} 个标签文件。用 LoRA 时写：${res.prompt}${n ? `（${n} 条测试提示词已同步）` : ''}`, 'ok', null, null, 10000);
          if (App.pages.editor && App.page === 'editor') App.pages.editor.open(dir, true);
        } catch (e) { App.toast(e.message, 'bad'); return false; }
      } },
    ] });
    render();
    load(saved);
  };
})();
