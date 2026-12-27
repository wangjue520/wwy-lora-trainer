/* 训练集管理（只在 Linux / 云主机上出现）：多套训练集的新建、拖拽上传、改名、复制、删除（回收站）、下载 */
(function () {
  const { $, esc, h, api } = App;
  const S = { items: [], trash: [], root: '', free: 0 };
  const thumb = (p, v) => '/thumb?path=' + encodeURIComponent(p) + (v ? '&v=' + Math.round(v) : '');   // v：图换了内容网址也变，不会显示浏览器缓存里的旧图
  const size = b => b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : Math.max(b ? 0.1 : 0, b / 1e6).toFixed(b > 1e7 ? 0 : 1) + ' MB';
  const cur = () => App.params().dataset_dir || App.draft.editor_dir || '';

  const P = App.pages.datasets = {
    init() {
      if (!App.state.datasets_page) { const b = $('.nav-item[data-page="datasets"]'); if (b) b.remove(); return; }
      $('#ds-new').onclick = async () => { const p = await P.create(''); if (p) P.load(); };
      $('#ds-reload').onclick = () => P.load();
      $('#ds-trash').onclick = () => P.trash();
      $('#ds-pick').onclick = () => { App.upload.warm(); $('#ds-file').click(); };
      $('#ds-file').onchange = async e => { const f = App.upload.fromInput(e.target.files); e.target.value = ''; if (f.length) P.safeDrop([{ folder: '', files: f }]); };
      $('#ds-dir').onchange = async e => {
        // 不要的文件夹和拖进来的规则一样
        const list = [...e.target.files].filter(f => !f.webkitRelativePath.split('/').slice(1, -1).some(App.upload.junkDir)); e.target.value = '';
        if (!list.length) return;
        const top = list[0].webkitRelativePath.split('/')[0];
        P.safeDrop([{ folder: top, files: list.map(f => ({ file: f, name: f.webkitRelativePath.split('/').slice(1).join('/') })) }]);
      };
      $('#ds-pickdir').onclick = () => { App.upload.warm(); $('#ds-dir').click(); };
      App.upload.zone($('#page-datasets'), '松手：建成新的训练集', g => P.drop(g));
      App.on('uploaded', () => { if (App.page === 'datasets') P.load(); });
      $('#ds-list').onclick = e => {
        const c = e.target.closest('.ds-card'); if (!c) return;
        const x = S.items.find(i => i.path === c.dataset.p); if (!x) return;
        const a = (e.target.closest('[data-a]') || {}).dataset;
        P.act(a ? a.a : 'edit', x);
      };
    },
    show() { P.load(); setTimeout(() => { if (App.page === 'datasets') App.upload.warm(); }, 600); },   // 几十条线要一条条握手，进页面就先连，拖进来马上能传
    async load() {
      let d;
      try { d = await api('ds.list'); } catch (e) { App.toast(e.message, 'bad'); return; }
      Object.assign(S, d); P.render();
    },
    render() {
      $('#ds-root').textContent = `${S.items.length} 套 · 放在 ${S.root} · 云盘还剩 ${size(S.free)}`;
      const tb = $('#ds-trash'); tb.hidden = !S.trash.length; tb.textContent = `回收站（${S.trash.length}）`;
      const el = $('#ds-list'), c = cur();
      el.innerHTML = '';
      S.items.forEach(x => {
        const on = x.path === c;
        const card = h(`<div class="ds-card ${on ? 'on' : ''}" data-p="${esc(x.path)}">
          <div class="ds-cv">${x.covers.length ? x.covers.map(p => `<img loading="lazy" fetchpriority="low" src="${esc(thumb(p, x.mtime))}" data-src="${esc(p)}">`).join('') : '<span>还没有图片，拖进来</span>'}</div>
          <div class="ds-n"><b title="${esc(x.name)}">${esc(x.name)}</b>${on ? '<em>当前训练集</em>' : ''}</div>
          <div class="ds-i">${x.count} 张 · ${x.captions ? `${x.captions} 个标签文件` : '没有标签'} · ${size(x.size)} · ${App.fmtTime(x.mtime).slice(0, -3)}</div>
          <div class="ds-b"><button class="btn btn-sm ${on ? '' : 'btn-primary'}" data-a="use" ${on ? 'disabled' : ''}>${on ? '使用中' : '用它训练'}</button>
            <button class="btn btn-sm" data-a="edit">编辑标签</button><button class="btn btn-sm" data-a="tag">反推</button>
            <button class="btn btn-sm" data-a="rename">改名</button><button class="btn btn-sm" data-a="copy">复制</button>
            <button class="btn btn-sm" data-a="zip">下载</button><button class="btn btn-sm btn-danger" data-a="remove">删除</button></div></div>`);
        // 缩略图还在后台生成（503）：过一会儿再取
        card.querySelectorAll('img').forEach(im => { let k = 0; im.onerror = () => { if (k++ < 8) setTimeout(() => { im.src = thumb(im.dataset.src, x.mtime) + '&r=' + k; }, 900); }; });
        App.upload.zone(card, `松手：加到「${x.name}」`, g => App.upload.send(x.path, App.upload.merge(g)));
        el.append(card);
      });
      if (!S.items.length) el.innerHTML = '<div class="hint" style="padding:6px 2px">还没有训练集。把图片或整个文件夹拖到上面，会自动建好并上传。</div>';
    },
    async create(name) {
      const n = await App.prompt('新建训练集', '训练集名字', name || '');
      if (!n) return null;
      try { return await api('ds.create', { name: n }); } catch (e) { App.toast(e.message, 'bad'); return P.create(n); }
    },
    async safeDrop(groups) { try { await P.drop(groups); } catch (e) { App.toast(e.message || String(e), 'bad'); P.load(); } },
    // 拖到空白处：一个文件夹建一套，散着的图片问个名字
    async drop(groups) {
      for (const g of groups) {
        if (!g.files.some(f => App.upload.okName(f.name))) { App.toast(`${g.folder || '拖进来的文件'}里没有图片、视频或标签`, 'bad'); continue; }
        const same = g.folder && S.items.find(x => x.name === g.folder);
        let dir = null;
        if (same) {
          if (!await App.confirm('已经有这套训练集', `已经有叫「<b>${esc(same.name)}</b>」的训练集（${same.count} 张），把图片加到里面吗？`, '加到里面')) continue;
          dir = same.path;
        } else if (g.folder) {
          try { dir = await api('ds.create', { name: g.folder }); } catch (e) { dir = await P.create(g.folder); }
        } else dir = await P.create('训练集 ' + new Date().toLocaleDateString('zh-CN', { month: '2-digit', day: '2-digit' }).replace('/', ''));
        if (!dir) continue;
        const was = cur(), model = App.draft.model_type;
        const r = await App.upload.send(dir, g.files);
        // 全部传好、这期间也没换过训练集 / 底模，才自动选上它
        if (r && r.done && !r.stopped && !r.error && !r.failed && groups.length === 1 && cur() === was && App.draft.model_type === model) { App.setParam('dataset_dir', dir); App.syncDataset(dir, ''); P.render(); }
      }
    },
    async act(a, x) {
      try {
        if (a === 'use') { App.setParam('dataset_dir', x.path); App.syncDataset(x.path, ''); P.render(); App.toast(`训练集换成「${x.name}」`, 'ok', '去训练', () => App.go('train')); }
        else if (a === 'edit') { App.draft.editor_dir = x.path; App.saveDraft(); App.go('editor'); }
        else if (a === 'tag') { App.draft.tag = App.draft.tag || {}; App.draft.tag.dir = x.path; App.saveDraft(); App.go('tag'); }
        else if (a === 'zip') { const l = document.createElement('a'); l.href = '/dataset.zip?dir=' + encodeURIComponent(x.path); l.download = x.name + '.zip'; l.click(); }
        else if (a === 'rename') {
          const n = await App.prompt('改名', '训练集名字', x.name);
          if (!n || n === x.name) return;
          const p = await api('ds.rename', { path: x.path, name: n });
          P.moved(x.path, p); P.load();
        } else if (a === 'copy') {
          const n = await App.prompt('复制一份', '新训练集的名字', x.name + '_副本');
          if (!n) return;
          await api('ds.copy', { path: x.path, name: n }); P.load(); App.toast('复制好了', 'ok');
        } else if (a === 'remove') {
          if (!await App.confirm('删除训练集', `「<b>${esc(x.name)}</b>」（${x.count} 张）会移到回收站，可以恢复。`, '删除', true)) return;
          const id = await api('ds.remove', { path: x.path }); P.load();
          App.toast(`「${x.name}」已移到回收站`, '', '恢复', async () => { await api('ds.restore', { id }); P.load(); }, 9000);
        }
      } catch (e) { App.toast(e.message, 'bad'); }
    },
    // 改名后，正在用这套的地方（高级参数 / 反推 / 编辑）跟着换路径
    moved(old, now) {
      const d = App.draft;
      Object.values(d.by_model || {}).forEach(c => { if (c.params && c.params.dataset_dir === old) c.params.dataset_dir = now; });
      if (d.editor_dir === old) d.editor_dir = now;
      if (d.tag && d.tag.dir === old) d.tag.dir = now;
      if (d.crawl && d.crawl.out_dir === old) d.crawl.out_dir = now;
      App.saveDraft(true); App.emit('params');
    },
    trash() {
      const body = h('<div class="ds-tr"></div>');
      S.trash.forEach(t => {
        const r = h(`<div><b>${esc(t.name)}</b><span class="muted">${t.count} 张 · ${size(t.size)} · ${esc(t.when.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d).*/, '$1-$2-$3 $4:$5'))}</span><button class="btn btn-sm">恢复</button></div>`);
        r.querySelector('button').onclick = async () => { try { await api('ds.restore', { id: t.id }); r.remove(); P.load(); } catch (e) { App.toast(e.message, 'bad'); } };
        body.append(r);
      });
      App.modal({ title: '回收站', body, buttons: [{ label: '关闭' }, { label: '清空回收站', cls: 'btn-danger', fn: async () => {
        const ids = S.trash.map(t => t.id);      // 只删这时看到的：别的页面刚移进来的不算
        if (!await App.confirm('清空回收站', `彻底删除回收站里的 ${ids.length} 套训练集，<b>不能恢复</b>。`, '彻底删除', true)) return false;
        await api('ds.empty_trash', { ids }); P.load();
      } }] });
    },
  };
})();
