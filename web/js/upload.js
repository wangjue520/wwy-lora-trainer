/* 拖拽上传：把图片 / 文件夹拖进网页，切块后多条连接一起传（标签编辑页、训练集管理页共用）
   云平台的端口代理一条连接只有几十 KB/s，而且走 HTTP/2，普通请求开再多路浏览器也会挤进同一条连接；
   所以云上用几十条 WebSocket（每条都是单独的连接，app/wsup.py 收），再留两路普通请求兜底。
   剩最后几块时，空下来的连接会抢着补，不会被最慢的那条拖住。 */
(function () {
  const { esc, h, api } = App;
  const IMG = /\.(png|jpe?g|webp|bmp)$/i, VID = /\.(mp4|mov|webm|mkv|avi|m4v|flv|wmv|mpe?g)$/i, CAP = /\.(txt|caption|json|wav|flac|mp3|m4a|aac|ogg|opus)$/i;
  const okName = n => IMG.test(n) || VID.test(n) || CAP.test(n);
  const WS_LANES = 48, HTTP_LANES = 4;
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  // 隐藏文件夹（.git 这类）和训练器自己移出去的图不传；_原图 / _control / _参考 是训练要用的配对素材，照传
  const junkDir = n => /^\./.test(n) || n === '_已移除';
  const LATE = 180000;     // 一块发出去这么久没回音：当这条线断了，换一条重发
  const late = (p, kill) => { let t; return Promise.race([p, new Promise((_, no) => { t = setTimeout(() => { no(new Error('等太久没有回应')); if (kill) kill(); }, LATE); })]).finally(() => clearTimeout(t)); };

  const hasFiles = e => !!e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files');

  // 读拖进来的东西。返回 [{folder: 顶层文件夹名（散着的文件是 ''）, files: [{file, name: 相对路径}]}]
  async function read(dt) {
    const entries = [...dt.items].filter(i => i.kind === 'file').map(i => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null) || i.getAsFile()).filter(Boolean);
    const loose = [], groups = [];
    const walk = async (dir, prefix, out) => {
      const rd = dir.createReader();
      for (;;) {   // readEntries 一次最多给 100 个，要读到空为止
        const list = await new Promise((ok, no) => rd.readEntries(ok, no));
        if (!list.length) break;
        for (const x of list) {
          if (x.isDirectory) { if (!junkDir(x.name)) await walk(x, prefix + x.name + '/', out); }
          else out.push({ file: await new Promise((ok, no) => x.file(ok, no)), name: prefix + x.name });
        }
      }
    };
    for (const x of entries) {
      if (x.isDirectory) { const files = []; await walk(x, '', files); groups.push({ folder: x.name, files }); }
      else if (x.isFile) loose.push({ file: await new Promise((ok, no) => x.file(ok, no)), name: x.name });
      else if (x instanceof File) loose.push({ file: x, name: x.name });
    }
    if (loose.length) groups.unshift({ folder: '', files: loose });
    return groups;
  }
  // 几个文件夹合到一套里传：记住每个文件来自哪个，两边都有 1.png + 1.txt 时标签不会配错
  const merge = groups => groups.flatMap((g, k) => g.files.map(f => Object.assign({ g: k }, f)));
  const fromInput = list => [...list].map(f => ({ file: f, name: f.name }));

  // 同名文件怎么办：先问，不替用户覆盖
  function askConflict(n, total) {
    return new Promise(res => {
      let v = null;
      App.modal({ title: '有同名文件', body: `要传的 ${total} 个文件里，有 <b>${n}</b> 个在训练集里已经有同名的。`, onclose: () => res(v), buttons: [
        { label: '取消' }, { label: '跳过同名的', fn: () => { v = 'skip'; } }, { label: '都保留（新的改名）', fn: () => { v = 'rename'; } },
        { label: '覆盖', cls: 'btn-danger', fn: () => { v = 'overwrite'; } }] });
    });
  }

  // 云上用的 WebSocket 连接池：松手就开始连，传完关掉
  const cloud = () => !!App.state.upload_base || location.protocol === 'https:';
  const dial = () => new Promise((ok, no) => {
    const xgc = App.state.upload_base, base = xgc && !location.hostname.endsWith('.x-gpu.com') ? xgc : location.origin;
    const w = new WebSocket(base.replace(/^http/, 'ws') + '/ws/upload');
    w.onopen = () => ok(w); w.onclose = () => no(new Error('连接断了'));
  });
  let pool = [], cold = 0;
  const drain = () => { pool.forEach(p => p.then(w => w.close(), () => {})); pool = []; };
  function warm() {
    if (!cloud()) return;
    while (pool.length < WS_LANES) { const p = dial(); p.catch(() => {}); pool.push(p); }
    clearTimeout(cold); cold = setTimeout(drain, 60000);     // 问完名字又取消了：一分钟后关掉
  }

  const running = new Set();
  window.addEventListener('beforeunload', e => { if (running.size) { e.preventDefault(); e.returnValue = ''; } });

  function panel(title) {
    let dock = document.getElementById('updock');
    if (!dock) { dock = h('<div id="updock"></div>'); document.body.append(dock); }
    const el = h(`<div class="ud"><div class="ud-t"><b>${esc(title)}</b><button class="btn btn-sm" data-x>取消</button></div><div class="prog"><i style="width:0"></i></div><div class="ud-s">准备中…</div></div>`);
    dock.append(el);
    return { el, bar: el.querySelector('.prog i'), text: el.querySelector('.ud-s'), btn: el.querySelector('[data-x]') };
  }
  const mb = b => b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : (b / 1e6).toFixed(1) + ' MB';

  /* 传一批文件到 dir。返回 {done, failed, skipped} ；取消返回 null */
  async function send(dir, items) {
    const all = items.length;
    items = items.filter(x => okName(x.name));
    const ignored = all - items.length;
    if (!items.length) { App.toast('里面没有图片、视频或标签文件', 'bad'); return null; }
    warm();   // 先把连接开起来：几十条要一条接一条握手，等查完重名再开就白等好几秒
    const files = items.map(x => ({ name: x.name, size: x.file.size, g: x.g || 0 }));
    let ss = await api('upload.begin', { dir, conflict: 'ask', files });
    if (ss.exists) {
      const conflict = await askConflict(ss.exists.length, items.length);
      if (!conflict) return null;
      ss = await api('upload.begin', { dir, conflict, files });
    }

    const jobs = [];
    ss.files.forEach((f, i) => {
      if (f.skip) return;
      const file = items[i].file;
      for (let off = 0; off < file.size; off += ss.chunk) jobs.push({ i, off, n: Math.min(ss.chunk, file.size - off), st: 0, lanes: 0 });
    });
    const total = jobs.reduce((a, j) => a + j.n, 0), skipped = ss.files.filter(f => f.skip).length;
    const nFiles = ss.files.length - skipped, left = new Map();
    jobs.forEach(j => left.set(j.i, (left.get(j.i) || 0) + 1));
    let sent = 0, filesDone = nFiles - left.size, next = 0, stop = false, fatal = '';
    const ctl = new AbortController();
    const p = panel(`上传到「${App.base(dir)}」`);
    running.add(ss.id);

    const t0 = performance.now(), hist = [];
    const draw = () => {
      const now = performance.now();
      hist.push([now, sent]); while (hist.length > 2 && now - hist[0][0] > 6000) hist.shift();
      const v = (sent - hist[0][1]) / Math.max(0.3, (now - hist[0][0]) / 1000);
      p.bar.style.width = (total ? sent / total * 100 : 100) + '%';
      p.text.textContent = `${filesDone} / ${nFiles} 个文件 · ${mb(sent)} / ${mb(total)}` + (v > 0 ? ` · ${(v / 1e6).toFixed(1)} MB/s · 剩 ${Math.ceil((total - sent) / v)} 秒` : '');
    };
    const timer = setInterval(draw, 500);

    // 先领没人传的块；领完了就去帮还在路上的块（每块最多两条连接同时传，先到的算数）
    const take = () => {
      while (next < jobs.length && jobs[next].st) next++;
      for (let k = next; k < jobs.length; k++) if (!jobs[k].st && !jobs[k].lanes) return jobs[k];
      return jobs.filter(j => !j.st && j.lanes === 1).sort((a, b) => a.at - b.at)[0] || null;
    };
    const socks = new Set();
    let finish, over = false, okJobs = 0;
    const ended = new Promise(r => { finish = () => { over = true; r(); }; });
    p.btn.onclick = () => { stop = true; ctl.abort(); finish(); };
    if (!jobs.length) finish();

    // 两种线：WebSocket（云上，每条单独一条连接）和普通请求。send(块) 成功返回，失败抛错
    const viaHttp = async () => ({
      async send(j) {
        const body = items[j.i].file.slice(j.off, j.off + j.n), one = new AbortController(), stop1 = () => one.abort();
        ctl.signal.addEventListener('abort', stop1, { once: true });
        try { return await late(fetch(`/upload?id=${ss.id}&i=${j.i}&off=${j.off}`, { method: 'POST', body, signal: one.signal, cache: 'no-store' }).then(r => r.json()), stop1); }
        finally { ctl.signal.removeEventListener('abort', stop1); }
      }, close() {}, ok: true });
    const viaWs = async () => {
      const w = await (pool.shift() || dial());
      if (over || w.readyState !== 1) { w.close(); throw new Error('连接断了'); }
      let res = null, rej = null;
      socks.add(w);
      const c = { ok: true, close() { w.close(); }, send(j) {
        const id = new TextEncoder().encode(ss.id), head = new Uint8Array(13 + id.length), v = new DataView(head.buffer);
        head[0] = id.length; head.set(id, 1);
        v.setUint32(1 + id.length, j.i, true); v.setBigUint64(5 + id.length, BigInt(j.off), true);
        return late(new Promise((a, b) => { res = a; rej = b; w.send(new Blob([head, items[j.i].file.slice(j.off, j.off + j.n)])); }), () => { c.ok = false; res = rej = null; w.close(); });
      } };
      w.onmessage = e => { const r = res; res = rej = null; if (r) r(JSON.parse(e.data)); };
      w.onclose = () => { c.ok = false; socks.delete(w); if (rej) rej(new Error('连接断了')); };
      return c;
    };
    const lane = async (open, giveUp) => {
      let bad = 0, c = null;
      while (!over) {
        try { if (!c || !c.ok) c = await open(); } catch (e) { if (++bad >= giveUp) return; await sleep(800 * bad); continue; }
        const j = over ? null : take();
        if (!j) { c.close(); return; }
        j.lanes++; j.at = performance.now();
        try {
          const r = await c.send(j);
          if (over) return;
          if (!r.ok) { fatal = r.error || '上传失败'; finish(); return; }
          bad = 0;
          if (!j.st) {
            j.st = 1; sent += j.n;
            const n = left.get(j.i) - 1; left.set(j.i, n); if (!n) filesDone++;
            if (++okJobs === jobs.length) finish();
          }
        } catch (e) {
          if (over) return;
          if (++bad >= giveUp) return;
          await sleep(400 * bad);
        } finally { j.lanes--; }
      }
    };
    const multi = cloud(), lanes = [];
    if (multi) for (let k = 0; k < WS_LANES; k++) lanes.push(lane(viaWs, 4));
    for (let k = 0; k < (multi ? 2 : HTTP_LANES); k++) lanes.push(lane(viaHttp, 20));
    // 线都退了还没传完（有的块失败后没人再领）：再用普通请求补一轮，还不行就报断网
    Promise.all(lanes).then(async () => { if (!over) { await lane(viaHttp, 8); if (!over) { fatal = '网络断了，多次重试都没传上去'; finish(); } } });
    await ended;
    socks.forEach(w => w.close()); ctl.abort(); if (running.size < 2) drain();

    clearInterval(timer); draw();
    running.delete(ss.id);
    const r = await api('upload.end', { id: ss.id }).catch(() => ({ done: filesDone, missing: [] }));
    r.done = Math.max(r.done, filesDone);     // 训练器中途重启过：后台不记得了，按这边数的算
    p.el.remove();
    const sec = Math.max(1, Math.round((performance.now() - t0) / 1000));
    if (stop) App.toast(`已取消，传完的 ${r.done} 个文件留在训练集里`, 'warn');
    else if (fatal) App.toast(`上传没完成：${fatal}。已传好 ${r.done} 个，再拖一次选「跳过同名的」就能接着传`, 'bad', null, null, 15000);
    else App.toast(`传好 ${r.done} 个文件（${mb(total)}，${sec} 秒）` + (skipped ? `，跳过 ${skipped} 个同名的` : '') + (ignored ? `，${ignored} 个不认识的文件没传` : ''), 'ok', null, null, 8000);
    App.emit('uploaded', dir);
    return { done: r.done, failed: r.missing.length, skipped, stopped: stop, error: fatal, seconds: sec, bytes: total, lanes: lanes.length };
  }

  /* 把 el 变成拖放区。onDrop(groups, e)；拖着文件经过时显示 text。
     全页同一时间只有一层提示，里层的区域（训练集卡片）优先。拖着的时候 dragover 一直在来，
     停了就说明已经松手 / 拖走 / 取消，提示自己收掉：只数 dragenter / dragleave 会漏（落在里层、按 Esc、列表重画），提示就一直盖着 */
  let hot = null, hotT = 0;
  const cool = () => { clearTimeout(hotT); if (hot) hot.mask.remove(); hot = null; };
  function zone(el, text, onDrop) {
    const over = e => {
      if (!hasFiles(e)) return;
      e.preventDefault(); e.stopPropagation(); e.dataTransfer.dropEffect = 'copy';
      if (!hot || hot.el !== el || !hot.mask.isConnected) {
        cool(); warm();
        const mask = h(`<div class="drop-mask"><b>${esc(typeof text === 'function' ? text() : text)}</b></div>`);
        el.append(mask); hot = { el, mask };
      }
      clearTimeout(hotT); hotT = setTimeout(cool, 1000);
    };
    el.addEventListener('dragenter', over);
    el.addEventListener('dragover', over);
    el.addEventListener('dragleave', e => { if (hot && hot.el === el && !el.contains(e.relatedTarget)) cool(); });
    el.addEventListener('drop', async e => {
      if (!hasFiles(e)) return;
      e.preventDefault(); e.stopPropagation(); cool(); warm();
      try { const g = await read(e.dataTransfer); if (g.length) await onDrop(g, e); } catch (x) { App.toast(x.message || String(x), 'bad'); }
    });
  }
  window.addEventListener('drop', cool, true);
  // 拖偏了（没落在拖放区里）：别让浏览器跳去打开那张图
  window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('drop', e => { if (hasFiles(e)) e.preventDefault(); });

  App.upload = { warm, send, zone, read, fromInput, merge, junkDir, hasFiles, okName };
})();
