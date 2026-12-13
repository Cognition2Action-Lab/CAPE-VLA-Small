/* Interactive logic for CAPE-VLA project page */
(function () {
  const D = window.CAPE_DATA;
  if (!D) return;

  /* ---------- 1. Scroll Reveal & Nav Highlight ---------- */
  const revealEls = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            e.target.classList.add('is-in');
            io.unobserve(e.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: '0px 0px -30px 0px' }
    );
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('is-in'));
  }

  // Active nav link highlight
  const sections = ['method', 'results', 'analysis', 'real-world', 'citation']
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  const navLinks = document.querySelectorAll('.nav-links a');
  window.addEventListener(
    'scroll',
    () => {
      const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 28;
      let current = '';
      if (atBottom && sections.length) {
        current = sections[sections.length - 1].id;
      } else {
        const y = window.scrollY + 140;
        for (const s of sections) {
          if (s.offsetTop <= y) current = s.id;
        }
      }
      navLinks.forEach((a) => {
        a.classList.toggle('active', a.getAttribute('href') === '#' + current);
      });
    },
    { passive: true }
  );

  /* ---------- 2. Lightbox Zoom Dialog ---------- */
  const dialog = document.getElementById('img-dialog');
  const dialogImg = document.getElementById('dialog-img');
  const dialogCap = document.getElementById('dialog-caption');
  const dialogClose = document.getElementById('dialog-close');

  document.addEventListener('click', (e) => {
    const trigger = e.target.closest('[data-zoom]');
    if (!trigger) return;
    dialogImg.src = trigger.getAttribute('data-zoom');
    dialogImg.alt = trigger.getAttribute('data-caption') || 'Zoomed figure';
    dialogCap.textContent = trigger.getAttribute('data-caption') || '';
    if (typeof dialog.showModal === 'function') dialog.showModal();
  });

  dialogClose.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => {
    if (e.target === dialog) dialog.close();
  });

  /* ---------- 3. Dark Stage Tabs (SRCT vs AC-MCC) ---------- */
  const stageTabs = document.querySelectorAll('[data-stage-tab]');
  stageTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.stageTab;
      stageTabs.forEach((b) => {
        const active = b.dataset.stageTab === target;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-selected', String(active));
      });
      document.getElementById('panel-srct').classList.toggle('is-active', target === 'srct');
      document.getElementById('panel-acmcc').classList.toggle('is-active', target === 'acmcc');
      if (target === 'acmcc') drawMccCanvases();
    });
  });

  /* ---------- 4. SRCT Interactive Curriculum Explorer ---------- */
  let srctIdx = 0;
  let srctTimer = null;
  const pillsWrap = document.getElementById('srct-pills');
  const tlWrap = document.getElementById('srct-timeline');
  const playBtn = document.getElementById('srct-play-btn');

  D.srctStages.forEach((st, idx) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'step-pill' + (idx === 0 ? ' is-active' : '');
    b.textContent = st.pill;
    b.addEventListener('click', () => {
      stopSrctAuto();
      renderSrct(idx);
    });
    pillsWrap.appendChild(b);

    const cell = document.createElement('div');
    cell.className = 'tl-cell' + (idx === 0 ? ' is-active' : '');
    cell.innerHTML = `<div class="t1">${st.pill.split(' · ')[0]}</div><div class="t2">${st.stepCount}</div>`;
    cell.addEventListener('click', () => {
      stopSrctAuto();
      renderSrct(idx);
    });
    tlWrap.appendChild(cell);
  });

  function renderSrct(idx) {
    srctIdx = idx;
    const st = D.srctStages[idx];
    document.getElementById('srct-title').textContent = st.title;
    document.getElementById('srct-steps').textContent = st.steps;
    document.getElementById('srct-desc').textContent = st.summary;
    document.getElementById('srct-severity').textContent = st.severity;
    document.getElementById('srct-eq').textContent = st.equation;
    document.getElementById('srct-clean-tsr').textContent = st.cleanTsr.toFixed(1) + '%';
    document.getElementById('srct-atomic-tsr').textContent = st.atomicTsr.toFixed(1) + '%';
    document.getElementById('srct-atomic-note').textContent = st.atomicNote;

    document.getElementById('ch-node-obs').className = 'ch-node' + (st.channels.obs ? ' on-obs' : '');
    document.getElementById('ch-node-act').className = 'ch-node' + (st.channels.act ? ' on-act' : '');
    document.getElementById('ch-node-env').className = 'ch-node' + (st.channels.env ? ' on-env' : '');

    document.getElementById('mix-clean').style.width = st.mix.clean + '%';
    document.getElementById('mix-atomic').style.width = st.mix.atomic + '%';
    document.getElementById('mix-two').style.width = st.mix.twoCh + '%';
    document.getElementById('mix-three').style.width = st.mix.threeCh + '%';

    document.getElementById('lbl-clean').textContent = st.mix.clean + '%';
    document.getElementById('lbl-atomic').textContent = st.mix.atomic + '%';
    document.getElementById('lbl-two').textContent = st.mix.twoCh + '%';
    document.getElementById('lbl-three').textContent = st.mix.threeCh + '%';

    Array.from(pillsWrap.children).forEach((el, i) => el.classList.toggle('is-active', i === idx));
    Array.from(tlWrap.children).forEach((el, i) => el.classList.toggle('is-active', i === idx));
  }

  function stopSrctAuto() {
    if (srctTimer) {
      clearInterval(srctTimer);
      srctTimer = null;
      playBtn.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>';
    }
  }

  playBtn.addEventListener('click', () => {
    if (srctTimer) {
      stopSrctAuto();
    } else {
      playBtn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>';
      renderSrct((srctIdx + 1) % D.srctStages.length);
      srctTimer = setInterval(() => {
        renderSrct((srctIdx + 1) % D.srctStages.length);
      }, 3200);
    }
  });
  renderSrct(0);

  /* ---------- 5. AC-MCC Live Math Simulator ---------- */
  const sigmaSlider = document.getElementById('sigma-slider');
  const outlierSlider = document.getElementById('outlier-slider');
  const chunkBarsEl = document.getElementById('chunk-bars');
  const nominalResiduals = [0.22, 0.31, 0.18, 2.4, 0.27, 0.35, 0.19, 0.28];

  function buildChunkSkeleton() {
    chunkBarsEl.innerHTML = '';
    for (let k = 1; k <= 8; k++) {
      const col = document.createElement('div');
      col.className = 'chunk-col';
      col.innerHTML = `
        <span class="cw-val" id="cw-val-${k}">1.00</span>
        <div class="chunk-bar-wrap"><div class="chunk-bar-fill" id="cw-fill-${k}" style="height:90%;background:#3b82f6;"></div></div>
        <span class="cw-k mono">k=${k}${k === 4 ? '*' : ''}</span>
      `;
      chunkBarsEl.appendChild(col);
    }
  }
  buildChunkSkeleton();

  function drawMccCanvases() {
    const sigma = parseFloat(sigmaSlider.value);
    const outlier = parseFloat(outlierSlider.value);
    document.getElementById('sigma-val').textContent = sigma.toFixed(2);
    document.getElementById('outlier-val').textContent = outlier.toFixed(2);
    const maxInf = Math.exp(-0.5) / sigma;
    document.getElementById('max-inf-val').textContent = `e⁻¹/²/σ = ${maxInf.toFixed(3)}`;

    // Update 8-step action chunk weights
    nominalResiduals[3] = outlier;
    nominalResiduals.forEach((r, idx) => {
      const w = Math.exp(-(r * r) / (2 * sigma * sigma));
      const k = idx + 1;
      const fill = document.getElementById(`cw-fill-${k}`);
      const val = document.getElementById(`cw-val-${k}`);
      fill.style.height = Math.max(4, w * 100) + '%';
      fill.style.background = k === 4 ? (w < 0.4 ? '#fbbf24' : '#f97316') : '#3b82f6';
      val.textContent = w.toFixed(2);
      if (k === 4) {
        document.getElementById('spike-weight-note').textContent =
          `k=4 outlier weight: ${w.toFixed(3)} (vs 1.000 under MSE)`;
      }
    });

    // Plot 1: Loss curve
    drawCurve('canvas-loss', {
      xMax: 4.5,
      yMax: 1.5,
      sigma,
      outlier,
      fnMse: (e) => (e * e) / (2 * sigma * sigma),
      fnMcc: (e) => 1 - Math.exp(-(e * e) / (2 * sigma * sigma)),
      yTicks: [0, 0.5, 1.0, 1.5],
      mccLabel: 'AC-MCC ρ_σ(e)',
      mseLabel: 'Scaled MSE'
    });

    // Plot 2: Influence curve
    drawCurve('canvas-grad', {
      xMax: 4.5,
      yMax: Math.max(1.6, maxInf * 2.1),
      sigma,
      outlier,
      fnMse: (e) => e / (sigma * sigma),
      fnMcc: (e) => (e / (sigma * sigma)) * Math.exp(-(e * e) / (2 * sigma * sigma)),
      yTicks: [0, 0.5, 1.0, 1.5],
      mccLabel: 'AC-MCC ‖∇ρ_σ‖',
      mseLabel: 'MSE ‖∇L‖'
    });
  }

  function drawCurve(id, cfg) {
    const canvas = document.getElementById(id);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const pad = { l: 38, r: 16, t: 18, b: 28 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#101012';
    ctx.fillRect(0, 0, W, H);

    const toX = (x) => pad.l + (x / cfg.xMax) * pw;
    const toY = (y) => pad.t + ph - Math.min(1, y / cfg.yMax) * ph;

    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    cfg.yTicks.forEach((yv) => {
      if (yv > cfg.yMax) return;
      const py = toY(yv);
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(W - pad.r, py);
      ctx.stroke();
      ctx.fillStyle = '#71717a';
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText(yv.toFixed(1), 6, py + 4);
    });

    // Vertical marker at outlier
    const ox = toX(cfg.outlier);
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(ox, pad.t);
    ctx.lineTo(ox, H - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);

    // MSE dashed curve
    ctx.strokeStyle = '#71717a';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const e = (i / 120) * cfg.xMax;
      const y = cfg.fnMse(e);
      if (y > cfg.yMax * 1.04) break;
      const px = toX(e);
      const py = toY(y);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // AC-MCC solid blue curve
    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (let i = 0; i <= 140; i++) {
      const e = (i / 140) * cfg.xMax;
      const px = toX(e);
      const py = toY(cfg.fnMcc(e));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Outlier dot on AC-MCC
    const oy = toY(cfg.fnMcc(cfg.outlier));
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath();
    ctx.arc(ox, oy, 5.5, 0, Math.PI * 2);
    ctx.fill();

    // Legend
    ctx.font = '11.5px Inter, sans-serif';
    ctx.fillStyle = '#93c5fd';
    ctx.fillText('— ' + cfg.mccLabel, pad.l + 8, pad.t + 12);
    ctx.fillStyle = '#a1a1a6';
    ctx.fillText('-- ' + cfg.mseLabel, pad.l + 128, pad.t + 12);
    ctx.fillStyle = '#71717a';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText('0', pad.l - 3, H - 10);
    ctx.fillText('‖e‖', W - pad.r - 22, H - 10);
  }

  sigmaSlider.addEventListener('input', drawMccCanvases);
  outlierSlider.addEventListener('input', drawMccCanvases);
  drawMccCanvases();

  /* ---------- 6. Headline Vertical Bar Charts ---------- */
  function renderVBarChart(containerId, items) {
    const el = document.getElementById(containerId);
    el.innerHTML = items
      .map((it) => {
        const cls = it.ours ? 'is-ours' : it.highlightSub ? 'is-sub' : '';
        return `
          <div class="vbar-col ${cls}">
            <div class="vbar-track">
              <div class="vbar-num">${it.value.toFixed(1)}%</div>
              <div class="vbar-fill" style="--v:${Math.max(4, it.value)}%;"></div>
            </div>
            <div class="vbar-lbl">${it.name}</div>
          </div>`;
      })
      .join('');
    requestAnimationFrame(() => el.classList.add('bars-ready'));
  }

  renderVBarChart(
    'chart-sota',
    D.sotaOverall.filter((x) => !x.highlightSub).map((x) => ({
      ...x,
      name: x.name.replace('CronusVLA', 'Cronus').replace('LaRA-VLA', 'LaRA').replace('StableVLA', 'Stable').replace('CAPE-VLA', 'Ours')
    }))
  );
  renderVBarChart('chart-comp', [
    { name: 'Base (7)', value: 39.9, ours: false },
    { name: 'Ours (7)', value: 94.0, ours: true },
    { name: 'Base (3-Ch)', value: 15.9, ours: false },
    { name: 'Ours (3-Ch)', value: 93.7, ours: true }
  ]);
  renderVBarChart('chart-heldout', [
    { name: 'Base (All)', value: 59.3, ours: false },
    { name: 'Ours (All)', value: 85.2, ours: true },
    { name: 'Base (Vis)', value: 28.3, ours: false },
    { name: 'Ours (Vis)', value: 92.7, ours: true }
  ]);

  /* ---------- 7. Split-Lens Slider (Fig 8 vs Fig 9) ---------- */
  const splitStage = document.getElementById('marginal-split');
  const splitRange = document.getElementById('marginal-range');
  splitRange.addEventListener('input', () => {
    splitStage.style.setProperty('--split', splitRange.value + '%');
  });

  /* ---------- 11. Real-World Rollout Accordion + Paired Chart ---------- */
  const rwAccEl = document.getElementById('rw-accordion');
  const rwVideo = document.getElementById('rw-video');

  rwAccEl.innerHTML = D.realWorld.tasks
      .map((t, i) => {
        const gain = (t.oursAvg - t.baseAvg).toFixed(1);
        return `
          <div class="rw-acc-item">
            <button type="button" class="rw-acc-btn" data-rw-idx="${i}"
              aria-expanded="false" aria-controls="rw-acc-body-${i}">
              <div class="rw-acc-meta">
                <div class="rw-t-lbl">${t.label} · ${t.condition}</div>
                <div class="rw-t-name">${t.title}</div>
              </div>
              <div class="rw-acc-right">
                <span class="rw-gain-pill">+${gain} pp</span>
                <span class="rw-plus" aria-hidden="true">+</span>
              </div>
            </button>
            <div class="rw-acc-body" id="rw-acc-body-${i}">
              <div>${t.type}</div>
              <div style="margin-top:8px; color:var(--ink); font-weight:600;">Mean TSR ${t.baseAvg.toFixed(1)}% → ${t.oursAvg.toFixed(1)}% (48 rollouts)</div>
            </div>
          </div>`;
      })
      .join('');

  function selectRwTask(idx, play = false) {
    const t = D.realWorld.tasks[idx];
    document.getElementById('rw-badge').textContent = t.condition;
    document.getElementById('rw-title').textContent = `${t.label} · ${t.title}`;
    document.getElementById('rw-desc').textContent = t.description;

    rwAccEl.querySelectorAll('.rw-acc-btn').forEach((btn, i) => {
      const active = i === idx;
      btn.closest('.rw-acc-item').classList.toggle('is-active', active);
      btn.setAttribute('aria-expanded', String(active));
    });

    if (rwVideo.getAttribute('src') !== t.video) {
      rwVideo.pause();
      rwVideo.poster = t.poster;
      rwVideo.width = t.videoWidth;
      rwVideo.height = t.videoHeight;
      rwVideo.src = t.video;
    }
    if (play) rwVideo.play().catch(() => {});
  }

  rwAccEl.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-rw-idx]');
    if (!btn) return;
    selectRwTask(Number(btn.dataset.rwIdx), true);
  });

  selectRwTask(0);

  // Quantitative Real-World Paired Chart
  function renderRwChart(mode) {
    const chartEl = document.getElementById('rw-paired-chart');
    let groups = [];
    if (mode === 'avg') {
      document.getElementById('rw-kpi-1').textContent = '+39.0 pp';
      document.getElementById('rw-cap-1').textContent = 'Overall mean TSR · 26.6% → 65.6%';
      document.getElementById('rw-kpi-2').textContent = '16 / 16';
      document.getElementById('rw-cap-2').textContent = 'Task–perturbation pairs improved';
      document.getElementById('rw-chart-sub').textContent = 'Each task aggregates 48 physical rollouts across four deployment perturbations (192 total per method).';
      groups = D.realWorld.tasks.map((t) => ({ name: t.label, base: t.baseAvg, ours: t.oursAvg }));
    } else {
      const t = D.realWorld.tasks.find((x) => x.id === mode);
      const gain = (t.oursAvg - t.baseAvg).toFixed(1);
      const peak = Math.max(...t.breakdown.map((b) => b.ours));
      document.getElementById('rw-kpi-1').textContent = `+${gain} pp`;
      document.getElementById('rw-cap-1').textContent = `${t.label} mean TSR · ${t.baseAvg.toFixed(1)}% → ${t.oursAvg.toFixed(1)}%`;
      document.getElementById('rw-kpi-2').textContent = `${peak.toFixed(1)}%`;
      document.getElementById('rw-cap-2').textContent = `Peak perturbation TSR (${t.title})`;
      document.getElementById('rw-chart-sub').textContent = `${t.label}: ${t.title} — 12 physical rollouts per perturbation condition.`;
      groups = t.breakdown.map((b) => ({ name: b.cond, base: b.base, ours: b.ours }));
    }

    chartEl.innerHTML = groups
      .map((g) => {
        const diff = (g.ours - g.base).toFixed(1);
        return `
          <div class="pair-group">
            <div class="pair-group-head">
              <div class="pname">${g.name}</div>
              <div class="pgain">+${diff} pp</div>
            </div>
            <div class="pair-bars">
              <div class="pbar base">
                <div class="pnum">${g.base.toFixed(1)}</div>
                <div class="pfill" style="height:${Math.max(3, g.base)}%;"></div>
              </div>
              <div class="pbar ours">
                <div class="pnum">${g.ours.toFixed(1)}</div>
                <div class="pfill" style="height:${Math.max(3, g.ours)}%;"></div>
              </div>
            </div>
            <div class="pair-series" aria-hidden="true">
              <span>Baseline</span>
              <span>Ours</span>
            </div>
          </div>`;
      })
      .join('');
  }

  document.getElementById('rw-chart-seg').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-rw]');
    if (!btn) return;
    document.querySelectorAll('#rw-chart-seg .rw-seg-btn').forEach((b) => {
      const active = b === btn;
      b.classList.toggle('is-active', active);
      b.setAttribute('aria-pressed', String(active));
    });
    renderRwChart(btn.dataset.rw);
  });
  renderRwChart('avg');

  /* ---------- 12. BibTeX Copy ---------- */
  const copyBtn = document.getElementById('copy-bib-btn');
  const bibText = document.getElementById('bib-text').textContent;
  copyBtn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(bibText);
      copyBtn.textContent = 'Copied ✓';
      setTimeout(() => (copyBtn.textContent = 'Copy'), 1800);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = bibText;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      copyBtn.textContent = 'Copied ✓';
      setTimeout(() => (copyBtn.textContent = 'Copy'), 1800);
    }
  });
})();

(function () {
  const line = document.createElement('div');
  line.className = 'scroll-progress';
  line.setAttribute('aria-hidden', 'true');
  document.body.prepend(line);
  const update = () => {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    line.style.width = `${max > 0 ? (window.scrollY / max) * 100 : 0}%`;
  };
  window.addEventListener('scroll', update, { passive: true });
  window.addEventListener('resize', update);
  update();
})();
