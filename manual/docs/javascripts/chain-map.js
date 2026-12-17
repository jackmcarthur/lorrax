// Chain map for LORRAX driver and utility pages: the pipeline figure of the flowchart design (FigureKit.pipeline with
// SPECS.lorraxPipeline): Mean field -> GW -> BSE stepping down and to the right, utilities hanging below the stage that
// feeds them. The page's own stage, helper or option chip is highlighted (2026-10-20; replaces the 4a staircase).
// Usage in Markdown:  <div class="chain-map" data-driver="gw" data-page="files"></div>
// data-page: overview | keywords | theory | files | deps (files adds the reads/writes row).
// Optional data-treatment on the gw theory page selects the Σ chip.
(function () {
  // Legacy -> canonical 1.0 driver IDs so existing utility pages keep highlighting and showing 1.0 files.
  const ALIAS = {
    pw2bgw: 'qe2wfn',
    centroids: 'interp-points',
    'kin-ion': 'onebody',
    dipole: 'onebody',
    htransform: 'bands'
  };
  const canon = d => ALIAS[d] || d;
  // data-driver -> what to highlight: a stage (focus), a helper box (helper) or an option chip of the focused stage (chip)
  const FOCUS = {
    nscf: { focus: 'mf', chip: 'nscf' }, qe2wfn: { helper: 'qe2wfn' }, pw2bgw: { helper: 'qe2wfn' },
    'interp-points': { focus: 'gw' }, centroids: { focus: 'gw' },
    onebody: { focus: 'gw' }, 'kin-ion': { focus: 'gw' }, dipole: { focus: 'gw' },
    gw: { focus: 'gw' }, bands: { helper: 'bands' }, htransform: { helper: 'bands' }, downfold: { helper: 'downfold' },
    bse: { focus: 'bse', chip: 'bse' }, 'exciton-bands': { focus: 'bse', chip: 'exciton-bands' }
  };
  // files each driver reads and writes (the Files page row); in-process hand-offs are drawn dashed
  const EDGES = [
    ['scf', 'nscf', 'prefix.save'], ['scf', 'qe2wfn', 'prefix.save'],
    ['nscf', 'interp-points', 'WFN.h5'], ['nscf', 'onebody', 'WFN.h5'], ['nscf', 'gw', 'WFN.h5'], ['nscf', 'bands', 'WFN.h5'],
    ['nscf', 'downfold', 'WFN.h5'], ['nscf', 'bse', 'WFN.h5'], ['nscf', 'exciton-bands', 'WFN.h5'],
    ['qe2wfn', 'interp-points', 'WFN.h5'], ['qe2wfn', 'onebody', 'WFN.h5'], ['qe2wfn', 'gw', 'WFN.h5'], ['qe2wfn', 'bands', 'WFN.h5'],
    ['qe2wfn', 'downfold', 'WFN.h5'], ['qe2wfn', 'bse', 'WFN.h5'], ['qe2wfn', 'exciton-bands', 'WFN.h5'],
    ['upf', 'onebody', '*.upf'],
    ['interp-points', 'gw', 'interp_points.dat'], ['interp-points', 'bands', 'interp_points.dat'],
    ['interp-points', 'bse', 'interp_points.dat'], ['interp-points', 'exciton-bands', 'interp_points.dat'],
    ['onebody', 'gw', 'onebody.h5'], ['onebody', 'bse', 'onebody.h5'],
    ['gw', 'downfold', 'tmp/interactions.h5'],
    ['gw', 'bse', 'tmp/interactions.h5'], ['gw', 'bse', 'eqp1.dat'], ['gw', 'bse', 'sigma_mnk.h5'],
    ['gw', 'bands', 'sigma_mnk.h5'], ['gw', 'bands', 'eqp1.dat'],
    ['gw', 'exciton-bands', 'tmp/interactions.h5'], ['gw', 'exciton-bands', 'eqp1.dat'],
    ['downfold', 'bse', 'downfold/tmp/interactions.h5'], ['downfold', 'exciton-bands', 'downfold/tmp/interactions.h5'],
    ['bands', 'out', 'bandstructure.dat'], ['bands', 'out', 'interp_basis_<N>.h5'],
    ['bse', 'out', 'eigenvalues.dat'], ['bse', 'out', 'eigenvectors.h5'],
    ['bse', 'out', 'absorption_eh.dat'], ['bse', 'out', 'absorption_noeh.dat'],
    ['exciton-bands', 'out', 'exciton_bands.dat'], ['exciton-bands', 'out', 'exciton_bands_continuum.dat'],
    // not a file hand-off: bse (kgrid_fine) and exciton-bands run the H-transform in process
    ['bands', 'bse', 'H-transform, in process (no file)', true],
    ['bands', 'exciton-bands', 'H-transform, in process (no file)', true]
  ].map(([from, to, file, inproc]) => ({ from, to, file, inproc: !!inproc }));
  const MONO = "'IBM Plex Mono',monospace";
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  function base() {
    try {
      const href = typeof location !== 'undefined' ? location.href : 'http://localhost/';
      const b = new URL(window.__md_scope || '/', href).href;
      return b.endsWith('/') ? b : b + '/';
    } catch (e) {
      return (typeof location !== 'undefined' ? location.origin : '') + '/';
    }
  }
  function resolveHref(rel) {
    if (!rel) return null;
    try { return new URL(rel, base()).href; } catch (e) { return rel; }
  }

  function caption(d, mode) {
    if (d === 'all' || mode === 'home') {
      return 'The LORRAX workflow: one coarse WFN.h5 feeds GW (with inline preprocessing), bands, downfold, and BSE.';
    }
    const c = canon(d);
    if (mode === 'files') return 'Files ' + c + ' reads and writes.';
    if (mode === 'deps') return 'Where ' + c + ' sits in the chain: what it needs and what reads its output.';
    return 'Where ' + c + ' sits in the chain.';
  }
  function fileRow(d) {
    const c = canon(d);
    const u = a => a.filter((x, i) => a.indexOf(x) === i);
    const pick = (dir, ip) => u(EDGES.filter(e => e[dir] === c && e.inproc === ip).map(e => e.file));
    const chip = (x, col, b, bg, dashed) => `<span style="font-family:${MONO};border:1px ${dashed ? 'dashed' : 'solid'} ${b};color:${col};border-radius:2px;padding:1px 7px;background:${bg};white-space:nowrap">${esc(x)}</span>`;
    return `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;align-items:center;font-size:12.5px">` +
      pick('to', false).map(x => chip(x, '#1f2a44', '#1f2a44', '#ffffff')).join('') +
      pick('to', true).map(x => chip(x, '#6b7894', '#a3abbb', '#ffffff', true)).join('') +
      `<span style="color:#6b7894;padding:0 4px">→ ${esc(c)} →</span>` +
      pick('from', false).map(x => chip(x, '#ffffff', '#131b2e', '#1f2a44')).join('') +
      pick('from', true).map(x => chip(x, '#6b7894', '#a3abbb', '#ffffff', true)).join('') + `</div>`;
  }

  function render(el) {
    if (!window.FigureKit || !window.SPECS || !window.SPECS.lorraxPipeline) return;
    const d = el.dataset.driver, mode = el.dataset.page || 'overview';
    const isHome = d === 'all' || mode === 'home';
    const f = isHome ? {} : (FOCUS[d] || FOCUS[canon(d)] || {});
    const chip = canon(d) === 'gw' ? (el.dataset.treatment || null) : (f.chip || null);
    el.innerHTML = `<div class="lx-map-frame" style="position:relative;overflow:hidden"><div class="lx-map" style="transform-origin:0 0;width:max-content"></div></div>` +
      `<div style="margin-top:8px;font-size:13px;color:#6b7894;line-height:1.4">${esc(caption(d, mode))}</div>` + (mode === 'files' ? fileRow(d) : '');
    window.FigureKit.pipeline(el.querySelector('.lx-map'), window.SPECS.lorraxPipeline, {
      focus: f.focus || null,
      focusAll: isHome,
      focusHelper: f.helper || null,
      focusChip: chip,
      resolveHref
    });
    fit(el);
  }
  function fit(el) {
    const frame = el.querySelector('.lx-map-frame'), map = el.querySelector('.lx-map'), fig = map && map.firstElementChild;
    if (!frame || !fig) return;
    const W = fig.offsetWidth, H = fig.offsetHeight, s = Math.min(1, el.clientWidth / (W + 2));
    map.style.transform = s < 1 ? `scale(${s})` : 'none';
    frame.style.height = Math.ceil(H * s) + 'px';
  }

  // the gw theory page's treatment tabs move the Σ chip
  const TAB = { COHSEX: 'cohsex', 'GN-PPM': 'gn_ppm', 'HL-GPP': 'hl_ppm', 'HL-PPM': 'hl_ppm', TANGENTIAL: 'tangential' };
  function bindTabs() {
    document.querySelectorAll('.tabbed-set > input').forEach(inp => {
      if (inp.dataset.lxBound) return; inp.dataset.lxBound = '1';
      inp.addEventListener('change', () => {
        const lab = document.querySelector(`label[for="${inp.id}"]`), txt = lab ? lab.textContent.trim().toUpperCase() : '';
        const key = Object.keys(TAB).find(k => txt.startsWith(k));
        if (!key) return;
        document.querySelectorAll('.workflow-map[data-page="theory"][data-driver="gw"], .chain-map[data-page="theory"][data-driver="gw"]').forEach(el => { el.dataset.treatment = TAB[key]; render(el); });
      });
    });
  }
  function run() { document.querySelectorAll('.workflow-map[data-driver], .chain-map[data-driver]').forEach(render); bindTabs(); }
  window.addEventListener('resize', () => document.querySelectorAll('.workflow-map, .chain-map').forEach(fit));
  if (window.document$) window.document$.subscribe(run); else document.addEventListener('DOMContentLoaded', run);
  window.LX_CHAIN = { FOCUS, EDGES, render };
})();
