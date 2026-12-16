// Pipeline figure spec: the LORRAX driver chain (the flowchart design's staircase: stages step down and to the right,
// utilities hang below the stage that feeds them). Drawn by chain-map.js on every driver and utility page; see
// lorrax_flowcharts/figure-kit/pipeline-figure.md. Chips may be { id, label }: the id is what a page's data-driver
// or data-treatment selects.
window.SPECS = window.SPECS || {};
window.SPECS.lorraxPipeline = {
  macros: { '\\bk': '\\mathbf{k}', '\\br': '\\mathbf{r}' },
  layout: { stageWidth: 320, stageStepX: 416, stageStepY: 88 },
  stages: [
    { id: 'mf', number: '01', title: 'Mean field', summary: '$\\psi_{n\\bk}(\\br),\\ E_{n\\bk}$',
      optionsLabel: 'QE', options: ['scf', 'nscf'], handoff: 'WFN.h5',
      helperLabel: 'GW inputs', helpers: [
        { name: 'qe2wfn', note: 'writes `WFN.h5` from QE' },
        { name: 'interp-points', note: 'ISDF interpolation points $\\br_{\\mu}$ (auto in `gw`)' },
        { name: 'onebody', note: '`onebody.h5`: $H_0$, $\\hat{v}$, $A_{\\bk}$ (auto in `gw`)' }] },
    { id: 'gw', number: '02', title: 'GW', summary: '$\\Sigma^{xc}_{n\\bk}(\\omega)\\ \\rightarrow\\ E^{\\mathrm{QP}}_{n\\bk}$',
      optionsLabel: 'Σ', options: [{ id: 'gn_ppm', label: 'GN-PPM' }, { id: 'tangential', label: 'tangential' }, { id: 'cohsex', label: 'COHSEX' }, { id: 'hl_ppm', label: 'HL-GPP' }],
      handoff: 'tmp/interactions.h5 · eqp1.dat',
      helperLabel: 'BSE inputs', helpers: [
        { name: 'bands', note: 'QP bands via H-transform' },
        { name: 'downfold', note: 'compress $V$, $W$ for BSE' }] },
    { id: 'bse', number: '03', title: 'BSE', summary: '$H^{\\mathrm{BSE}} A^{S} = \\Omega_{S}\\, A^{S}$',
      optionsLabel: 'calc', options: [{ id: 'bse', label: 'absorption' }, { id: 'exciton-bands', label: 'exciton bands' }] }
  ]
};
