// Pipeline figure spec: the LORRAX driver chain (the flowchart design's staircase: stages step down and to the right,
// utilities hang below the stage that feeds them). Drawn by chain-map.js on every driver and utility page; see
// lorrax_flowcharts/figure-kit/pipeline-figure.md. Chips may be { id, label }: the id is what a page's data-driver
// or data-treatment selects.
window.SPECS = window.SPECS || {};
window.SPECS.lorraxPipeline = {
  macros: { '\\bk': '\\mathbf{k}', '\\br': '\\mathbf{r}' },
  layout: { stageWidth: 320, stageHeight: 112, stageStepX: 416, stageStepY: 88 },
  stages: [
    { id: 'mf', number: '01', title: 'Mean field', summary: '$\\psi_{n\\bk}(\\br),\\ E_{n\\bk}$',
      href: 'utilities/qe2wfn/',
      optionsLabel: 'QE', options: ['scf', 'nscf'], handoff: 'WFN.h5 · XML · UPFs',
      helperLabel: 'Convert', helpers: [
        { name: 'qe2wfn', note: 'writes `WFN.h5` from QE', href: 'utilities/qe2wfn/' }] },
    { id: 'gw', number: '02', title: 'GW', summary: '$\\Sigma^{xc}_{n\\bk}(\\omega)\\ \\rightarrow\\ E^{\\mathrm{QP}}_{n\\bk}$',
      subnote: 'auto preproc: `interp_points` · `onebody`',
      href: 'drivers/gw/',
      optionsLabel: 'Σ', options: [{ id: 'gn_ppm', label: 'GN-PPM' }, { id: 'tangential', label: 'tangential' }, { id: 'cohsex', label: 'COHSEX' }, { id: 'hl_ppm', label: 'HL-PPM' }],
      handoff: 'tmp/interactions.h5 · eqp1.dat',
      helperLabel: 'Postprocess & BSE prep', helpers: [
        { name: 'downfold', note: 'compress $V$, $W$ for BSE', href: 'utilities/downfold/' },
        { name: 'bands', note: 'QP bands via H-transform', href: 'utilities/bands/', terminal: true }] },
    { id: 'bse', number: '03', title: 'BSE', summary: '$H^{\\mathrm{BSE}} A^{S} = \\Omega_{S}\\, A^{S}$',
      href: 'drivers/bse/',
      optionsLabel: 'calc', options: [
        { id: 'bse', label: 'absorption', href: 'drivers/bse/' },
        { id: 'exciton-bands', label: 'exciton bands', href: 'drivers/exciton-bands/' }] }
  ]
};
