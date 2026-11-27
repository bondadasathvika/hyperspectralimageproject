import { Suspense, lazy, useMemo, useState } from 'react'
import { MINERAL_COLORS, SpectrumChart, type Series } from '../components/charts'
import { PixelImage } from '../components/PixelImage'
import { Button, Card, DatasetSelect, Empty, ErrorBox, Field, Notice, PageHeader, Spinner } from '../components/ui'
import { useApi, useStored } from '../hooks/useApi'
import { api, fmt } from '../services/api'

const Plot = lazy(() => import('../components/Plot').then((m) => ({ default: m.Plot })))

export default function SpectralAnalysis() {
  const list = useApi(api.datasets, [])
  const [dsId, setDsId] = useStored('hm.dataset')
  const meta = useApi(() => api.dataset(dsId), [dsId], !!dsId)
  const lib = useApi(api.library, [])
  const libNames = (lib.data ?? []).map((s: any) => s.name as string)
  const res = useApi(() => api.resample(dsId, libNames), [dsId, libNames.join('|')], !!dsId && libNames.length > 0)
  const [thr, setThr] = useState(5)
  const sep = useApi(() => api.separability(dsId, thr), [dsId, thr], !!dsId)
  const [sel, setSel] = useState<string[]>(['Alunite', 'Kaolinite 1', 'Muscovite', 'Montmorillonite'])
  const [mode, setMode] = useState<'resampled' | 'compare'>('resampled')
  const [px, setPx] = useState<{ row: number; col: number } | null>(null)
  const pxData = useApi(() => api.pixelSpectrum(dsId, px!.row, px!.col), [dsId, px?.row, px?.col], !!px && !!dsId)
  const [libErr, setLibErr] = useState<string | null>(null)
  const m = meta.data
  const spectra: any[] = res.data?.spectra ?? []
  const names = spectra.map((s) => s.name)
  const color = (n: string) => MINERAL_COLORS[names.indexOf(n) % MINERAL_COLORS.length]

  const series: Series[] = useMemo(() => {
    if (!res.data) return []
    const out: Series[] = []
    spectra.filter((s) => sel.includes(s.name)).forEach((s) => {
      out.push({ name: `${s.name}${mode === 'compare' ? ' (resampled)' : ''}`, color: color(s.name), x: res.data!.wavelengths_um, y: s.resampled })
      if (mode === 'compare') out.push({ name: `${s.name} (library)`, color: color(s.name), x: s.library_wavelengths_um, y: s.library_reflectance, dashed: true })
    })
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [res.data, sel, mode])

  const pixelSeries: Series[] = useMemo(() => {
    if (!pxData.data || !res.data) return []
    const out: Series[] = [{ name: `Pixel (${px!.row}, ${px!.col})`, color: '#e8edf4', x: pxData.data.wavelengths_um, y: pxData.data.reflectance }]
    spectra.filter((s) => sel.includes(s.name)).forEach((s) => out.push({ name: s.name, color: color(s.name), x: res.data!.wavelengths_um, y: s.resampled, dashed: true }))
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pxData.data, res.data, sel])

  const upload = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault(); setLibErr(null)
    const form = e.currentTarget
    try { await api.libraryUpload(new FormData(form)); form.reset(); lib.reload() } catch (er: any) { setLibErr(er.message) }
  }

  return (
    <>
      <PageHeader title="Spectral Analysis" subtitle="Reference mineral spectra, their resampling to the sensor's bands, pixel spectra and endmember separability." />
      <div className="mb-4"><DatasetSelect datasets={list.data} value={dsId} onChange={setDsId} /></div>
      <ErrorBox error={meta.error || res.error} />
      {!dsId && <Empty title="Select a dataset">Spectra are resampled to the selected dataset's bands.</Empty>}
      {m && res.data && (
        <div className="space-y-5">
          <Notice>Resampling method: <b>{res.data.method}</b>. {res.data.details.join(' ')}{!res.data.coverage_ok && ' Some bands are not covered by the library.'}</Notice>
          <Card title="Mineral spectral signatures" actions={
            <div className="flex gap-1"><Button kind={mode === 'resampled' ? 'primary' : 'secondary'} onClick={() => setMode('resampled')}>Resampled</Button>
              <Button kind={mode === 'compare' ? 'primary' : 'secondary'} onClick={() => setMode('compare')}>Library vs resampled</Button></div>}>
            <div className="mb-3 flex flex-wrap gap-1.5">
              {names.map((n) => (
                <button key={n} onClick={() => setSel(sel.includes(n) ? sel.filter((x) => x !== n) : [...sel, n])}
                  className={`flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs ${sel.includes(n) ? 'border-navy-600 bg-navy-700 text-ink-1' : 'border-navy-700 text-ink-3'}`}>
                  <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color(n) }} />{n}
                </button>))}
              <Button kind="ghost" onClick={() => setSel(names)}>All</Button><Button kind="ghost" onClick={() => setSel([])}>None</Button>
            </div>
            {series.length ? <SpectrumChart series={series} height={360} /> : <Empty title="Select at least one mineral" />}
            {mode === 'compare' && <p className="mt-1 text-xs text-ink-3">Dashed: original library spectrum (sorted, duplicate wavelengths averaged). Solid: resampled to {m.bands} sensor bands.</p>}
          </Card>

          <div className="grid gap-5 xl:grid-cols-[auto_minmax(0,1fr)]">
            <Card title="Click a pixel">
              <PixelImage src={`/api/datasets/${m.id}/rgb?type=true-color`} rows={m.rows} cols={m.cols} maxHeight={380} onPick={(row, col) => setPx({ row, col })} selected={px} alt="true colour composite" />
            </Card>
            <Card title="Pixel spectrum vs selected endmembers">
              {!px && <Empty title="No pixel selected">Click the image to plot its reflectance spectrum.</Empty>}
              {pxData.loading && <Spinner />}
              {pxData.data && <>
                <p className="mb-2 text-xs text-ink-2">Pixel ({px!.row}, {px!.col}) · mask: <b>{pxData.data.mask_label}</b>{pxData.data.lat != null && ` · ${pxData.data.lat.toFixed(5)}°, ${pxData.data.lon.toFixed(5)}°`}</p>
                <SpectrumChart series={pixelSeries} height={320} />
                <p className="text-xs text-ink-3">The observed spectrum is a mixture; it need not match any single endmember.</p>
              </>}
            </Card>
          </div>

          <Card title="Endmember separability (pairwise spectral angle after resampling)" actions={
            <Field label="Flag below (deg)"><input type="number" value={thr} min={0.5} step={0.5} onChange={(e) => setThr(+e.target.value)} className="w-20" /></Field>}>
            {sep.data && (
              <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_320px]">
                <Suspense fallback={<Spinner label="Loading chart library…" />}><Plot height={460} data={[{
                  type: 'heatmap', z: sep.data.sam_deg, x: sep.data.names, y: sep.data.names,
                  colorscale: [[0, '#cde2fb'], [0.15, '#86b6ef'], [0.4, '#3987e5'], [0.7, '#104281'], [1, '#0b1730']],
                  zmin: 0, zmax: Math.max(...sep.data.sam_deg.flat()), hovertemplate: '%{y} vs %{x}<br>%{z:.2f}°<extra></extra>',
                  colorbar: { title: { text: 'deg', side: 'right' }, tickfont: { color: '#a9b4c4' } },
                  text: sep.data.sam_deg.map((r: number[]) => r.map((v) => v.toFixed(1))), texttemplate: '%{text}', textfont: { size: 9 },
                }]} layout={{ yaxis: { autorange: 'reversed' } }} /></Suspense>
                <div className="space-y-3 text-sm">
                  <p className="text-xs text-ink-2">{sep.data.note}</p>
                  <p className="text-xs text-ink-2">Condition number of the endmember matrix: <span className="font-mono text-ink-1">{fmt(sep.data.condition_number, 1)}</span></p>
                  <div>
                    <div className="mb-1 text-xs font-medium text-ink-1">Pairs below {thr}° ({sep.data.hard_to_separate.length})</div>
                    {sep.data.hard_to_separate.length ? (
                      <ul className="space-y-1 text-xs">{sep.data.hard_to_separate.map((p: any) => <li key={p.a + p.b} className="flex justify-between gap-2"><span>{p.a} ↔ {p.b}</span><span className="font-mono">{p.sam_deg.toFixed(2)}°</span></li>)}</ul>
                    ) : <p className="text-xs text-ink-3">None.</p>}
                  </div>
                  <div>
                    <div className="mb-1 text-xs font-medium text-ink-1">Closest pairs</div>
                    <ul className="space-y-1 text-xs">{sep.data.closest_pairs.map((p: any) => <li key={p.a + p.b} className="flex justify-between gap-2"><span>{p.a} ↔ {p.b}</span><span className="font-mono">{p.sam_deg.toFixed(2)}°</span></li>)}</ul>
                  </div>
                </div>
              </div>)}
          </Card>

          <Card title="Add a library spectrum (USGS splib07 or CSV)">
            <form onSubmit={upload} className="flex flex-wrap items-end gap-3">
              <Field label="Spectrum file" hint="splib07 ASCII (one value per line) or 2-column wavelength,reflectance"><input type="file" name="spectrum" required /></Field>
              <Field label="Wavelength file (splib07 only)"><input type="file" name="wavelengths" /></Field>
              <Field label="Name"><input name="name" placeholder="e.g. Calcite WS272" /></Field>
              <Button type="submit" kind="primary">Add to library</Button>
            </form>
            <div className="mt-2"><ErrorBox error={libErr} /></div>
            <p className="mt-2 text-xs text-ink-3">Added spectra appear in the mineral list above and can be selected when training a model. Download the library from USGS (speclab.cr.usgs.gov / ScienceBase "USGS Spectral Library Version 7").</p>
          </Card>
        </div>
      )}
    </>
  )
}
