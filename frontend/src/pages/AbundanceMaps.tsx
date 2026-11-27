import { useState } from 'react'
import { MineralBars, mineralColor } from '../components/charts'
import { GeoMap } from '../components/GeoMap'
import { PixelImage } from '../components/PixelImage'
import { Badge, Button, Card, ColorBar, DataTable, Empty, ErrorBox, Field, Notice, PageHeader, ResultSelect, Spinner } from '../components/ui'
import { useApi, useStored } from '../hooks/useApi'
import { api, fmt, pct } from '../services/api'

const METHODS = [['nn', 'Neural network'], ['fcls', 'FCLS'], ['sfcls', 'Scaled FCLS']] as const

function PixelPanel({ rid, px, names }: { rid: string; px: { row: number; col: number } | null; names: string[] }) {
  const d = useApi(() => api.resultPixel(rid, px!.row, px!.col), [rid, px?.row, px?.col], !!px)
  const [cmp, setCmp] = useState<'none' | 'fcls' | 'sfcls'>('sfcls')
  if (!px) return <Empty title="Click any pixel">Its composition across all minerals appears here.</Empty>
  if (d.loading || !d.data) return <Spinner />
  const p = d.data
  const loc = `row ${p.row}, col ${p.col}` + (p.lat != null ? ` · ${p.lat.toFixed(5)}°N, ${p.lon.toFixed(5)}°E` : '')
  if (!p.valid) return <Notice>Pixel {loc} is masked (not unmixed).</Notice>
  if (p.indices) return (
    <div><div className="mb-2 font-mono text-xs text-ink-2">{loc}</div>
      <DataTable head={['Index', 'Value']} rows={Object.entries(p.indices).map(([k, v]) => [k, fmt(v as number, 3)])} /></div>)
  const compare = cmp !== 'none' && p[`abundances_${cmp}`] ? { label: cmp === 'fcls' ? 'FCLS' : 'Scaled FCLS', values: names.map((n) => p[`abundances_${cmp}`][n]) } : undefined
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-xs text-ink-2">{loc}</span>
        <select value={cmp} onChange={(e) => setCmp(e.target.value as any)} className="text-xs"><option value="none">NN only</option><option value="fcls">Compare FCLS</option><option value="sfcls">Compare scaled FCLS</option></select>
      </div>
      <MineralBars names={names} values={names.map((n) => p.abundances_nn[n])} compare={compare} height={Math.max(240, names.length * (compare ? 26 : 20))} />
      <p className="mt-1 text-xs text-ink-3">Reconstruction RMSE {fmt(p.rmse_nn, 4)} · SAM {fmt(p.sam_nn_deg, 2)}°. Abundances are model estimates; no ground truth exists for real pixels.</p>
    </div>
  )
}

export default function AbundanceMaps() {
  const results = useApi(api.results, [])
  const [rid, setRid] = useStored('hm.result')
  const meta = useApi(() => api.result(rid), [rid], !!rid)
  const m = meta.data
  const isUnmix = m?.type === 'unmixing'
  const maps = useApi(() => api.abundanceMaps(rid), [rid], !!rid && isUnmix)
  const [method, setMethod] = useState<'nn' | 'fcls' | 'sfcls'>('nn')
  const [k, setK] = useState(0)
  const [k2, setK2] = useState(4)
  const [cmpMode, setCmpMode] = useState<'mineral' | 'method'>('method')
  const [rgb, setRgb] = useState([0, 6, 8])
  const [domMethod, setDomMethod] = useState<'nn' | 'fcls' | 'sfcls' | 'sam'>('nn')
  const legend = useApi(() => api.dominantLegend(rid, domMethod), [rid, domMethod], !!rid && isUnmix)
  const [px, setPx] = useState<{ row: number; col: number } | null>(null)
  const [view, setView] = useState<'image' | 'basemap'>('image')
  const names: string[] = m?.endmember_names ?? m?.indices?.map((i: any) => i.name) ?? []
  const url = (kk: number, meth = method) => `/api/results/${rid}/abundance-maps/${kk}.png?method=${meth}`
  const pick = (row: number, col: number) => setPx({ row, col })

  return (
    <>
      <PageHeader title="Mineral Abundance Maps" subtitle="One map per mineral on a fixed 0–100 % scale, side-by-side comparison, dominant-mineral map and per-pixel composition." />
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <ResultSelect results={results.data} value={rid} onChange={(v) => { setRid(v); setPx(null) }} />
        {m?.georeferenced && <div className="flex gap-1"><Button kind={view === 'image' ? 'primary' : 'secondary'} onClick={() => setView('image')}>Image grid</Button><Button kind={view === 'basemap' ? 'primary' : 'secondary'} onClick={() => setView('basemap')}>Basemap overlay</Button></div>}
      </div>
      <ErrorBox error={meta.error} />
      {!rid && <Empty title="No result selected">Run unmixing first, then pick the result here.</Empty>}
      {m && m.platform === 'airborne' && <div className="mb-4"><Notice tone="warn">Cuprite benchmark: airborne AVIRIS data without georeferencing. Maps are shown in image coordinates.</Notice></div>}

      {m && !isUnmix && (
        <div className="space-y-5">
          <Notice tone="warn">{m.note}</Notice>
          <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_360px]">
            <Card title="Mineral group index maps (2–98 % stretch per index)">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {m.indices.map((ix: any, i: number) => (
                  <div key={ix.name}>
                    <div className="mb-1 text-xs"><span className="text-ink-1">{ix.name}</span> <span className="font-mono text-ink-3">{ix.formula}</span></div>
                    {view === 'basemap' ? <GeoMap overlayUrl={`/api/results/${rid}/index-maps/${i}.png`} height={240} />
                      : <PixelImage src={`/api/results/${rid}/index-maps/${i}.png`} rows={m.rows} cols={m.cols} maxHeight={240} onPick={pick} selected={px} alt={ix.name} />}
                    <ColorBar ramp="orange" min={fmt(ix.p02, 2)} max={fmt(ix.p98, 2)} unit="ratio" />
                    <div className="mt-0.5 text-[11px] text-ink-3">{ix.description}</div>
                  </div>))}
              </div>
              {m.skipped?.length > 0 && <div className="mt-3"><Notice>Skipped: {m.skipped.map((s: any) => `${s.index} (${s.reason})`).join('; ')}</Notice></div>}
            </Card>
            <Card title="Pixel values"><PixelPanel rid={rid} px={px} names={names} /></Card>
          </div>
        </div>
      )}

      {m && isUnmix && (
        <div className="space-y-5">
          <Card title="All minerals" actions={<div className="flex items-center gap-3"><ColorBar ramp="blue" min="0" max="100" unit="% abundance" />
            <div className="flex gap-1">{METHODS.map(([v, l]) => <Button key={v} kind={method === v ? 'primary' : 'secondary'} onClick={() => setMethod(v)} disabled={v !== 'nn' && !m.fcls_run}>{l}</Button>)}</div></div>}>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
              {(maps.data?.maps ?? []).map((mp: any) => (
                <button key={mp.index} onClick={() => setK(mp.index)} className={`rounded-md border p-1.5 text-left ${k === mp.index ? 'border-teal-accent' : 'border-navy-700 hover:border-navy-600'}`}>
                  <img src={url(mp.index)} alt={mp.name} className="pixelated w-full" style={{ aspectRatio: `${m.cols}/${m.rows}`, background: '#0b1424' }} />
                  <div className="mt-1 flex items-center gap-1.5 text-xs"><span className="h-2 w-2 rounded-sm" style={{ background: mp.color }} />{mp.name}</div>
                  <div className="font-mono text-[11px] text-ink-3">mean {pct(mp.mean)} · ≥30 %: {pct(mp.fraction_above_30pct)}</div>
                </button>))}
            </div>
            {maps.data && <p className="mt-2 text-xs text-ink-3">Statistics are for the neural-network estimate.</p>}
          </Card>

          <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
            <Card title={<span>{names[k]} <Badge>{METHODS.find((x) => x[0] === method)![1]}</Badge></span>} actions={
              <Field label="Mineral"><select value={k} onChange={(e) => setK(+e.target.value)}>{names.map((n, i) => <option key={n} value={i}>{n}</option>)}</select></Field>}>
              {view === 'basemap' ? <GeoMap overlayUrl={url(k)} height={480} />
                : <PixelImage src={url(k)} rows={m.rows} cols={m.cols} onPick={pick} selected={px} alt={`${names[k]} abundance`} />}
              <ColorBar ramp="blue" min="0" max="100" unit="% abundance (fixed scale)" />
            </Card>
            <Card title="Pixel composition"><PixelPanel rid={rid} px={px} names={names} /></Card>
          </div>

          <Card title="Side-by-side comparison" actions={
            <div className="flex flex-wrap items-center gap-2">
              <select value={cmpMode} onChange={(e) => setCmpMode(e.target.value as any)}><option value="method">Same mineral: NN vs scaled FCLS vs FCLS</option><option value="mineral">Two minerals (current method)</option></select>
              {cmpMode === 'mineral' && <select value={k2} onChange={(e) => setK2(+e.target.value)}>{names.map((n, i) => <option key={n} value={i}>{n}</option>)}</select>}
            </div>}>
            <div className="grid gap-4 md:grid-cols-3">
              {(cmpMode === 'method' ? METHODS.filter(([v]) => v === 'nn' || m.fcls_run).map(([v, l]) => ({ src: url(k, v), label: `${names[k]} — ${l}` }))
                : [{ src: url(k), label: names[k] }, { src: url(k2), label: names[k2] }]).map((x) => (
                <div key={x.src}><div className="mb-1 text-xs text-ink-2">{x.label}</div>
                  <PixelImage src={x.src} rows={m.rows} cols={m.cols} maxHeight={340} onPick={pick} selected={px} alt={x.label} /></div>))}
            </div>
            <ColorBar ramp="blue" min="0" max="100" unit="% abundance" />
          </Card>

          <div className="grid gap-5 xl:grid-cols-2">
            <Card title="Dominant-mineral map" actions={
              <select value={domMethod} onChange={(e) => setDomMethod(e.target.value as any)}>
                <option value="nn">Neural network (argmax)</option>{m.fcls_run && <><option value="sfcls">Scaled FCLS (argmax)</option><option value="fcls">FCLS (argmax)</option></>}<option value="sam">SAM classification</option></select>}>
              {view === 'basemap' ? <GeoMap overlayUrl={`/api/results/${rid}/dominant-map?method=${domMethod}`} height={420} opacity={0.9} />
                : <PixelImage src={`/api/results/${rid}/dominant-map?method=${domMethod}`} rows={m.rows} cols={m.cols} maxHeight={420} onPick={pick} selected={px} alt="dominant mineral map" />}
              {legend.data && (
                <div className="mt-2">
                  <div className="mb-1 text-xs text-ink-3">Class assigned when {legend.data.threshold}. Fraction of valid pixels:</div>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs sm:grid-cols-3">
                    {legend.data.legend.map((l: any) => <div key={l.index} className="flex items-center justify-between gap-2"><span className="flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm" style={{ background: l.color }} />{l.name}</span><span className="font-mono text-ink-2">{pct(l.fraction)}</span></div>)}
                  </div>
                  <p className="mt-2 text-[11px] text-ink-3">With {names.length} classes some colours are hard to tell apart for colour-vision deficiencies — click a pixel to read its composition, or use the per-mineral maps.</p>
                </div>)}
            </Card>

            <Card title="Combined abundance view (RGB of three minerals)">
              <div className="mb-3 flex flex-wrap gap-2">
                {['R', 'G', 'B'].map((ch, i) => (
                  <Field key={ch} label={ch}><select value={rgb[i]} onChange={(e) => { const n = [...rgb]; n[i] = +e.target.value; setRgb(n) }}>{names.map((n, j) => <option key={n} value={j}>{n}</option>)}</select></Field>))}
              </div>
              <PixelImage src={`/api/results/${rid}/rgb-abundance?r=${rgb[0]}&g=${rgb[1]}&b=${rgb[2]}&method=${method}`} rows={m.rows} cols={m.cols} maxHeight={380} onPick={pick} selected={px} alt="RGB abundance" />
              <p className="text-xs text-ink-3">Each channel = abundance 0–100 % of the chosen mineral ({METHODS.find((x) => x[0] === method)![1]}).</p>
              <div className="mt-1 flex gap-3 text-xs">{rgb.map((j, i) => <span key={i} className="flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ background: ['#f00', '#0f0', '#00f'][i] }} />{names[j]}<span className="h-2 w-2 rounded-sm" style={{ background: mineralColor(j) }} /></span>)}</div>
            </Card>
          </div>
        </div>
      )}
    </>
  )
}
