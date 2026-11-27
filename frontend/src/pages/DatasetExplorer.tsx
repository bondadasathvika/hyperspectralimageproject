import { useState } from 'react'
import { GeoMap } from '../components/GeoMap'
import { PixelImage } from '../components/PixelImage'
import { Badge, Button, Card, ColorBar, DatasetSelect, Empty, ErrorBox, Field, KindBadge, Notice, PageHeader, Spinner, Stat } from '../components/ui'
import { useApi, useStored } from '../hooks/useApi'
import { api, fmt } from '../services/api'

const SENSORS = [
  ['', 'Auto-detect'], ['emit', 'EMIT (L2A NetCDF)'], ['prisma', 'PRISMA (L2D HE5)'], ['enmap', 'EnMAP (L2A)'],
  ['hyperion', 'Hyperion (reflectance GeoTIFF/ENVI)'], ['sentinel-2', 'Sentinel-2 stack'], ['landsat-8/9', 'Landsat 8/9 stack'], ['aster', 'ASTER stack'],
]

function Upload({ onDone }: { onDone: (id: string) => void }) {
  const [files, setFiles] = useState<FileList | null>(null)
  const [sensor, setSensor] = useState('')
  const [name, setName] = useState('')
  const [bbox, setBbox] = useState('')
  const [date, setDate] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const submit = async () => {
    if (!files?.length) return
    const f = new FormData()
    Array.from(files).forEach((x) => f.append('files', x))
    if (name) f.append('name', name)
    if (sensor) f.append('sensor', sensor)
    if (bbox) f.append('bbox', bbox)
    if (date) f.append('acquisition_date', date)
    setBusy(true); setErr(null)
    try { const m = await api.upload(f); onDone(m.id) } catch (e: any) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <Card title="Upload a scene">
      <div className="grid gap-3 md:grid-cols-2">
        <Field label="File(s)" hint="MAT, GeoTIFF, ENVI (.hdr + data), EMIT L2A .nc (+ optional MASK .nc), PRISMA .he5, or a .zip (EnMAP folder, Sentinel-2 SAFE, Landsat C2 L2)">
          <input type="file" multiple onChange={(e) => setFiles(e.target.files)} />
        </Field>
        <Field label="Sensor"><select value={sensor} onChange={(e) => setSensor(e.target.value)}>{SENSORS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></Field>
        <Field label="Name (optional)"><input value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="AOI at ingest (optional)" hint="min_lon,min_lat,max_lon,max_lat — recommended for full EMIT scenes"><input value={bbox} onChange={(e) => setBbox(e.target.value)} placeholder="-117.26,37.50,-117.15,37.58" /></Field>
        <Field label="Acquisition date (required for ASTER)"><input value={date} onChange={(e) => setDate(e.target.value)} placeholder="YYYY-MM-DD" /></Field>
      </div>
      <div className="mt-3 flex items-center gap-3">
        <Button kind="primary" onClick={submit} disabled={!files?.length || busy}>{busy ? 'Reading and preprocessing…' : 'Upload'}</Button>
        {busy && <Spinner label="Large scenes can take a minute" />}
      </div>
      <div className="mt-2"><ErrorBox error={err} /></div>
    </Card>
  )
}

export default function DatasetExplorer() {
  const list = useApi(api.datasets, [])
  const [dsId, setDsId] = useStored('hm.dataset')
  const meta = useApi(() => api.dataset(dsId), [dsId], !!dsId)
  const mask = useApi(() => api.maskInfo(dsId), [dsId], !!dsId)
  const [comp, setComp] = useState<'true-color' | 'false-color' | 'cir'>('true-color')
  const [band, setBand] = useState(40)
  const [view, setView] = useState<'composite' | 'band' | 'mask' | 'ndvi'>('composite')
  const [aoiMode, setAoiMode] = useState(false)
  const [aoi, setAoi] = useState<[[number, number], [number, number]] | null>(null)
  const [pxWin, setPxWin] = useState('')
  const [aoiErr, setAoiErr] = useState<string | null>(null)
  const m = meta.data
  const bandInfo = useApi(() => api.bandInfo(dsId, band), [dsId, band], !!m && view === 'band' && band < (m?.bands ?? 0))

  const imgUrl = !m ? '' : view === 'composite' ? `/api/datasets/${m.id}/rgb?type=${comp}`
    : view === 'band' ? `/api/datasets/${m.id}/band/${band}` : view === 'mask' ? `/api/datasets/${m.id}/mask` : `/api/datasets/${m.id}/ndvi`

  const createAoi = async (body: any) => {
    setAoiErr(null)
    try { const n = await api.aoi(dsId, body); list.reload(); setDsId(n.id); setAoi(null); setAoiMode(false) } catch (e: any) { setAoiErr(e.message) }
  }

  return (
    <>
      <PageHeader title="Dataset Explorer" subtitle="Inspect scene metadata, composites, single bands, masks and location. Preprocessing decisions are logged below." />
      <div className="space-y-5">
        <Upload onDone={(id) => { list.reload(); setDsId(id) }} />
        <Card title="Datasets" actions={m && <Button kind="danger" onClick={async () => { if (confirm(`Delete dataset ${m.name}?`)) { await api.deleteDataset(m.id); setDsId(''); list.reload() } }}>Delete</Button>}>
          <div className="flex flex-wrap items-center gap-3">
            <DatasetSelect datasets={list.data} value={dsId} onChange={setDsId} />
            <Button onClick={async () => { const c = await api.loadCuprite(); list.reload(); setDsId(c.id) }}>Load sample Cuprite</Button>
          </div>
        </Card>
        <ErrorBox error={meta.error} />
        {!dsId && <Empty title="No dataset selected">Upload a scene or load the Cuprite sample.</Empty>}
        {meta.loading && <Spinner />}
        {m && (
          <>
            <div className="flex flex-wrap items-center gap-2"><span className="text-lg font-medium">{m.name}</span><KindBadge kind={m.kind} platform={m.platform} />
              {m.name.includes('DEMO') && <Badge tone="warn">Synthetic demonstration data</Badge>}</div>
            {m.notes && <Notice tone="warn">{m.notes}</Notice>}
            {m.unmixing_note && <Notice>{m.unmixing_note}</Notice>}
            <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
              <Stat label="Sensor" value={<span className="text-sm">{m.sensor}</span>} hint={m.sensor_type} />
              <Stat label="Size (rows × cols)" value={`${m.rows}×${m.cols}`} />
              <Stat label="Bands" value={m.bands} hint={`${m.original_bands} in product`} />
              <Stat label="Wavelength range" value={<span className="text-sm">{Math.min(...m.wavelengths_um).toFixed(3)}–{Math.max(...m.wavelengths_um).toFixed(3)} µm</span>} />
              <Stat label="Resolution" value={<span className="text-sm">{m.resolution ? `${m.resolution.x.toPrecision(3)} ${m.resolution.unit}` : 'n/a'}</span>} />
              <Stat label="CRS" value={<span className="text-sm">{m.georeferenced ? (m.crs_wkt?.match(/(?:GEOGCRS|PROJCRS|GEOGCS|PROJCS)\["([^"]+)"/)?.[1] ?? 'yes') : 'none'}</span>} hint={m.acquisition_date ?? undefined} />
            </div>

            <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
              <Card title="Image viewer" actions={
                <div className="flex flex-wrap gap-1">
                  {(['composite', 'band', 'mask', 'ndvi'] as const).map((v) => <Button key={v} kind={view === v ? 'primary' : 'secondary'} onClick={() => setView(v)}>{v === 'ndvi' ? 'NDVI' : v[0].toUpperCase() + v.slice(1)}</Button>)}
                </div>}>
                <div className="mb-3 flex flex-wrap items-center gap-3 text-sm">
                  {view === 'composite' && <select value={comp} onChange={(e) => setComp(e.target.value as any)}>
                    <option value="true-color">True colour (0.65 / 0.55 / 0.47 µm)</option>
                    <option value="false-color">SWIR false colour (2.20 / 1.65 / 0.86 µm)</option>
                    <option value="cir">Colour infrared (0.86 / 0.65 / 0.55 µm)</option>
                  </select>}
                  {view === 'band' && <>
                    <input type="range" min={0} max={m.bands - 1} value={Math.min(band, m.bands - 1)} onChange={(e) => setBand(+e.target.value)} className="w-64" />
                    <span className="font-mono text-xs">band {band} · {m.wavelengths_um[band]?.toFixed(4)} µm{m.band_names ? ` · ${m.band_names[band]}` : ''}</span>
                    {bandInfo.data && <ColorBar ramp="gray" min={fmt(bandInfo.data.p02, 3)} max={fmt(bandInfo.data.p98, 3)} unit="reflectance (2–98 % stretch)" />}
                  </>}
                  {view === 'ndvi' && <ColorBar ramp="gray" min="-0.2" max="0.8" unit="NDVI (red→green ramp)" />}
                </div>
                <PixelImage key={imgUrl} src={imgUrl} rows={m.rows} cols={m.cols} alt={`${view} of ${m.name}`} />
                {view === 'mask' && mask.data && (
                  <div className="mt-2 flex flex-wrap gap-3 text-xs">
                    {Object.entries(mask.data.codes as Record<string, string>).map(([k, label]) => (
                      <span key={k} className="flex items-center gap-1.5">
                        <span className="inline-block h-3 w-3 rounded-sm border border-navy-600" style={{ background: k === '0' ? 'transparent' : mask.data!.colors[k] }} />
                        {label}: <span className="font-mono">{(mask.data!.counts[label] ?? 0).toLocaleString()}</span>
                      </span>))}
                  </div>)}
              </Card>

              <Card title="Preprocessing log">
                <ol className="max-h-[520px] list-decimal space-y-1.5 overflow-y-auto pl-4 text-xs text-ink-2">
                  {m.preprocessing_log.map((l, i) => <li key={i}>{l}</li>)}
                </ol>
                {m.removed_bands.length > 0 && (
                  <details className="mt-3 text-xs text-ink-2"><summary className="cursor-pointer text-ink-1">Removed bands ({m.removed_bands.length})</summary>
                    <ul className="mt-1 space-y-0.5 font-mono">{m.removed_bands.map((b) => <li key={b.index}>#{b.index} {b.wavelength_um.toFixed(4)} µm — {b.reason}</li>)}</ul>
                  </details>)}
              </Card>
            </div>

            <Card title="Location & Area of Interest">
              {m.georeferenced ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center gap-3 text-sm">
                    <Button kind={aoiMode ? 'primary' : 'secondary'} onClick={() => { setAoiMode(!aoiMode); setAoi(null) }}>{aoiMode ? 'Click two corners on the map…' : 'Draw AOI rectangle'}</Button>
                    {aoi && <><span className="font-mono text-xs">{aoi[0][1].toFixed(4)}, {aoi[0][0].toFixed(4)} → {aoi[1][1].toFixed(4)}, {aoi[1][0].toFixed(4)}</span>
                      <Button kind="primary" onClick={() => createAoi({ bbox_lonlat: [aoi[0][1], aoi[0][0], aoi[1][1], aoi[1][0]] })}>Crop to AOI</Button></>}
                  </div>
                  <GeoMap overlayUrl={`/api/datasets/${m.id}/rgb?type=true-color`} aoiMode={aoiMode} onAoi={setAoi} aoi={aoi} />
                </div>
              ) : <Notice>This dataset has no georeferencing (the Cuprite benchmark files contain none), so it cannot be placed on a map. Use a pixel-window AOI instead.</Notice>}
              <div className="mt-3 flex flex-wrap items-end gap-3">
                <Field label="Pixel-window AOI" hint="row0,row1,col0,col1 (end exclusive)"><input value={pxWin} onChange={(e) => setPxWin(e.target.value)} placeholder="0,120,0,95" /></Field>
                <Button onClick={() => createAoi({ pixel_window: pxWin.split(',').map(Number) })} disabled={pxWin.split(',').length !== 4}>Crop window</Button>
              </div>
              <div className="mt-2"><ErrorBox error={aoiErr} /></div>
            </Card>
          </>
        )}
      </div>
    </>
  )
}
