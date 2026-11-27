import { Card, Empty, ErrorBox, Notice, PageHeader, ResultSelect } from '../components/ui'
import { useApi, useStored } from '../hooks/useApi'
import { api } from '../services/api'

const ITEMS = [
  ['geotiff', 'GeoTIFF', 'Multi-band float32 raster, one band per mineral (fraction 0–1) or index; CRS and transform preserved when the scene is georeferenced.'],
  ['png', 'PNG maps (zip)', 'Per-mineral maps on the fixed 0–100 % scale + dominant-mineral map and legend.'],
  ['csv', 'CSV table', 'One row per valid pixel: row, col, (lon, lat), NN / FCLS / scaled-FCLS abundances, reconstruction error.'],
  ['npy', 'NumPy arrays (zip)', 'All stored arrays (abundances, masks, error maps, endmembers) + metadata JSON.'],
  ['recon', 'Reconstructed cube (.npy)', 'NN reconstruction s · E a for every pixel, shape rows × cols × bands.'],
  ['json', 'Metrics JSON', 'Result metadata and the full evaluation (with validity notes).'],
  ['pdf', 'PDF report', 'Maps, dominant-mineral map, evaluation tables and method summary.'],
] as const

export default function ExportPage() {
  const results = useApi(api.results, [])
  const [rid, setRid] = useStored('hm.result')
  const meta = useApi(() => api.result(rid), [rid], !!rid)
  const m = meta.data
  return (
    <>
      <PageHeader title="Export" subtitle="Download the stored results. Files are generated on the backend from the saved arrays." />
      <div className="mb-4"><ResultSelect results={results.data} value={rid} onChange={setRid} /></div>
      <ErrorBox error={meta.error} />
      {!rid && <Empty title="No result selected" />}
      {m && (
        <div className="space-y-4">
          {!m.georeferenced && <Notice tone="warn">This result is not georeferenced (e.g. the Cuprite benchmark); the GeoTIFF is written in pixel coordinates without a CRS.</Notice>}
          {m.type === 'indices' && <Notice>Index results: exports contain band-ratio indices, not abundances.</Notice>}
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {ITEMS.filter(([f]) => !(m.type === 'indices' && f === 'recon')).map(([f, label, desc]) => (
              <Card key={f}>
                <div className="flex items-start justify-between gap-3">
                  <div><div className="text-sm font-medium">{label}</div><div className="mt-1 text-xs text-ink-2">{desc}</div></div>
                  <a href={`/api/results/${rid}/export?format=${f}`} className="shrink-0 rounded-md bg-teal-accent px-3 py-1.5 text-sm font-medium text-navy-950 hover:brightness-110" download>Download</a>
                </div>
              </Card>))}
          </div>
        </div>
      )}
    </>
  )
}
