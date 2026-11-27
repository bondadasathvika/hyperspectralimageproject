import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Button, Card, DataTable, Empty, ErrorBox, KindBadge, Notice, PageHeader, Spinner, Stat } from '../components/ui'
import { useApi } from '../hooks/useApi'
import { api, fmt } from '../services/api'

export default function Dashboard() {
  const nav = useNavigate()
  const { data, error, loading, reload } = useApi(api.overview, [])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const loadCuprite = async () => {
    setBusy(true); setErr(null)
    try {
      const m = await api.loadCuprite()
      localStorage.setItem('hm.dataset', m.id)
      reload()
    } catch (e: any) { setErr(e.message) } finally { setBusy(false) }
  }
  const ds = data?.datasets ?? []
  const models = data?.models ?? []
  const results = data?.results ?? []
  const running = (data?.jobs ?? []).filter((j) => j.status === 'running' || j.status === 'queued')
  const latest = results[0]
  const cur = ds.find((d) => d.id === localStorage.getItem('hm.dataset')) ?? ds[0]

  return (
    <>
      <PageHeader title="Dashboard"
        subtitle="Neural-network spectral unmixing of hyperspectral imagery; mineral group indices for multispectral sensors. Every number on this page is read from the backend's stored datasets, models and results."
        actions={<>
          <Button kind="secondary" onClick={() => nav('/datasets')}>Upload Dataset</Button>
          <Button kind="primary" onClick={loadCuprite} disabled={busy}>{busy ? 'Loading…' : 'Load Sample Cuprite Dataset'}</Button>
        </>} />
      <ErrorBox error={error || err} />
      {loading && !data && <Spinner />}
      {data && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Datasets" value={ds.length} hint={`${ds.filter((d) => d.platform === 'satellite').length} satellite`} />
            <Stat label="Trained models" value={models.length} hint={models[0] ? `latest: ${models[0].architecture.toUpperCase()}` : 'none yet'} />
            <Stat label="Analyses" value={results.length} hint={latest ? latest.created.slice(0, 16).replace('T', ' ') : 'none yet'} />
            <Stat label="Running jobs" value={running.length} hint={running[0] ? `${running[0].kind} ${running[0].progress.toFixed(0)} %` : 'idle'} />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <Card title="Current dataset">
              {cur ? (
                <div className="space-y-2 text-sm">
                  <div className="flex items-center gap-2"><span className="font-medium">{cur.name}</span><KindBadge kind={cur.kind} platform={cur.platform} /></div>
                  <div className="grid grid-cols-2 gap-2">
                    <Stat label="Sensor" value={<span className="text-sm">{cur.sensor}</span>} />
                    <Stat label="Size" value={`${cur.rows}×${cur.cols}`} />
                    <Stat label="Bands (after preprocessing)" value={cur.bands} />
                    <Stat label="Valid pixels" value={cur.valid_pixels.toLocaleString()} />
                  </div>
                  {cur.kind === 'benchmark' && <Notice tone="warn">Cuprite is an <b>airborne AVIRIS</b> scene, used here as the development / validation benchmark — not satellite imagery.</Notice>}
                  {!cur.unmixing_allowed && <Notice tone="info">Multispectral sensor: mineral group indices only (no 12-mineral abundances).</Notice>}
                </div>
              ) : <Empty title="No dataset loaded">Load the Cuprite benchmark or upload a satellite scene.</Empty>}
            </Card>

            <Card title="Model status">
              {models.length ? (
                <DataTable head={['Model', 'Sensor', 'Minerals', 'Synthetic abund. RMSE @30 dB']}
                  rows={models.slice(0, 5).map((m) => [m.name, m.sensor, m.n_endmembers, fmt(m.synthetic_abundance_rmse_30db)])} />
              ) : <Empty title="No trained model">Train one on the <Link className="text-teal-accent underline" to="/training">Model Training</Link> page.</Empty>}
              {models.length > 0 && <p className="mt-2 text-xs text-ink-3">RMSE column: held-out synthetic mixtures with known abundances (the only data where abundance accuracy can be measured).</p>}
            </Card>
          </div>

          <Card title="Recent analyses">
            {results.length ? (
              <DataTable head={['Type', 'Dataset', 'Model', 'Sensor', 'Valid pixels', 'Created']}
                rows={results.slice(0, 8).map((r) => [
                  r.type === 'indices' ? 'Mineral indices' : 'Unmixing', r.dataset_name, r.model_name ?? '—', r.sensor,
                  r.valid_pixels.toLocaleString(),
                  <button key={r.id} className="text-teal-accent underline" onClick={() => { localStorage.setItem('hm.result', r.id); nav('/maps') }}>{r.created.slice(0, 16).replace('T', ' ')}</button>,
                ])} />
            ) : <Empty title="No analyses yet">Run unmixing on the Mineral Unmixing page.</Empty>}
          </Card>

          <Card title="Datasets">
            {ds.length ? (
              <DataTable head={['Name', 'Type', 'Sensor', 'Size', 'Bands', 'Georeferenced']}
                rows={ds.map((d) => [d.name, <KindBadge key={d.id} kind={d.kind} platform={d.platform} />, d.sensor, `${d.rows}×${d.cols}`, d.bands, d.georeferenced ? 'yes' : 'no'])} />
            ) : <Empty title="No datasets" />}
          </Card>
        </div>
      )}
    </>
  )
}
