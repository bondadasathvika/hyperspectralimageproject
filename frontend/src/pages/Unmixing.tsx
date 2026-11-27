import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Badge, Button, Card, DatasetSelect, Empty, ErrorBox, Field, Notice, PageHeader, Progress } from '../components/ui'
import { useApi, useJob, useStored } from '../hooks/useApi'
import { api } from '../services/api'

export default function Unmixing() {
  const nav = useNavigate()
  const list = useApi(api.datasets, [])
  const models = useApi(api.models, [])
  const [dsId, setDsId] = useStored('hm.dataset')
  const [modelId, setModelId] = useStored('hm.model')
  const [thr, setThr] = useState(0.3)
  const [samThr, setSamThr] = useState(10)
  const [fcls, setFcls] = useState(true)
  const [jobId, setJobId] = useStored('hm.unmixJob')
  const [err, setErr] = useState<string | null>(null)
  const ds = list.data?.find((d) => d.id === dsId)
  const compat = useApi(() => api.compatible(modelId, dsId), [modelId, dsId], !!modelId && !!dsId && !!ds?.unmixing_allowed)
  const job = useJob(jobId || null, api.unmixStatus, (j) => { if (j.status === 'completed' && j.result?.id) localStorage.setItem('hm.result', j.result.id) })
  const running = job && (job.status === 'running' || job.status === 'queued')
  const compatibleModels = (models.data ?? []).filter((m) => !ds || m.n_bands === ds.bands)

  const run = async () => {
    setErr(null)
    try {
      const r = ds?.unmixing_allowed
        ? await api.predict({ dataset_id: dsId, model_id: modelId, dominant_threshold: thr, sam_threshold_deg: samThr, run_fcls: fcls })
        : await api.indices(dsId)
      setJobId(r.job_id)
    } catch (e: any) { setErr(e.message) }
  }

  return (
    <>
      <PageHeader title="Mineral Unmixing" subtitle="Apply a trained network to every valid pixel (batched), with FCLS, scaled FCLS and SAM classification as classical baselines. Multispectral scenes get mineral group indices instead." />
      <div className="space-y-5">
        <Card title="Inputs">
          <div className="grid gap-4 md:grid-cols-2">
            <Field label="Dataset"><DatasetSelect datasets={list.data} value={dsId} onChange={setDsId} /></Field>
            {ds?.unmixing_allowed !== false && (
              <Field label="Trained model" hint={ds ? `${compatibleModels.length} model(s) with ${ds.bands} bands` : undefined}>
                <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
                  <option value="">— select model —</option>
                  {(models.data ?? []).map((m) => <option key={m.id} value={m.id} disabled={!!ds && m.n_bands !== ds.bands}>{m.name} · {m.sensor} · {m.n_bands} bands{ds && m.n_bands !== ds.bands ? ' (incompatible)' : ''}</option>)}
                </select>
              </Field>)}
          </div>
          {ds && !ds.unmixing_allowed && (
            <div className="mt-3"><Notice tone="warn"><b>{ds.sensor}</b> is multispectral ({ds.bands} bands). Unmixing 12 minerals from so few bands is not physically identifiable, so HyperMineral computes <b>mineral group indices</b> (clay/Al-OH, ferric iron, ferrous iron, carbonate/Mg-OH, gossan). These are relative band ratios, <b>not abundances</b>.</Notice></div>)}
          {ds?.unmixing_allowed && (
            <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
              <Field label="Dominant-mineral threshold" hint="max abundance below this → 'unclassified'"><input type="number" step={0.05} min={0} max={1} value={thr} onChange={(e) => setThr(+e.target.value)} /></Field>
              <Field label="SAM classification threshold (deg)"><input type="number" step={1} value={samThr} onChange={(e) => setSamThr(+e.target.value)} /></Field>
              <Field label="Classical baselines"><select value={String(fcls)} onChange={(e) => setFcls(e.target.value === 'true')}><option value="true">FCLS + scaled FCLS</option><option value="false">Skip</option></select></Field>
            </div>)}
          {compat.data && !compat.data.compatible && <div className="mt-3"><Notice tone="error">{compat.data.reason}</Notice></div>}
          <div className="mt-4 flex gap-2">
            <Button kind="primary" onClick={run}
              disabled={!ds || !!running || (ds.unmixing_allowed && (!modelId || compat.data?.compatible === false))}>
              {ds && !ds.unmixing_allowed ? 'Compute mineral indices' : 'Run unmixing'}
            </Button>
          </div>
          <div className="mt-2"><ErrorBox error={err} /></div>
          {!models.data?.length && ds?.unmixing_allowed && <div className="mt-3"><Empty title="No trained model">Train one first on the Model Training page.</Empty></div>}
        </Card>

        {job && (
          <Card title={<span>{job.kind === 'indices' ? 'Indices' : 'Unmixing'} job <Badge tone={job.status === 'completed' ? 'teal' : job.status === 'failed' ? 'bad' : 'neutral'}>{job.status}</Badge></span>}>
            <Progress value={job.progress} label={job.message} />
            {job.error && <div className="mt-3"><ErrorBox error={job.error} /></div>}
            {job.status === 'completed' && job.result && (
              <div className="mt-4 space-y-2 text-sm">
                <p>Completed in <span className="font-mono">{job.result.runtime_s?.toFixed(1)} s</span> on {job.result.device ?? 'CPU'} · {job.result.valid_pixels?.toLocaleString()} pixels · result <span className="font-mono text-xs">{job.result.id}</span></p>
                <div className="flex gap-2">
                  <Button kind="primary" onClick={() => { localStorage.setItem('hm.result', job.result.id); nav('/maps') }}>View maps</Button>
                  {job.result.type === 'unmixing' && <Button onClick={() => { localStorage.setItem('hm.result', job.result.id); nav('/evaluation') }}>Evaluation</Button>}
                  <Button onClick={() => { localStorage.setItem('hm.result', job.result.id); nav('/export') }}>Export</Button>
                </div>
              </div>)}
          </Card>
        )}
      </div>
    </>
  )
}
