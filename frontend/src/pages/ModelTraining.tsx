import { useState } from 'react'
import { LossChart } from '../components/charts'
import { Badge, Button, Card, DataTable, DatasetSelect, Empty, ErrorBox, Field, Notice, PageHeader, Progress, Stat } from '../components/ui'
import { useApi, useJob, useStored } from '../hooks/useApi'
import { api, fmt } from '../services/api'

const DEFAULTS = {
  architecture: 'fc', epochs_stage1: 60, epochs_stage2: 40, batch_size: 512, lr: 0.001, lr_stage2: 0.0002,
  n_synthetic: 60000, dirichlet_alpha: 0.3, max_active: 4, snr_min: 20, snr_max: 40, brightness_min: 0.5, brightness_max: 1.2,
  bilinear_max: 0.1, lambda_rec: 1, lambda_sam: 0.1, lambda_sparse: 0.001, sparsity_type: 'entropy', lambda_tv: 0,
  lambda_synth: 1, learnable_endmembers: false, lambda_drift: 10, scale_head: true, patience: 8, val_fraction: 0.2,
  block_size: 16, dropout: 0.1, seed: 42, device: 'auto',
}
type P = typeof DEFAULTS

export default function ModelTraining() {
  const list = useApi(api.datasets, [])
  const [dsId, setDsId] = useStored('hm.dataset')
  const lib = useApi(api.library, [])
  const models = useApi(api.models, [])
  const [p, setP] = useState<P>(DEFAULTS)
  const [minerals, setMinerals] = useState<string[] | null>(null)
  const [name, setName] = useState('')
  const [jobId, setJobId] = useStored('hm.trainJob')
  const [err, setErr] = useState<string | null>(null)
  const job = useJob(jobId || null, api.trainingStatus, (j) => { if (j.status === 'completed') models.reload() })
  const ds = list.data?.find((d) => d.id === dsId)
  const names: string[] = (lib.data ?? []).map((s: any) => s.name)
  const chosen = minerals ?? names.filter((n) => (lib.data ?? []).find((s: any) => s.name === n)?.group === 'cuprite')

  const num = (k: keyof P, label: string, step = 'any', hint?: string) => (
    <Field label={label} hint={hint}><input type="number" step={step} value={p[k] as number} onChange={(e) => setP({ ...p, [k]: +e.target.value })} /></Field>)

  const start = async () => {
    setErr(null)
    try {
      const r = await api.train({ dataset_id: dsId, name: name || undefined, minerals: chosen, ...p })
      setJobId(r.job_id)
    } catch (e: any) { setErr(e.message) }
  }
  const running = job && (job.status === 'running' || job.status === 'queued')

  return (
    <>
      <PageHeader title="Model Training"
        subtitle="Stage 1: supervised pre-training on synthetic Dirichlet mixtures of the library endmembers (known abundances). Stage 2: unsupervised fine-tuning on the real pixels (reconstruction + SAM + sparsity, with a synthetic anchor term). Mineral signatures are never used as pixel labels." />
      <div className="space-y-5">
        <Card title="Dataset and endmembers">
          <div className="flex flex-wrap items-center gap-3">
            <DatasetSelect datasets={list.data} value={dsId} onChange={setDsId} filter={(d) => !!d.unmixing_allowed} />
            {ds && <span className="text-xs text-ink-2">{ds.sensor} · {ds.bands} bands · {ds.valid_pixels.toLocaleString()} valid pixels</span>}
          </div>
          {list.data && list.data.some((d) => !d.unmixing_allowed) && <p className="mt-2 text-xs text-ink-3">Multispectral datasets are hidden: they cannot be unmixed into individual minerals.</p>}
          <div className="mt-3 flex flex-wrap gap-1.5">
            {names.map((n) => (
              <button key={n} onClick={() => setMinerals(chosen.includes(n) ? chosen.filter((x) => x !== n) : [...chosen, n])}
                className={`rounded border px-2 py-0.5 text-xs ${chosen.includes(n) ? 'border-teal-700 bg-teal-900/40 text-teal-100' : 'border-navy-700 text-ink-3'}`}>{n}</button>))}
          </div>
          <p className="mt-1 text-xs text-ink-3">{chosen.length} endmembers selected (K = network output size).</p>
        </Card>

        <Card title="Hyperparameters">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6">
            <Field label="Architecture"><select value={p.architecture} onChange={(e) => setP({ ...p, architecture: e.target.value })}>
              <option value="fc">FC autoencoder (B→256→128→64→K)</option><option value="cnn1d">1-D CNN encoder</option></select></Field>
            {num('epochs_stage1', 'Epochs – stage 1', '1')}
            {num('epochs_stage2', 'Epochs – stage 2', '1', '0 = synthetic only')}
            {num('batch_size', 'Batch size', '1')}
            {num('lr', 'Learning rate (stage 1)')}
            {num('lr_stage2', 'Learning rate (stage 2)')}
            {num('snr_min', 'SNR min (dB)')}
            {num('snr_max', 'SNR max (dB)')}
            {num('dirichlet_alpha', 'Dirichlet α', 'any', '< 1 = sparse mixtures')}
            {num('max_active', 'Max minerals / pixel', '1')}
            {num('n_synthetic', 'Synthetic samples', '1000')}
            {num('bilinear_max', 'Bilinear term max')}
            {num('brightness_min', 'Brightness min')}
            {num('brightness_max', 'Brightness max')}
            {num('lambda_rec', 'λ reconstruction (st. 1)')}
            {num('lambda_sam', 'λ SAM')}
            {num('lambda_sparse', 'λ sparsity')}
            <Field label="Sparsity type"><select value={p.sparsity_type} onChange={(e) => setP({ ...p, sparsity_type: e.target.value })}><option value="entropy">Entropy</option><option value="l_half">L1/2</option></select></Field>
            {num('lambda_tv', 'λ total variation')}
            {num('lambda_synth', 'λ synthetic anchor (st. 2)')}
            {num('patience', 'Early-stop patience', '1')}
            {num('val_fraction', 'Validation fraction')}
            {num('block_size', 'Spatial block (px)', '1')}
            {num('seed', 'Random seed', '1')}
            <Field label="Brightness scale head"><select value={String(p.scale_head)} onChange={(e) => setP({ ...p, scale_head: e.target.value === 'true' })}><option value="true">On (per-pixel illumination)</option><option value="false">Off</option></select></Field>
            <Field label="Learnable endmembers"><select value={String(p.learnable_endmembers)} onChange={(e) => setP({ ...p, learnable_endmembers: e.target.value === 'true' })}><option value="false">Fixed (library)</option><option value="true">Learnable (regularised)</option></select></Field>
            {p.learnable_endmembers && num('lambda_drift', 'λ endmember drift')}
            <Field label="Device"><select value={p.device} onChange={(e) => setP({ ...p, device: e.target.value })}><option value="auto">Auto</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></Field>
            <Field label="Model name"><input value={name} onChange={(e) => setName(e.target.value)} placeholder="optional" /></Field>
          </div>
          <div className="mt-4 flex gap-2">
            <Button kind="primary" onClick={start} disabled={!dsId || !!running || chosen.length < 2}>Start training</Button>
            <Button onClick={() => setP(DEFAULTS)}>Reset defaults</Button>
            {running && <Button kind="danger" onClick={() => api.cancelJob(jobId)}>Cancel</Button>}
          </div>
          <div className="mt-2"><ErrorBox error={err} /></div>
        </Card>

        {job && (
          <Card title={<span>Training job <span className="font-mono text-xs text-ink-3">{job.job_id}</span> <Badge tone={job.status === 'completed' ? 'teal' : job.status === 'failed' ? 'bad' : 'neutral'}>{job.status}</Badge></span>}>
            <Progress value={job.progress} label={job.stage ? `Stage ${job.stage} · epoch ${job.epoch}/${job.total_epochs} (max; early stopping may end sooner)` : job.message} />
            <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
              <Stat label="Current stage" value={job.stage ?? '—'} />
              <Stat label="Training loss" value={fmt(job.train_loss, 6)} />
              <Stat label="Validation loss" value={fmt(job.val_loss, 6)} />
              <Stat label="Checkpoint" value={<span className="text-sm">{job.status === 'completed' ? job.result?.model_id : 'pending'}</span>} />
            </div>
            {job.error && <div className="mt-3"><ErrorBox error={job.error} /></div>}
            <div className="mt-4 grid gap-4 lg:grid-cols-2">
              <div><div className="mb-1 text-xs text-ink-2">Stage 1 — synthetic (abundance MSE + reconstruction), log scale</div><LossChart history={job.history} stage={1} /></div>
              <div><div className="mb-1 text-xs text-ink-2">Stage 2 — real pixels (recon + SAM + sparsity + anchor), log scale</div><LossChart history={job.history} stage={2} /></div>
            </div>
            <p className="mt-2 text-xs text-ink-3">Stage-2 validation loss is computed on held-out spatial blocks of the scene (excludes the anchor and TV terms).</p>
          </Card>
        )}

        <Card title="Saved models">
          {models.data?.length ? (
            <DataTable head={['Name', 'Arch.', 'Sensor', 'Bands', 'K', 'Epochs', 'Device', 'Synthetic abund. RMSE @30 dB', 'Created']}
              rows={models.data.map((m) => [m.name, m.architecture, m.sensor, m.n_bands, m.n_endmembers, m.epochs, m.device, fmt(m.synthetic_abundance_rmse_30db), m.created.slice(0, 16).replace('T', ' ')])} />
          ) : <Empty title="No saved models" />}
          <Notice>Checkpoints store the weights plus sensor, band wavelengths, endmember names and matrix, normalisation statistics, hyperparameters and training metrics. A model is only applied to datasets with the same bands (±1 nm).</Notice>
        </Card>
      </div>
    </>
  )
}
