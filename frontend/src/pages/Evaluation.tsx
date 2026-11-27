import { useState } from 'react'
import { CompareBars, LossChart, SpectrumChart } from '../components/charts'
import { PixelImage } from '../components/PixelImage'
import { Badge, Button, Card, ColorBar, DataTable, Empty, ErrorBox, Notice, PageHeader, ResultSelect, Spinner } from '../components/ui'
import { useApi, useStored } from '../hooks/useApi'
import { api, fmt, pct } from '../services/api'

const EST = [{ key: 'nn', label: 'Neural network', color: '#3987e5' }, { key: 'fcls_scaled', label: 'Scaled FCLS', color: '#d95926' }, { key: 'fcls', label: 'FCLS', color: '#199e70' }]

export default function Evaluation() {
  const results = useApi(api.results, [])
  const [rid, setRid] = useStored('hm.result')
  const meta = useApi(() => api.result(rid), [rid], !!rid)
  const ev = useApi(() => api.evaluation(rid), [rid], !!rid && meta.data?.type === 'unmixing')
  const model = useApi(() => api.model(meta.data!.model_id), [meta.data?.model_id], !!meta.data?.model_id)
  const [errMethod, setErrMethod] = useState<'nn' | 'fcls' | 'sfcls'>('nn')
  const [errMetric, setErrMetric] = useState<'rmse' | 'sam'>('rmse')
  const errInfo = useApi(() => api.errorInfo(rid, errMethod, errMetric), [rid, errMethod, errMetric], !!ev.data)
  const [px, setPx] = useState<{ row: number; col: number } | null>(null)
  const pxd = useApi(() => api.resultPixel(rid, px!.row, px!.col), [rid, px?.row, px?.col], !!px)
  const m = meta.data, e = ev.data
  const names: string[] = m?.endmember_names ?? []
  const synth = e?.synthetic_from_model

  return (
    <>
      <PageHeader title="Model Evaluation" subtitle="Every metric states the data it was computed on. Abundance accuracy is only reported where true abundances are known (synthetic mixtures)." />
      <div className="mb-4"><ResultSelect results={results.data} value={rid} onChange={setRid} type="unmixing" /></div>
      <ErrorBox error={meta.error || ev.error} />
      {!rid && <Empty title="No result selected" />}
      {m?.type === 'indices' && <Notice>Index results have no reconstruction model and are not evaluated.</Notice>}
      {ev.loading && <Spinner />}
      {m && e && (
        <div className="space-y-5">
          <Card title={<span>Real scene — {m.dataset_name} <Badge tone="warn">no abundance ground truth</Badge></span>}>
            <Notice tone="warn">{e.validity}</Notice>
            <div className="mt-3 grid gap-5 lg:grid-cols-2">
              <DataTable head={['Metric (all valid pixels)', 'Neural network', 'Scaled FCLS', 'FCLS']}
                rows={[
                  ['Reconstruction RMSE', fmt(e.nn.rmse, 5), fmt(e.fcls_scaled?.rmse, 5), fmt(e.fcls?.rmse, 5)],
                  ['Reconstruction MSE', e.nn.mse.toExponential(3), e.fcls_scaled?.mse.toExponential(3) ?? '—', e.fcls?.mse.toExponential(3) ?? '—'],
                  ['Mean SAM (deg)', fmt(e.nn.sam_mean_deg, 3), fmt(e.fcls_scaled?.sam_mean_deg, 3), fmt(e.fcls?.sam_mean_deg, 3)],
                  ['Median SAM (deg)', fmt(e.nn.sam_median_deg, 3), fmt(e.fcls_scaled?.sam_median_deg, 3), fmt(e.fcls?.sam_median_deg, 3)],
                  ['95th pct pixel RMSE', fmt(e.nn.pixel_rmse_p95, 5), fmt(e.fcls_scaled?.pixel_rmse_p95, 5), fmt(e.fcls?.pixel_rmse_p95, 5)],
                ]} />
              <CompareBars height={220} data={[{ label: 'Reconstruction RMSE', ...Object.fromEntries(EST.map((x) => [x.key, e[x.key]?.rmse])) }]} keys={EST.filter((x) => e[x.key])} />
            </div>
            <p className="mt-2 text-xs text-ink-3">FCLS enforces sum-to-one with no brightness term; scaled FCLS adds a per-pixel brightness factor (the same physical model as the network with its scale head). Constraint check (NN): min abundance {fmt(e.min_abundance, 6)}, max |Σa − 1| {e.sum_to_one_max_dev.toExponential(2)}.</p>
          </Card>

          {e.agreement_nn_vs_fcls_scaled && (
            <Card title="Agreement between estimators (not accuracy)">
              <div className="mb-3 grid gap-3 md:grid-cols-2 text-sm">
                <div>NN vs scaled FCLS: abundance RMSE between <b className="font-mono">{fmt(e.agreement_nn_vs_fcls_scaled.abundance_rmse_between)}</b>, dominant-mineral agreement <b className="font-mono">{pct(e.agreement_nn_vs_fcls_scaled.dominant_agreement)}</b></div>
                <div>NN vs FCLS: abundance RMSE between <b className="font-mono">{fmt(e.agreement_nn_vs_fcls.abundance_rmse_between)}</b>, dominant-mineral agreement <b className="font-mono">{pct(e.agreement_nn_vs_fcls.dominant_agreement)}</b></div>
              </div>
              <DataTable head={['Mineral', 'Mean NN', 'Mean scaled FCLS', 'Pearson r', 'RMSE between']}
                rows={names.map((n) => { const a = e.agreement_nn_vs_fcls_scaled.per_mineral[n]; return [n, pct(a.mean_1), pct(a.mean_2), fmt(a.pearson_r, 3), fmt(a.rmse)] })} />
              <p className="mt-2 text-xs text-ink-3">SAM classification ({e.sam_classification.threshold_deg}°) agrees with the NN dominant mineral on {pct(e.sam_classification.agreement_with_nn_dominant)} of pixels; {pct(e.sam_classification.unclassified_fraction)} unclassified.</p>
            </Card>)}

          {synth && (
            <Card title={<span>Synthetic mixtures <Badge tone="teal">true abundances known</Badge></span>}>
              <p className="mb-3 text-xs text-ink-2">{synth.description} Computed when model "{m.model_name}" was trained, using its endmember matrix.</p>
              <div className="grid gap-5 lg:grid-cols-2">
                <DataTable head={['SNR', 'NN abund. RMSE', 'Scaled FCLS', 'FCLS', 'NN recon RMSE', 'NN SAM°']}
                  rows={synth.levels.map((l: any) => [String(l.snr_db), fmt(l.nn.abundance_rmse), fmt(l.fcls_scaled?.abundance_rmse), fmt(l.fcls.abundance_rmse), fmt(l.nn.rmse, 5), fmt(l.nn.sam_mean_deg, 2)])} />
                <CompareBars height={240} data={synth.levels.map((l: any) => ({ label: String(l.snr_db), nn: l.nn.abundance_rmse, fcls_scaled: l.fcls_scaled?.abundance_rmse, fcls: l.fcls.abundance_rmse }))} keys={EST} />
              </div>
              <details className="mt-3 text-sm"><summary className="cursor-pointer text-ink-1">Per-mineral abundance RMSE at 30 dB</summary>
                {(() => { const l = synth.levels.find((x: any) => x.snr_db === 30); return l ? (
                  <DataTable head={['Mineral', 'NN', 'Scaled FCLS', 'FCLS']} rows={names.map((n) => [n, fmt(l.nn.per_mineral_rmse[n]), fmt(l.fcls_scaled?.per_mineral_rmse[n]), fmt(l.fcls.per_mineral_rmse[n])])} />) : null })()}
              </details>
            </Card>)}

          <div className="grid gap-5 xl:grid-cols-2">
            <Card title="Reconstruction error map" actions={<div className="flex gap-1">
              <select value={errMethod} onChange={(x) => setErrMethod(x.target.value as any)}><option value="nn">NN</option>{m.fcls_run && <><option value="sfcls">Scaled FCLS</option><option value="fcls">FCLS</option></>}</select>
              <select value={errMetric} onChange={(x) => setErrMetric(x.target.value as any)}><option value="rmse">RMSE</option><option value="sam">SAM</option></select></div>}>
              <PixelImage src={`/api/results/${rid}/error-map?method=${errMethod}&metric=${errMetric}`} rows={m.rows} cols={m.cols} maxHeight={400} onPick={(row, col) => setPx({ row, col })} selected={px} alt="error map" />
              {errInfo.data && <ColorBar ramp="orange" min="0" max={fmt(errInfo.data.vmax, errMetric === 'rmse' ? 3 : 1)} unit={`${errInfo.data.unit} (scale capped at 99th pct; mean ${fmt(errInfo.data.mean, errMetric === 'rmse' ? 4 : 2)})`} />}
            </Card>
            <Card title="Observed vs reconstructed spectrum">
              {!px && <Empty title="Click a pixel on the error map" />}
              {pxd.data?.observed && <SpectrumChart height={330} series={[
                { name: 'Observed', color: '#e8edf4', x: pxd.data.wavelengths_um, y: pxd.data.observed },
                { name: 'NN reconstruction', color: '#3987e5', x: pxd.data.wavelengths_um, y: pxd.data.reconstructed_nn },
                ...(pxd.data.reconstructed_fcls ? [{ name: 'FCLS reconstruction', color: '#199e70', x: pxd.data.wavelengths_um, y: pxd.data.reconstructed_fcls, dashed: true }] : []),
              ]} />}
              {pxd.data && !pxd.data.valid && <Notice>Masked pixel.</Notice>}
            </Card>
          </div>

          <Card title="Reconstructed image vs original (true colour)">
            <div className="grid gap-4 md:grid-cols-2">
              <div><div className="mb-1 text-xs text-ink-2">Original</div><PixelImage src={`/api/datasets/${m.dataset_id}/rgb?type=true-color`} rows={m.rows} cols={m.cols} maxHeight={340} alt="original" /></div>
              <div><div className="mb-1 text-xs text-ink-2">NN reconstruction (s · E a)</div><PixelImage src={`/api/results/${rid}/reconstructed-rgb`} rows={m.rows} cols={m.cols} maxHeight={340} alt="reconstructed" /></div>
            </div>
            <p className="text-xs text-ink-3">Each image uses its own 2–98 % stretch.</p>
          </Card>

          {model.data && (
            <Card title={`Training curves — ${model.data.name}`} actions={<Button kind="ghost" onClick={() => model.reload()}>Refresh</Button>}>
              <div className="grid gap-4 lg:grid-cols-2">
                <div><div className="mb-1 text-xs text-ink-2">Stage 1 (synthetic), log scale</div><LossChart history={model.data.training.history} stage={1} /></div>
                <div><div className="mb-1 text-xs text-ink-2">Stage 2 (real pixels, validation blocks), log scale</div><LossChart history={model.data.training.history} stage={2} /></div>
              </div>
              <p className="mt-2 text-xs text-ink-3">Device {model.data.training.device} · {model.data.training.n_parameters.toLocaleString()} parameters · {model.data.training.training_time_s.toFixed(0)} s · split: {model.data.training.split ? `${model.data.training.split.train_pixels.toLocaleString()} train / ${model.data.training.split.val_pixels.toLocaleString()} validation pixels in ${model.data.training.split.block_size}-px blocks` : 'synthetic only'}</p>
              {model.data.training.endmember_drift_sam_deg && <p className="text-xs text-ink-3">Learned-endmember drift from library (deg): {Object.entries(model.data.training.endmember_drift_sam_deg).map(([n, v]) => `${n} ${(v as number).toFixed(2)}`).join(', ')}</p>}
            </Card>)}
        </div>
      )}
    </>
  )
}
