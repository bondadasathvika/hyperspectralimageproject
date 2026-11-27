// Typed REST client. The frontend never computes predictions: everything shown comes from these endpoints.

export type Json = Record<string, any>

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const j = await r.json()
      msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j)
    } catch { /* not JSON */ }
    throw new ApiError(r.status, msg)
  }
  return r.json() as Promise<T>
}

export const get = <T = Json>(url: string) => fetch(url).then((r) => handle<T>(r))
export const post = <T = Json>(url: string, body?: unknown) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) }).then((r) => handle<T>(r))
export const del = <T = Json>(url: string) => fetch(url, { method: 'DELETE' }).then((r) => handle<T>(r))
export const postForm = <T = Json>(url: string, form: FormData) => fetch(url, { method: 'POST', body: form }).then((r) => handle<T>(r))

export interface DatasetSummary {
  id: string; name: string; kind: string; sensor: string; sensor_type: string; platform: string
  rows: number; cols: number; bands: number; valid_pixels: number; georeferenced?: boolean
  created?: string; unmixing_allowed?: boolean; parent_id?: string | null
}

export interface DatasetMeta extends DatasetSummary {
  original_bands: number; wavelengths_um: number[]; fwhm_um: number[] | null; band_names: string[] | null
  removed_bands: { index: number; wavelength_um: number; reason: string }[]
  crs_wkt: string | null; transform: number[] | null; bounds_wgs84: [[number, number], [number, number]] | null
  resolution: { x: number; y: number; unit: string } | null; acquisition_date: string | null
  preprocessing_log: string[]; mask_codes: Record<string, string>; mask_counts: Record<string, number>
  stats: Json; unmixing_note: string | null; is_cuprite_benchmark: boolean; notes?: string
}

export interface ModelSummary {
  id: string; name: string; created: string; architecture: string; sensor: string; n_bands: number
  n_endmembers: number; trained_on_dataset: string; trained_on_dataset_name: string; endmember_names: string[]
  learnable_endmembers: boolean; synthetic_abundance_rmse_30db: number | null; device: string; epochs: number
}

export interface ResultSummary {
  id: string; type: 'unmixing' | 'indices'; created: string; dataset_id: string; dataset_name: string
  sensor: string; model_id?: string; model_name?: string; architecture?: string; valid_pixels: number
}

export interface Job {
  job_id: string; kind: string; status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
  progress: number; message?: string; error?: string | null; result?: any; epoch?: number | null
  total_epochs?: number | null; stage?: number | null; train_loss?: number | null; val_loss?: number | null
  history: Json[]
}

export const api = {
  health: () => get('/api/health'),
  overview: () => get<{ datasets: DatasetSummary[]; models: ModelSummary[]; results: ResultSummary[]; jobs: Job[] }>('/api/overview'),
  datasets: () => get<DatasetSummary[]>('/api/datasets'),
  dataset: (id: string) => get<DatasetMeta>(`/api/datasets/${id}/metadata`),
  loadCuprite: () => post<DatasetMeta>('/api/datasets/sample/cuprite'),
  deleteDataset: (id: string) => del(`/api/datasets/${id}`),
  upload: (form: FormData) => postForm<DatasetMeta>('/api/datasets/upload', form),
  aoi: (id: string, body: Json) => post<DatasetMeta>(`/api/datasets/${id}/aoi`, body),
  pixelSpectrum: (id: string, r: number, c: number) => get(`/api/datasets/${id}/pixel-spectrum/${r}/${c}`),
  maskInfo: (id: string) => get(`/api/datasets/${id}/mask?format=json`),
  bandInfo: (id: string, i: number) => get(`/api/datasets/${id}/band/${i}?format=json`),
  library: () => get<Json[]>('/api/library/endmembers'),
  libraryUpload: (form: FormData) => postForm('/api/library/upload', form),
  resample: (dataset_id: string, minerals?: string[]) => post('/api/library/resample', { dataset_id, minerals }),
  separability: (dataset_id: string, threshold = 5) => get(`/api/library/separability?dataset_id=${dataset_id}&threshold_deg=${threshold}`),
  train: (body: Json) => post<{ job_id: string }>('/api/model/train', body),
  trainingStatus: (jid: string) => get<Job>(`/api/model/training-status/${jid}`),
  cancelJob: (jid: string) => post(`/api/jobs/${jid}/cancel`),
  jobs: () => get<Job[]>('/api/jobs'),
  models: () => get<ModelSummary[]>('/api/models'),
  model: (id: string) => get(`/api/models/${id}`),
  compatible: (mid: string, did: string) => get<{ compatible: boolean; reason: string | null }>(`/api/models/${mid}/compatible/${did}`),
  predict: (body: Json) => post<{ job_id: string }>('/api/unmixing/predict', body),
  unmixStatus: (jid: string) => get<Job>(`/api/unmixing/status/${jid}`),
  indices: (dataset_id: string) => post<{ job_id: string }>('/api/indices/compute', { dataset_id }),
  results: () => get<ResultSummary[]>('/api/results'),
  result: (id: string) => get(`/api/results/${id}`),
  abundanceMaps: (id: string) => get(`/api/results/${id}/abundance-maps`),
  dominantLegend: (id: string, method: string) => get(`/api/results/${id}/dominant-map?format=json&method=${method}`),
  errorInfo: (id: string, method: string, metric: string) => get(`/api/results/${id}/error-map?format=json&method=${method}&metric=${metric}`),
  resultPixel: (id: string, r: number, c: number) => get(`/api/results/${id}/pixel/${r}/${c}`),
  evaluation: (id: string) => get(`/api/results/${id}/evaluation`),
}

/** Fetch a PNG overlay reprojected to WGS84 together with its bounds (for Leaflet). */
export async function fetchOverlay(url: string): Promise<{ src: string; bounds: [[number, number], [number, number]] }> {
  const r = await fetch(url + (url.includes('?') ? '&' : '?') + 'wgs84=true')
  if (!r.ok) throw new ApiError(r.status, (await r.json().catch(() => ({ detail: r.statusText }))).detail)
  const bounds = JSON.parse(r.headers.get('X-Bounds') || 'null')
  return { src: URL.createObjectURL(await r.blob()), bounds }
}

export const fmt = (v: number | null | undefined, d = 4) => (v === null || v === undefined || Number.isNaN(v) ? '—' : v.toFixed(d))
export const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? '—' : `${(100 * v).toFixed(d)} %`)
