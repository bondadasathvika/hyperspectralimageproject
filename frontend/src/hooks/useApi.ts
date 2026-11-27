import { useCallback, useEffect, useRef, useState } from 'react'
import type { Job } from '../services/api'

/** Load data from the API; re-runs when deps change. */
export function useApi<T>(fn: () => Promise<T>, deps: unknown[] = [], enabled = true) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const fnRef = useRef(fn)
  fnRef.current = fn
  const reload = useCallback(() => {
    if (!enabled) return
    setLoading(true); setError(null)
    fnRef.current().then(setData).catch((e) => setError(String(e.message ?? e))).finally(() => setLoading(false))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, ...deps])
  useEffect(() => { reload() }, [reload])
  return { data, error, loading, reload, setData }
}

/** Poll a background job until it finishes. */
export function useJob(jobId: string | null, fetcher: (id: string) => Promise<Job>, onDone?: (j: Job) => void) {
  const [job, setJob] = useState<Job | null>(null)
  const doneRef = useRef(onDone)
  doneRef.current = onDone
  useEffect(() => {
    if (!jobId) { setJob(null); return }
    let alive = true
    const tick = async () => {
      try {
        const j = await fetcher(jobId)
        if (!alive) return
        setJob(j)
        if (['completed', 'failed', 'cancelled'].includes(j.status)) { doneRef.current?.(j); return }
      } catch (e) { /* transient */ }
      if (alive) setTimeout(tick, 1000)
    }
    tick()
    return () => { alive = false }
  }, [jobId, fetcher])
  return job
}

/** Persist a selection (dataset / result id) across pages. */
export function useStored(key: string, initial = ''): [string, (v: string) => void] {
  const [v, setV] = useState(() => localStorage.getItem(key) ?? initial)
  return [v, (nv: string) => { localStorage.setItem(key, nv); setV(nv) }]
}
