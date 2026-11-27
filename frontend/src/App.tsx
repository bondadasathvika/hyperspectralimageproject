// Cuprite mineral abundance map viewer.
// Every pixel value shown here comes from the trained autoencoder's saved inference arrays
// (GET /api/results/{id}/abundance-cube). Nothing is computed from sample or hardcoded data.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

type Meta = { id: string; model_name: string; dataset_name: string; endmember_names: string[]; rows: number; cols: number; dominant_threshold: number }
type Cube = { rows: number; cols: number; K: number; A: Float32Array; valid: Uint8Array }

// 12 clearly distinguishable categorical colours (one per mineral, by library order).
const COLORS = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4',
  '#42d4f4', '#f032e6', '#bfef45', '#fabed4', '#469990', '#dcbeff']
const UNCLASSIFIED = '#3a3f4b'

// Viridis colour ramp (perceptually uniform): dark purple = low abundance, yellow = high.
const VIRIDIS = ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725']
const hex = (h: string) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]
const RAMP = (() => {
  const s = VIRIDIS.map(hex), out = new Uint8Array(256 * 3)
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (s.length - 1), j = Math.min(Math.floor(t), s.length - 2), f = t - j
    for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(s[j][c] + (s[j + 1][c] - s[j][c]) * f)
  }
  return out
})()
const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`

async function loadData(): Promise<{ meta: Meta; cube: Cube }> {
  const list: { id: string; type: string }[] = await fetch('/api/results').then((r) => r.json())
  const res = list.find((r) => r.type === 'unmixing')
  if (!res) throw new Error('No unmixing result found. Run inference once in the backend to create one.')
  const meta: Meta = await fetch(`/api/results/${res.id}`).then((r) => r.json())
  const r = await fetch(`/api/results/${res.id}/abundance-cube`)
  if (!r.ok) throw new Error(`Could not load abundances (${r.status})`)
  const [rows, cols, K] = r.headers.get('X-Shape')!.split(',').map(Number)
  const buf = await r.arrayBuffer()
  const off = Math.ceil((rows * cols) / 4) * 4
  return { meta, cube: { rows, cols, K, valid: new Uint8Array(buf, 0, rows * cols), A: new Float32Array(buf, off, rows * cols * K) } }
}

export default function App() {
  const [data, setData] = useState<{ meta: Meta; cube: Cube } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [sel, setSel] = useState<number | null>(null) // null = all-minerals map

  useEffect(() => { loadData().then(setData).catch((e) => setError(String(e.message ?? e))) }, [])

  if (error) return <Centered><span className="text-red-300">{error}</span><div className="mt-2 text-ink-3">Start the backend on port 8000 and reload.</div></Centered>
  if (!data) return <Centered>Loading model predictions…</Centered>
  return <Viewer meta={data.meta} cube={data.cube} sel={sel} setSel={setSel} />
}

function Centered({ children }: { children: React.ReactNode }) {
  return <div className="flex h-full flex-col items-center justify-center text-ink-2">{children}</div>
}

function Viewer({ meta, cube, sel, setSel }: { meta: Meta; cube: Cube; sel: number | null; setSel: (k: number | null) => void }) {
  const { rows, cols, K, A, valid } = cube
  const names = meta.endmember_names
  const thr = meta.dominant_threshold ?? 0.3

  // Dominant mineral per pixel = argmax of the model's abundances (-2 below threshold, -1 no data).
  const dominant = useMemo(() => {
    const d = new Int8Array(rows * cols)
    for (let p = 0; p < rows * cols; p++) {
      if (!valid[p]) { d[p] = -1; continue }
      let best = 0, bv = -1
      for (let k = 0; k < K; k++) { const v = A[p * K + k]; if (v > bv) { bv = v; best = k } }
      d[p] = bv >= thr ? best : -2
    }
    return d
  }, [A, valid, rows, cols, K, thr])

  const stats = useMemo(() => {
    if (sel === null) return null
    let sum = 0, max = 0, n = 0
    for (let p = 0; p < rows * cols; p++) { if (!valid[p]) continue; const v = A[p * K + sel]; sum += v; n++; if (v > max) max = v }
    return { mean: sum / n, max }
  }, [sel, A, valid, rows, cols, K])

  // Native-resolution image (1 canvas pixel = 1 scene pixel, same orientation for every map).
  const image = useMemo(() => {
    const c = document.createElement('canvas'); c.width = cols; c.height = rows
    const ctx = c.getContext('2d')!, img = ctx.createImageData(cols, rows)
    const pal = COLORS.map(hex), un = hex(UNCLASSIFIED)
    for (let p = 0; p < rows * cols; p++) {
      const o = p * 4
      if (!valid[p]) continue
      let rgb: number[]
      if (sel === null) rgb = dominant[p] >= 0 ? pal[dominant[p]] : un
      else { const i = Math.round(Math.min(A[p * K + sel], 1) * 255) * 3; rgb = [RAMP[i], RAMP[i + 1], RAMP[i + 2]] }
      img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
    return c
  }, [sel, dominant, A, valid, rows, cols, K])

  return (
    <div className="flex h-full flex-col lg:flex-row">
      <MapCanvas image={image} rows={rows} cols={cols}
        hoverInfo={(r, c) => {
          const p = r * cols + c
          if (!valid[p]) return 'No data'
          const d = dominant[p]
          const head = `Row ${r}, Col ${c}`
          if (sel !== null) return `${head}
${names[sel]}: ${pct(A[p * K + sel])}`
          return d >= 0 ? `${head}
${names[d]}: ${pct(A[p * K + d])}` : `${head}
Unclassified`
        }} />

      <aside className="w-full shrink-0 overflow-y-auto border-t border-navy-700 p-4 lg:w-64 lg:border-l lg:border-t-0">
        {sel !== null && (
          <button onClick={() => setSel(null)} className="mb-3 w-full rounded-md bg-navy-800 px-3 py-2 text-sm hover:bg-navy-700">
            ← All minerals
          </button>
        )}
        <ul className="flex flex-col gap-0.5">
          {names.map((n, k) => (
            <li key={n}>
              <button onClick={() => setSel(k)}
                className={`flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-sm ${sel === k ? 'bg-navy-700 ring-1 ring-teal-accent' : 'hover:bg-navy-800'}`}>
                <span className="h-3.5 w-3.5 shrink-0 rounded-sm" style={{ background: COLORS[k] }} />{n}
              </button>
            </li>
          ))}
          <li className="flex items-center gap-2 px-2 py-1.5 text-sm text-ink-3">
            <span className="h-3.5 w-3.5 shrink-0 rounded-sm" style={{ background: UNCLASSIFIED }} />Unclassified (&lt; {pct(thr, 0)})
          </li>
        </ul>

        {sel !== null && stats && (
          <div className="mt-4 border-t border-navy-700 pt-3">
            <div className="mb-2 font-semibold">{names[sel]}</div>
            <div className="flex justify-between text-sm"><span className="text-ink-2">Mean</span><span className="font-mono">{pct(stats.mean, 2)}</span></div>
            <div className="flex justify-between text-sm"><span className="text-ink-2">Max</span><span className="font-mono">{pct(stats.max, 1)}</span></div>
            <div className="mt-3 h-3 rounded-sm" style={{ background: `linear-gradient(to right, ${VIRIDIS.join(',')})` }} />
            <div className="mt-1 flex justify-between text-[11px] text-ink-2"><span>0%</span><span>50%</span><span>100%</span></div>
          </div>
        )}
      </aside>
    </div>
  )
}

function MapCanvas({ image, rows, cols, hoverInfo }: {
  image: HTMLCanvasElement; rows: number; cols: number; hoverInfo: (r: number, c: number) => string
}) {
  const wrap = useRef<HTMLDivElement>(null), cv = useRef<HTMLCanvasElement>(null)
  const [view, setView] = useState({ s: 1, x: 0, y: 0 })
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null)
  const drag = useRef<{ x: number; y: number } | null>(null)

  const fit = useCallback(() => {
    const { w, h } = size; if (!w || !h) return
    const s = Math.min(w / cols, h / rows) * 0.96
    setView({ s, x: (w - cols * s) / 2, y: (h - rows * s) / 2 })
  }, [size, rows, cols])

  useEffect(() => {
    const el = wrap.current!; const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el); return () => ro.disconnect()
  }, [])
  useEffect(fit, [fit])

  useEffect(() => {
    const c = cv.current; if (!c) return
    const dpr = window.devicePixelRatio || 1
    c.width = size.w * dpr; c.height = size.h * dpr
    const ctx = c.getContext('2d')!; ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, size.w, size.h); ctx.imageSmoothingEnabled = false
    ctx.drawImage(image, view.x, view.y, cols * view.s, rows * view.s)
  }, [image, view, size, rows, cols])

  const zoom = (f: number, px = size.w / 2, py = size.h / 2) => setView((v) => {
    const s = Math.min(Math.max(v.s * f, 0.5), 80)
    return { s, x: px - (px - v.x) * (s / v.s), y: py - (py - v.y) * (s / v.s) }
  })

  useEffect(() => {
    const el = wrap.current!
    const onWheel = (e: WheelEvent) => { e.preventDefault(); const r = el.getBoundingClientRect(); zoom(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - r.left, e.clientY - r.top) }
    el.addEventListener('wheel', onWheel, { passive: false }); return () => el.removeEventListener('wheel', onWheel)
  })

  return (
    <div ref={wrap} className="relative min-h-[420px] flex-1 cursor-grab select-none overflow-hidden bg-navy-900 active:cursor-grabbing"
      onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY }; (e.target as Element).setPointerCapture(e.pointerId) }}
      onPointerUp={() => { drag.current = null }}
      onPointerLeave={() => setTip(null)}
      onPointerMove={(e) => {
        const r = wrap.current!.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top
        if (drag.current) {
          const dx = e.clientX - drag.current.x, dy = e.clientY - drag.current.y
          drag.current = { x: e.clientX, y: e.clientY }; setView((v) => ({ ...v, x: v.x + dx, y: v.y + dy })); setTip(null); return
        }
        const col = Math.floor((mx - view.x) / view.s), row = Math.floor((my - view.y) / view.s)
        setTip(row >= 0 && row < rows && col >= 0 && col < cols ? { x: mx, y: my, text: hoverInfo(row, col) } : null)
      }}>
      <canvas ref={cv} style={{ width: size.w, height: size.h }} className="pixelated absolute left-0 top-0" />
      <div className="absolute right-3 top-3 flex flex-col overflow-hidden rounded-md border border-navy-600 bg-navy-850 text-lg">
        <button className="px-3 py-1 hover:bg-navy-700" onClick={() => zoom(1.4)} aria-label="Zoom in">+</button>
        <button className="border-t border-navy-600 px-3 py-1 hover:bg-navy-700" onClick={() => zoom(1 / 1.4)} aria-label="Zoom out">−</button>
        <button className="border-t border-navy-600 px-2 py-1 text-xs hover:bg-navy-700" onClick={fit}>Fit</button>
      </div>
      {tip && (
        <div className="pointer-events-none absolute z-10 whitespace-pre rounded border border-navy-600 bg-navy-950/95 px-2 py-1 text-xs shadow"
          style={{ left: Math.min(tip.x + 14, size.w - 230), top: Math.min(tip.y + 14, size.h - 70) }}>{tip.text}</div>
      )}
    </div>
  )
}
