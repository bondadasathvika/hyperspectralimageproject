import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

// Mineral colours: same validated order as the backend (render.MINERAL_COLORS).
export const MINERAL_COLORS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#0ca30c', '#9085e9', '#e66767',
  '#1aa3bd', '#a8692e', '#b04fc0', '#7c9a1e', '#6b7a90', '#8a8f3a', '#5a6fb0', '#9a5a5a']
export const mineralColor = (i: number) => MINERAL_COLORS[i % MINERAL_COLORS.length]

const AXIS = { stroke: '#4a5c78', tick: { fill: '#a9b4c4', fontSize: 11 } }
const GRID = <CartesianGrid stroke="#1d2f4a" strokeDasharray="0" vertical={false} />
const TIP = { contentStyle: { background: '#0b1424', border: '1px solid #2a4063', borderRadius: 6, fontSize: 12 }, labelStyle: { color: '#e8edf4' }, itemStyle: { color: '#e8edf4' } }

export interface Series { name: string; color: string; x: number[]; y: (number | null)[]; dashed?: boolean }

/** Wavelength vs reflectance; points sorted by wavelength (AVIRIS band order is not monotonic). */
export function SpectrumChart({ series, height = 300, yLabel = 'Reflectance' }: { series: Series[]; height?: number; yLabel?: string }) {
  // Build one row per distinct wavelength across series.
  const map = new Map<number, Record<string, number | null>>()
  series.forEach((s) => s.x.forEach((x, i) => {
    const k = Math.round(x * 10000) / 10000
    const row = map.get(k) ?? { wl: k }
    row[s.name] = s.y[i]
    map.set(k, row)
  }))
  const data = [...map.values()].sort((a, b) => (a.wl as number) - (b.wl as number))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
        {GRID}
        <XAxis dataKey="wl" type="number" domain={['dataMin', 'dataMax']} {...AXIS} tickFormatter={(v) => v.toFixed(2)}
          label={{ value: 'Wavelength (µm)', position: 'insideBottom', offset: -10, fill: '#a9b4c4', fontSize: 11 }} />
        <YAxis {...AXIS} width={48} label={{ value: yLabel, angle: -90, position: 'insideLeft', fill: '#a9b4c4', fontSize: 11 }} />
        <Tooltip {...TIP} labelFormatter={(v) => `${Number(v).toFixed(4)} µm`} formatter={(v: any) => (typeof v === 'number' ? v.toFixed(4) : v)} />
        {series.length > 1 && <Legend wrapperStyle={{ fontSize: 11, color: '#a9b4c4', paddingTop: 8 }} verticalAlign="top" height={28} />}
        {series.map((s) => (
          <Line key={s.name} dataKey={s.name} stroke={s.color} strokeWidth={2} dot={false} connectNulls={false}
            strokeDasharray={s.dashed ? '5 4' : undefined} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

/** Abundance (0-100 %) of every mineral for one pixel. */
export function MineralBars({ names, values, height = 260, compare }: { names: string[]; values: (number | null)[]; height?: number; compare?: { label: string; values: (number | null)[] } }) {
  const data = names.map((n, i) => ({ name: n, v: values[i] === null ? 0 : 100 * (values[i] as number), c: compare?.values[i] == null ? null : 100 * (compare.values[i] as number) }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }} barGap={2}>
        <CartesianGrid stroke="#1d2f4a" horizontal={false} />
        <XAxis type="number" domain={[0, 100]} {...AXIS} tickFormatter={(v) => `${v}%`} />
        <YAxis type="category" dataKey="name" {...AXIS} width={110} interval={0} />
        <Tooltip {...TIP} formatter={(v: any) => `${Number(v).toFixed(1)} %`} cursor={{ fill: '#142238' }} />
        {compare && <Legend wrapperStyle={{ fontSize: 11 }} />}
        <Bar dataKey="v" name="Neural network" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {data.map((_, i) => <Cell key={i} fill={mineralColor(i)} />)}
        </Bar>
        {compare && <Bar dataKey="c" name={compare.label} fill="#74829a" radius={[0, 4, 4, 0]} isAnimationActive={false} />}
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Training curves: one chart per stage (losses on different scales are never put on twin axes). */
export function LossChart({ history, stage, height = 240 }: { history: Record<string, any>[]; stage: 1 | 2; height?: number }) {
  const data = history.filter((h) => h.stage === stage)
  if (!data.length) return <div className="py-8 text-center text-xs text-ink-3">No stage-{stage} epochs.</div>
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
        {GRID}
        <XAxis dataKey="epoch" {...AXIS} label={{ value: 'Epoch', position: 'insideBottom', offset: -10, fill: '#a9b4c4', fontSize: 11 }} />
        <YAxis {...AXIS} width={64} scale="log" domain={['auto', 'auto']} tickFormatter={(v) => Number(v).toExponential(1)} />
        <Tooltip {...TIP} formatter={(v: any) => Number(v).toExponential(3)} />
        <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" height={24} />
        <Line dataKey="train_loss" name="Training loss" stroke="#3987e5" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line dataKey="val_loss" name="Validation loss" stroke="#d95926" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

/** Grouped bars comparing estimators on one metric. */
export function CompareBars({ data, keys, height = 240, unit = '' }: { data: Record<string, any>[]; keys: { key: string; label: string; color: string }[]; height?: number; unit?: string }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 4 }} barGap={2}>
        {GRID}
        <XAxis dataKey="label" {...AXIS} />
        <YAxis {...AXIS} width={56} />
        <Tooltip {...TIP} formatter={(v: any) => `${Number(v).toFixed(4)}${unit}`} cursor={{ fill: '#142238' }} />
        <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" height={24} />
        {keys.map((k) => <Bar key={k.key} dataKey={k.key} name={k.label} fill={k.color} radius={[4, 4, 0, 0]} isAnimationActive={false} />)}
      </BarChart>
    </ResponsiveContainer>
  )
}
