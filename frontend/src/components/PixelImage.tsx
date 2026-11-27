import { useRef, useState } from 'react'

/**
 * A raster image from the backend shown pixel-exact; clicking reports the (row, col) of the image pixel.
 * rows/cols are the true image dimensions, so the mapping never depends on the display size.
 */
export function PixelImage({ src, rows, cols, onPick, selected, maxHeight = 520, alt, background = '#0b1424' }:
  { src: string; rows: number; cols: number; onPick?: (r: number, c: number) => void; selected?: { row: number; col: number } | null; maxHeight?: number; alt: string; background?: string }) {
  const ref = useRef<HTMLImageElement>(null)
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const toRC = (e: React.MouseEvent) => {
    const el = ref.current!
    const b = el.getBoundingClientRect()
    const c = Math.floor(((e.clientX - b.left) / b.width) * cols)
    const r = Math.floor(((e.clientY - b.top) / b.height) * rows)
    return { r: Math.min(rows - 1, Math.max(0, r)), c: Math.min(cols - 1, Math.max(0, c)) }
  }
  if (failed) return <div className="rounded border border-red-800 p-3 text-xs text-red-200">Image failed to load: {failed}</div>
  return (
    <div className="w-full">
      <div className="relative" style={{ background, width: `min(100%, ${(maxHeight * cols) / rows}px)` }}>
        <img ref={ref} src={src} alt={alt} className={`pixelated block ${onPick ? 'cursor-crosshair' : ''}`}
          style={{ width: '100%', height: 'auto', aspectRatio: `${cols} / ${rows}` }}
          onError={() => setFailed(src)}
          onMouseMove={(e) => setHover(toRC(e))} onMouseLeave={() => setHover(null)}
          onClick={(e) => { if (onPick) { const p = toRC(e); onPick(p.r, p.c) } }} />
        {selected && (
          <div className="pointer-events-none absolute border-2 border-white shadow-[0_0_0_1px_#000]"
            style={{ left: `${(selected.col / cols) * 100}%`, top: `${(selected.row / rows) * 100}%`,
              width: `max(6px, ${100 / cols}%)`, height: `max(6px, ${100 / rows}%)`, transform: 'translate(-25%, -25%)' }} />
        )}
      </div>
      <div className="mt-1 h-4 font-mono text-[11px] text-ink-3">{hover ? `row ${hover.r}, col ${hover.c}` : onPick ? 'click a pixel' : ''}</div>
    </div>
  )
}
