import { useEffect, useState } from 'react'
import { ImageOverlay, MapContainer, Rectangle, TileLayer, useMap, useMapEvents } from 'react-leaflet'
import type { LatLngBoundsExpression } from 'leaflet'
import { fetchOverlay } from '../services/api'

function Fit({ bounds }: { bounds: LatLngBoundsExpression }) {
  const map = useMap()
  useEffect(() => { map.fitBounds(bounds, { padding: [20, 20] }) }, [map, bounds])
  return null
}

function Picker({ onBox, enabled }: { onBox: (b: [[number, number], [number, number]]) => void; enabled: boolean }) {
  const [first, setFirst] = useState<[number, number] | null>(null)
  useMapEvents({
    click(e) {
      if (!enabled) return
      const p: [number, number] = [e.latlng.lat, e.latlng.lng]
      if (!first) setFirst(p)
      else {
        onBox([[Math.min(first[0], p[0]), Math.min(first[1], p[1])], [Math.max(first[0], p[0]), Math.max(first[1], p[1])]])
        setFirst(null)
      }
    },
  })
  return first ? <Rectangle bounds={[first, [first[0] + 1e-5, first[1] + 1e-5]]} pathOptions={{ color: '#2bb3a3' }} /> : null
}

/**
 * Basemap (OpenStreetMap tiles) with a backend PNG reprojected to WGS84 on top.
 * Optional AOI box drawing: click two opposite corners.
 */
export function GeoMap({ overlayUrl, opacity = 0.8, height = 420, aoiMode = false, onAoi, aoi }:
  { overlayUrl: string; opacity?: number; height?: number; aoiMode?: boolean; onAoi?: (b: [[number, number], [number, number]]) => void; aoi?: [[number, number], [number, number]] | null }) {
  const [ov, setOv] = useState<{ src: string; bounds: [[number, number], [number, number]] } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    setErr(null)
    fetchOverlay(overlayUrl).then((o) => alive && setOv(o)).catch((e) => alive && setErr(e.message))
    return () => { alive = false }
  }, [overlayUrl])
  if (err) return <div className="rounded border border-amber-700 bg-amber-950/40 p-3 text-sm text-amber-100">⚠ {err}</div>
  if (!ov) return <div className="text-sm text-ink-2" style={{ height }}>Loading map overlay…</div>
  return (
    <div style={{ height }} className="overflow-hidden rounded-md border border-navy-700">
      <MapContainer bounds={ov.bounds} style={{ height: '100%', width: '100%' }} scrollWheelZoom>
        <TileLayer url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" attribution="&copy; OpenStreetMap contributors" />
        <ImageOverlay url={ov.src} bounds={ov.bounds} opacity={opacity} className="pixelated" />
        <Fit bounds={ov.bounds} />
        {aoi && <Rectangle bounds={aoi} pathOptions={{ color: '#2bb3a3', weight: 2 }} />}
        {onAoi && <Picker onBox={onAoi} enabled={aoiMode} />}
      </MapContainer>
    </div>
  )
}
