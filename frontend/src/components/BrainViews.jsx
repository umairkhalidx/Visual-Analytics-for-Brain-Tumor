import { useEffect, useRef, useState } from 'react'
import { Maximize2, Minimize2 } from 'lucide-react'
import Plotly from 'plotly.js-dist-min'

function useImage(src, onReady) {
  const ref = useRef(null)
  useEffect(() => {
    if (!src) {
      ref.current = null
      onReady?.()
      return
    }
    const img = new Image()
    img.onload = () => {
      ref.current = img
      onReady?.()
    }
    img.src = src
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src])
  return ref
}

/**
 * Option 1: Clean 2D Anatomical Brain Map showing Harvard-Oxford regions,
 * detected tumor boundary, SiNG uncertainty heatmap, and interactive region highlight.
 */
export function BrainSliceMap({
  overlays,
  atlasLabels,
  activeRegionId,
  onSelectRegion,
  isFullscreen = false,
  onToggleFullscreen,
}) {
  const canvasRef = useRef(null)
  const atlasCanvasRef = useRef(null)
  const [tick, setTick] = useState(0)
  const [hoverInfo, setHoverInfo] = useState(null)

  const bump = () => setTick((t) => t + 1)
  const silRef = useImage(overlays?.brain_silhouette, bump)
  const uncRef = useImage(overlays?.uncertainty, bump)
  const maskRef = useImage(overlays?.mask, bump)

  useEffect(() => {
    const src = overlays?.atlas_id_map
    if (!src) return
    const img = new Image()
    img.onload = () => {
      const off = atlasCanvasRef.current || document.createElement('canvas')
      off.width = img.width
      off.height = img.height
      off.getContext('2d', { willReadFrequently: true }).drawImage(img, 0, 0)
      atlasCanvasRef.current = off
      bump()
    }
    img.src = src
  }, [overlays?.atlas_id_map])

  useEffect(() => {
    const canvas = canvasRef.current
    const sil = silRef.current
    if (!canvas || !sil) return

    const w = sil.width
    const h = sil.height
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }

    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, w, h)
    ctx.drawImage(sil, 0, 0)

    // Highlight selected/hovered Harvard-Oxford region directly on the brain map
    if (activeRegionId && atlasCanvasRef.current) {
      const off = atlasCanvasRef.current
      const idData = off.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data
      const hiImg = ctx.createImageData(w, h)
      const dst = hiImg.data
      for (let i = 0; i < idData.length; i += 4) {
        const id = idData[i] + (idData[i + 1] << 8)
        if (id === activeRegionId) {
          dst[i] = 59
          dst[i + 1] = 130
          dst[i + 2] = 246
          dst[i + 3] = 115
        }
      }
      const tmp = document.createElement('canvas')
      tmp.width = w
      tmp.height = h
      tmp.getContext('2d').putImageData(hiImg, 0, 0)
      ctx.drawImage(tmp, 0, 0)
    }

    if (uncRef.current) ctx.drawImage(uncRef.current, 0, 0)
    if (maskRef.current) ctx.drawImage(maskRef.current, 0, 0)
  }, [tick, activeRegionId, silRef, uncRef, maskRef])

  function lookupAtEvent(e) {
    const canvas = canvasRef.current
    const off = atlasCanvasRef.current
    if (!canvas || !off) return null
    const rect = canvas.getBoundingClientRect()
    if (!rect.width || !rect.height) return null
    const ix = Math.max(0, Math.min(canvas.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * canvas.width)))
    const iy = Math.max(0, Math.min(canvas.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * canvas.height)))
    const px = off.getContext('2d', { willReadFrequently: true }).getImageData(ix, iy, 1, 1).data
    const id = px[0] + (px[1] << 8)
    const name = id > 0 && atlasLabels ? atlasLabels[String(id)] || null : null
    return { id: id > 0 ? id : null, name, x: ix, y: iy }
  }

  return (
    <div className={isFullscreen ? 'brain-map-wrap brain-fs-wrap' : 'brain-map-wrap'}>
      <div className="brain-card-header">
        <span>2D Brain &amp; Uncertainty Map</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span className="mono" style={{ color: '#9ca3af', fontSize: 10 }}>
            {hoverInfo?.name || 'Hover or click a region'}
          </span>
          {onToggleFullscreen && (
            <button
              type="button"
              className="hud-btn"
              onClick={onToggleFullscreen}
              data-hint={isFullscreen ? 'Exit full screen' : 'Expand 2D Brain Map to full screen'}
            >
              {isFullscreen ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
            </button>
          )}
        </div>
      </div>
      <div className={isFullscreen ? 'brain-map-stage brain-fs-stage' : 'brain-map-stage'}>
        <canvas
          ref={canvasRef}
          className={isFullscreen ? 'brain-map-canvas brain-fs-canvas' : 'brain-map-canvas'}
          onMouseMove={(e) => setHoverInfo(lookupAtEvent(e))}
          onMouseLeave={() => setHoverInfo(null)}
          onClick={(e) => {
            const info = lookupAtEvent(e)
            if (info?.id && onSelectRegion) {
              onSelectRegion(activeRegionId === info.id ? null : info.id)
            }
          }}
        />
      </div>
    </div>
  )
}

/**
 * Interactive ranked list of Harvard-Oxford brain regions overlapping the tumor & uncertainty zone.
 */
export function RegionRiskList({ atlasRisk, activeRegionId, onSelectRegion }) {
  const rows = atlasRisk || []
  return (
    <div className="brain-map-wrap">
      <div className="brain-card-header">
        <span>Regions Overlap Summary</span>
        {activeRegionId && (
          <button
            type="button"
            className="link-btn"
            onClick={() => onSelectRegion(null)}
          >
            Clear highlight
          </button>
        )}
      </div>
      <div className="region-list">
        {rows.length === 0 ? (
          <div style={{ color: '#6b7280', fontSize: 11, padding: 8 }}>
            No overlapping regions on this slice.
          </div>
        ) : (
          rows.map((r) => {
            const selected = activeRegionId === r.id
            return (
              <button
                key={r.id}
                type="button"
                className={`region-row ${selected ? 'selected' : ''}`}
                onClick={() => onSelectRegion(selected ? null : r.id)}
              >
                <div className="region-row-top">
                  <span className="region-name">{r.region}</span>
                  <span className="mono" style={{ color: '#eab308' }}>
                    Unc {(r.mean_uncertainty * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="region-row-meta mono">
                  <span>Invaded: {r.region_pct}%</span>
                  <span>Tumor: {r.tumor_voxels} px</span>
                  <span>Uncertain: {r.uncertain_voxels} px</span>
                </div>
              </button>
            )
          })
        )}
      </div>
    </div>
  )
}

/**
 * Option 2: Rotatable 3D Glass-Brain with detected 3D tumor and uncertainty hotspots.
 */
export function GlassBrain3D({ glassBrain3d, isFullscreen = false, onToggleFullscreen }) {
  const containerRef = useRef(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el || !glassBrain3d) return

    const { brain_mesh, tumor_mesh, uncertainty } = glassBrain3d
    const traces = [
      {
        type: 'mesh3d',
        name: 'Brain Surface',
        x: brain_mesh.x,
        y: brain_mesh.y,
        z: brain_mesh.z,
        i: brain_mesh.i,
        j: brain_mesh.j,
        k: brain_mesh.k,
        color: '#94a3b8',
        opacity: 0.14,
        flatshading: false,
        lighting: { ambient: 0.65, diffuse: 0.7, specular: 0.25 },
        hoverinfo: 'skip',
      },
      {
        type: 'mesh3d',
        name: 'Tumor',
        x: tumor_mesh.x,
        y: tumor_mesh.y,
        z: tumor_mesh.z,
        i: tumor_mesh.i,
        j: tumor_mesh.j,
        k: tumor_mesh.k,
        color: '#3b82f6',
        opacity: 0.85,
        flatshading: false,
        lighting: { ambient: 0.55, diffuse: 0.85, specular: 0.45 },
      },
      {
        type: 'scatter3d',
        mode: 'markers',
        name: 'Uncertainty',
        x: uncertainty.x,
        y: uncertainty.y,
        z: uncertainty.z,
        marker: {
          size: 2.4,
          color: uncertainty.u,
          colorscale: [
            [0, '#eab308'],
            [1, '#ef4444'],
          ],
          cmin: 0.4,
          cmax: 1.0,
          opacity: 0.78,
        },
      },
    ]

    const layout = {
      paper_bgcolor: '#12151c',
      plot_bgcolor: '#12151c',
      margin: { l: 0, r: 0, t: 0, b: 0 },
      showlegend: true,
      legend: {
        orientation: 'h',
        x: 0.02,
        y: 0.98,
        font: { size: 9, color: '#9ca3af' },
        bgcolor: 'rgba(18, 21, 28, 0.7)',
      },
      scene: {
        bgcolor: '#0c0e12',
        xaxis: { visible: false },
        yaxis: { visible: false },
        zaxis: { visible: false },
        aspectmode: 'data',
      },
    }

    Plotly.react(el, traces, layout, { responsive: true, displayModeBar: false })
  }, [glassBrain3d])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(() => Plotly.Plots.resize(el))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  return (
    <div className={isFullscreen ? 'brain-map-wrap brain-fs-wrap' : 'brain-map-wrap'}>
      <div className="brain-card-header">
        <span>3D Glass-Brain &amp; Uncertainty</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span className="mono" style={{ color: '#6b7280', fontSize: 10 }}>
            Drag to rotate
          </span>
          {onToggleFullscreen && (
            <button
              type="button"
              className="hud-btn"
              onClick={onToggleFullscreen}
              data-hint={isFullscreen ? 'Exit full screen' : 'Expand 3D Glass-Brain to full screen'}
            >
              {isFullscreen ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
            </button>
          )}
        </div>
      </div>
      <div ref={containerRef} className={isFullscreen ? 'brain-3d-box brain-fs-3d' : 'brain-3d-box'} />
    </div>
  )
}
