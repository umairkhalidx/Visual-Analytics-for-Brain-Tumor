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
  selectedRegionIds = [],
  onToggleRegion,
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

    // Highlight all selected Harvard-Oxford regions directly on the brain map
    if (selectedRegionIds.length > 0 && atlasCanvasRef.current) {
      const selectedSet = new Set(selectedRegionIds)
      const off = atlasCanvasRef.current
      const idData = off.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h).data
      const hiImg = ctx.createImageData(w, h)
      const dst = hiImg.data
      for (let i = 0; i < idData.length; i += 4) {
        const id = idData[i] + (idData[i + 1] << 8)
        if (selectedSet.has(id)) {
          dst[i] = 59
          dst[i + 1] = 130
          dst[i + 2] = 246
          dst[i + 3] = 120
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
  }, [tick, selectedRegionIds, silRef, uncRef, maskRef])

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
        <span style={{ flexShrink: 0 }}>2D Brain &amp; Uncertainty Map</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
          {hoverInfo?.name && (
            <span
              className="mono"
              title={hoverInfo.name}
              style={{
                color: '#9ca3af',
                fontSize: 10,
                maxWidth: isFullscreen ? 360 : 155,
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              {hoverInfo.name}
            </span>
          )}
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
            if (info?.id && onToggleRegion) {
              onToggleRegion(info.id)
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
export function RegionRiskList({ atlasRisk, selectedRegionIds = [], onToggleRegion, onClearRegions }) {
  const rows = atlasRisk || []
  const selectedSet = new Set(selectedRegionIds)
  return (
    <div className="brain-map-wrap">
      <div className="brain-card-header">
        <span>Regions Overlap Summary</span>
        {selectedRegionIds.length > 0 && (
          <button
            type="button"
            className="link-btn"
            onClick={onClearRegions}
          >
            Clear ({selectedRegionIds.length})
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
            const selected = selectedSet.has(r.id)
            return (
              <button
                key={r.id}
                type="button"
                className={`region-row ${selected ? 'selected' : ''}`}
                onClick={() => onToggleRegion(r.id)}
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

const REGION_MESH_COLORS = ['#a855f7', '#ec4899', '#10b981', '#f97316', '#38bdf8']

/**
 * Option 2: Rotatable 3D Brain with nested WT/TC/ET tumor meshes,
 * multi-region Harvard-Oxford overlays, and tumor centroid/extent.
 */
export function GlassBrain3D({
  glassBrain3d,
  regionMeshes = [],
  atlasLabels = {},
  atlasRisk = [],
  selectedRegionIds = [],
  onToggleRegion,
  onClearRegions,
  isFullscreen = false,
  onToggleFullscreen,
}) {
  const containerRef = useRef(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el || !glassBrain3d) return

    const { brain_mesh, wt_mesh, tc_mesh, et_mesh } = glassBrain3d

    const traces = [
      {
        type: 'mesh3d',
        name: 'Brain',
        x: brain_mesh.x,
        y: brain_mesh.y,
        z: brain_mesh.z,
        i: brain_mesh.i,
        j: brain_mesh.j,
        k: brain_mesh.k,
        color: '#94a3b8',
        opacity: 0.11,
        flatshading: false,
        lighting: { ambient: 0.65, diffuse: 0.7, specular: 0.25 },
        hoverinfo: 'skip',
      },
      {
        type: 'mesh3d',
        name: 'WT (Edema)',
        x: wt_mesh.x,
        y: wt_mesh.y,
        z: wt_mesh.z,
        i: wt_mesh.i,
        j: wt_mesh.j,
        k: wt_mesh.k,
        color: '#06b6d4',
        opacity: 0.24,
        flatshading: false,
        lighting: { ambient: 0.55, diffuse: 0.8, specular: 0.35 },
      },
      {
        type: 'mesh3d',
        name: 'TC (Core)',
        x: tc_mesh.x,
        y: tc_mesh.y,
        z: tc_mesh.z,
        i: tc_mesh.i,
        j: tc_mesh.j,
        k: tc_mesh.k,
        color: '#f59e0b',
        opacity: 0.52,
        flatshading: false,
        lighting: { ambient: 0.55, diffuse: 0.85, specular: 0.45 },
      },
      {
        type: 'mesh3d',
        name: 'ET (Enh.)',
        x: et_mesh.x,
        y: et_mesh.y,
        z: et_mesh.z,
        i: et_mesh.i,
        j: et_mesh.j,
        k: et_mesh.k,
        color: '#eb2020',
        opacity: 0.92,
        flatshading: false,
        lighting: { ambient: 0.5, diffuse: 0.85, specular: 0.5 },
      },
    ]

    // Highlighted Harvard-Oxford brain region 3D meshes
    regionMeshes.forEach((rmData, idx) => {
      const rm = rmData?.mesh
      if (!rm?.x?.length) return
      traces.push({
        type: 'mesh3d',
        name: rmData.region_name,
        x: rm.x,
        y: rm.y,
        z: rm.z,
        i: rm.i,
        j: rm.j,
        k: rm.k,
        color: REGION_MESH_COLORS[idx % REGION_MESH_COLORS.length],
        opacity: 0.42,
        flatshading: false,
        lighting: { ambient: 0.6, diffuse: 0.8, specular: 0.3 },
      })
    })

    const layout = {
      paper_bgcolor: '#12151c',
      plot_bgcolor: '#12151c',
      margin: { l: 0, r: 0, t: 0, b: 0 },
      showlegend: false,
      scene: {
        bgcolor: '#0c0e12',
        xaxis: { visible: false },
        yaxis: { visible: false },
        zaxis: { visible: false },
        aspectmode: 'data',
      },
    }

    Plotly.react(el, traces, layout, { responsive: true, displayModeBar: false })
  }, [glassBrain3d, regionMeshes])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(() => Plotly.Plots.resize(el))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const extent = glassBrain3d?.extent_mm
  const availableOptions =
    atlasRisk.length > 0
      ? atlasRisk.map((r) => ({ id: r.id, name: r.region }))
      : Object.entries(atlasLabels).map(([id, name]) => ({ id: Number(id), name }))

  return (
    <div className={isFullscreen ? 'brain-map-wrap brain-fs-wrap' : 'brain-map-wrap'}>
      <div className="brain-card-header">
        <span>3D Brain &amp; Tumor View</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          {isFullscreen && onToggleRegion && (
            <>
              <select
                className="select-field"
                style={{ width: 'auto', padding: '2px 6px', fontSize: 11 }}
                value=""
                onChange={(e) => {
                  const id = Number(e.target.value)
                  if (id) onToggleRegion(id)
                }}
              >
                <option value="">+ Add / Toggle Brain Region...</option>
                {availableOptions.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {selectedRegionIds.includes(opt.id) ? '✓ ' : ''}
                    {opt.name}
                  </option>
                ))}
              </select>
              {selectedRegionIds.length > 0 && onClearRegions && (
                <button type="button" className="hud-btn" onClick={onClearRegions}>
                  Clear ({selectedRegionIds.length})
                </button>
              )}
            </>
          )}
          {extent && extent[0] > 0 && (
            <span className="mono" style={{ color: '#9ca3af', fontSize: 10 }}>
              {extent.join('×')} mm
            </span>
          )}
          {onToggleFullscreen && (
            <button
              type="button"
              className="hud-btn"
              onClick={onToggleFullscreen}
              data-hint={isFullscreen ? 'Exit full screen' : 'Expand 3D Brain & Tumor View to full screen'}
            >
              {isFullscreen ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
            </button>
          )}
        </div>
      </div>
      <div className="brain-3d-stage">
        {isFullscreen && (
          <div className="brain-3d-overlay-key">
            <span className="key-item">
              <span className="key-swatch" style={{ background: '#94a3b8' }} />
              Brain
            </span>
            <span className="key-item">
              <span className="key-swatch" style={{ background: '#06b6d4' }} />
              WT (Edema)
            </span>
            <span className="key-item">
              <span className="key-swatch" style={{ background: '#f59e0b' }} />
              TC (Core)
            </span>
            <span className="key-item">
              <span className="key-swatch" style={{ background: '#eb2020' }} />
              ET (Enh.)
            </span>
            {regionMeshes.map((rmData, idx) => (
              <span key={rmData.region_id} className="key-item">
                <span
                  className="key-swatch"
                  style={{ background: REGION_MESH_COLORS[idx % REGION_MESH_COLORS.length] }}
                />
                {rmData.region_name}
              </span>
            ))}
          </div>
        )}
        <div ref={containerRef} className={isFullscreen ? 'brain-3d-box brain-fs-3d' : 'brain-3d-box'} />
      </div>
    </div>
  )
}
