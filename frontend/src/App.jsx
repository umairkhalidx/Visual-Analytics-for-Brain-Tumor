import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Eraser,
  Grid2x2,
  Maximize2,
  Minus,
  MousePointer,
  Play,
  Plus,
  ZoomIn,
} from 'lucide-react'
import MriViewport from './components/MriViewport'
import {
  BrainSliceMap,
  GlassBrain3D,
  RegionRiskList,
} from './components/BrainViews'
import { AnatomicalRiskChart } from './components/VaCharts'

const MODALITY_META = [
  { key: 'flair', label: 'FLAIR', subtitle: 'Edema / WT' },
  { key: 't1ce', label: 'T1ce', subtitle: 'Enhancing' },
  { key: 't1', label: 'T1', subtitle: 'Structural' },
  { key: 't2', label: 'T2', subtitle: 'Fluid' },
]

const REGIONS = [
  { key: 'wt', label: 'WT' },
  { key: 'tc', label: 'TC' },
  { key: 'et', label: 'ET' },
]

const PLANES = ['axial', 'coronal', 'sagittal']

export default function App() {
  const [patients, setPatients] = useState([])
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedPatient, setSelectedPatient] = useState('')
  const [metadata, setMetadata] = useState(null)

  const [plane, setPlane] = useState('axial')
  const [sliceIndex, setSliceIndex] = useState(77)
  const [sliceData, setSliceData] = useState(null)

  const [layoutMode, setLayoutMode] = useState('quad')
  const [focusedModality, setFocusedModality] = useState('flair')
  const [viewZoom, setViewZoom] = useState(1)
  const [loupeZoom, setLoupeZoom] = useState(2)
  const [showCrosshair, setShowCrosshair] = useState(true)
  const [sharedCursor, setSharedCursor] = useState(null)

  const [contrast, setContrast] = useState(105)
  const [brightness, setBrightness] = useState(100)

  const [analysisData, setAnalysisData] = useState(null)
  const [refineData, setRefineData] = useState(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [refining, setRefining] = useState(false)

  const [region, setRegion] = useState('wt')
  const [guideModality, setGuideModality] = useState('flair')
  const [atlasType, setAtlasType] = useState('all')
  const [threshold, setThreshold] = useState(0.5)
  const [lam, setLam] = useState(0.5)
  const [delta, setDelta] = useState(0.5)

  const [editTool, setEditTool] = useState('inspect')
  const [fgSeeds, setFgSeeds] = useState([])
  const [bgSeeds, setBgSeeds] = useState([])

  const [showOverlays, setShowOverlays] = useState({
    atlas: false,
    mask: true,
    uncertainty: true,
    delta: true,
    gt: false,
  })
  const [atlasSlice, setAtlasSlice] = useState(null)
  const [selectedRegionIds, setSelectedRegionIds] = useState([])
  const [regionMeshCache, setRegionMeshCache] = useState({})
  const [showAnalytics, setShowAnalytics] = useState(false)
  const [fullscreenBrain, setFullscreenBrain] = useState(null) // null | '2d' | '3d'
  const [hint, setHint] = useState(null)
  const hintTimerRef = useRef(null)

  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    async function loadPatients(attempt = 0) {
      try {
        const res = await fetch('/api/patients')
        if (!res.ok) throw new Error(`Failed to fetch patients (${res.status})`)
        const data = await res.json()
        if (cancelled) return
        setError('')
        setPatients(data)
        if (data.length > 0) setSelectedPatient(data[0].id)
      } catch (err) {
        if (cancelled) return
        if (attempt < 6) {
          setTimeout(() => loadPatients(attempt + 1), 1500)
        } else {
          setError(err.message)
        }
      }
    }
    loadPatients()
    return () => {
      cancelled = true
    }
  }, [])

  const filteredPatients = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return patients
    return patients.filter((p) => p.id.toLowerCase().includes(q))
  }, [patients, searchQuery])

  function handlePatientChange(nextId) {
    setSelectedPatient(nextId)
    setAnalysisData(null)
    setRefineData(null)
    setSelectedRegionIds([])
    setFgSeeds([])
    setBgSeeds([])
  }

  useEffect(() => {
    if (!selectedPatient) return
    let cancelled = false

    async function loadMeta() {
      try {
        const res = await fetch(`/api/patients/${selectedPatient}/metadata`)
        if (!res.ok) throw new Error(`Metadata error (${res.status})`)
        const meta = await res.json()
        if (cancelled) return
        setError('')
        setMetadata(meta)
        setSliceIndex(meta.defaults[plane] ?? 77)
      } catch (err) {
        if (!cancelled) setError(err.message)
      }
    }
    loadMeta()
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPatient])

  function handlePlaneChange(nextPlane) {
    setPlane(nextPlane)
    setFgSeeds([])
    setBgSeeds([])
    if (metadata?.defaults?.[nextPlane] !== undefined) {
      setSliceIndex(metadata.defaults[nextPlane])
    }
  }

  useEffect(() => {
    if (!selectedPatient || !metadata) return
    let cancelled = false
    async function loadSlice() {
      try {
        const res = await fetch(
          `/api/patients/${selectedPatient}/slice?plane=${plane}&index=${sliceIndex}`
        )
        if (!res.ok) throw new Error(`Slice load error (${res.status})`)
        const data = await res.json()
        if (!cancelled) setSliceData(data)
      } catch (err) {
        if (!cancelled) setError(err.message)
      }
    }
    loadSlice()
  }, [selectedPatient, metadata, plane, sliceIndex])

  // Fetch Harvard-Oxford atlas overlay & lookup map for the active slice.
  useEffect(() => {
    if (!selectedPatient || !metadata) return
    let cancelled = false
    async function loadAtlas() {
      try {
        const res = await fetch(
          `/api/patients/${selectedPatient}/atlas?plane=${plane}&index=${sliceIndex}&atlas_type=${atlasType}`
        )
        if (!res.ok) return
        const data = await res.json()
        if (!cancelled) setAtlasSlice(data)
      } catch {
        // Non-fatal if atlas lookup fails
      }
    }
    loadAtlas()
    return () => {
      cancelled = true
    }
  }, [selectedPatient, metadata, plane, sliceIndex, atlasType])

  const runAnalysis = useCallback(
    async (targetRegion = region, targetPlane = plane, jumpToPeak = true) => {
      if (!selectedPatient) return
      setAnalyzing(true)
      setError('')
      try {
        const res = await fetch(
          `/api/patients/${selectedPatient}/analyze?region=${targetRegion}&plane=${targetPlane}&atlas_type=${atlasType}`
        )
        if (!res.ok) throw new Error(`Analysis error (${res.status})`)
        const data = await res.json()
        setAnalysisData(data)
        if (jumpToPeak && data.peak_uncertainty_slice !== undefined) {
          setSliceIndex(data.peak_uncertainty_slice)
        }
      } catch (err) {
        setError(err.message)
      } finally {
        setAnalyzing(false)
      }
    },
    [selectedPatient, region, plane, atlasType]
  )

  function toggleRegionId(id) {
    setSelectedRegionIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    )
  }

  useEffect(() => {
    if (!selectedPatient || selectedRegionIds.length === 0) return
    const missing = selectedRegionIds.filter((id) => !regionMeshCache[`${selectedPatient}:${atlasType}:${id}`])
    if (missing.length === 0) return

    let cancelled = false
    async function loadMissingMeshes() {
      const results = await Promise.all(
        missing.map(async (id) => {
          try {
            const res = await fetch(
              `/api/patients/${selectedPatient}/region_mesh?region_id=${id}&atlas_type=${atlasType}`
            )
            if (!res.ok) return null
            return [id, await res.json()]
          } catch {
            return null
          }
        })
      )
      if (cancelled) return
      setRegionMeshCache((prev) => {
        const next = { ...prev }
        for (const entry of results) {
          if (entry) {
            next[`${selectedPatient}:${atlasType}:${entry[0]}`] = entry[1]
          }
        }
        return next
      })
    }
    loadMissingMeshes()
    return () => {
      cancelled = true
    }
  }, [selectedRegionIds, selectedPatient, atlasType, regionMeshCache])

  const selectedRegionMeshes = useMemo(
    () =>
      selectedRegionIds
        .map((id) => regionMeshCache[`${selectedPatient}:${atlasType}:${id}`])
        .filter(Boolean),
    [selectedRegionIds, regionMeshCache, selectedPatient, atlasType]
  )

  const hasAnalysis = Boolean(analysisData)
  useEffect(() => {
    if (!hasAnalysis || !selectedPatient) return
    let cancelled = false
    async function refreshProfile() {
      try {
        const res = await fetch(
          `/api/patients/${selectedPatient}/analyze?region=${region}&plane=${plane}&atlas_type=${atlasType}`
        )
        if (!res.ok) return
        const data = await res.json()
        if (!cancelled) setAnalysisData(data)
      } catch {
        // Non-fatal refresh error
      }
    }
    refreshProfile()
    return () => {
      cancelled = true
    }
  }, [hasAnalysis, selectedPatient, region, plane, atlasType])

  useEffect(() => {
    if (!analysisData || !selectedPatient) return
    let cancelled = false
    const timer = setTimeout(async () => {
      setRefining(true)
      try {
        const res = await fetch(`/api/patients/${selectedPatient}/refine`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            plane,
            index: sliceIndex,
            region,
            guide_modality: guideModality,
            atlas_type: atlasType,
            threshold,
            lam,
            delta,
            fg_seeds: fgSeeds,
            bg_seeds: bgSeeds,
          }),
        })
        if (!res.ok) throw new Error(`Refine error (${res.status})`)
        const data = await res.json()
        if (!cancelled) setRefineData(data)
      } catch (err) {
        if (!cancelled) setError(err.message)
      } finally {
        if (!cancelled) setRefining(false)
      }
    }, 60)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [
    analysisData,
    selectedPatient,
    plane,
    sliceIndex,
    region,
    guideModality,
    atlasType,
    threshold,
    lam,
    delta,
    fgSeeds,
    bgSeeds,
  ])

  const maxIndex = metadata?.bounds?.[plane] ?? 154

  function stepSlice(deltaStep) {
    setFgSeeds([])
    setBgSeeds([])
    setSliceIndex((prev) => Math.max(0, Math.min(maxIndex, prev + deltaStep)))
  }

  useEffect(() => {
    function onKeyDown(e) {
      if (e.key === 'Escape' && fullscreenBrain) {
        setFullscreenBrain(null)
        return
      }
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return
      if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
        e.preventDefault()
        stepSlice(1)
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
        e.preventDefault()
        stepSlice(-1)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [maxIndex])

  function handleAddSeed(x, y, tool) {
    if (tool === 'fg') {
      setFgSeeds((prev) => [...prev, [x, y]])
    } else if (tool === 'bg') {
      setBgSeeds((prev) => [...prev, [x, y]])
    }
  }

  // function handleSelectSliceFromChart(targetSlice) {
  //   setFgSeeds([])
  //   setBgSeeds([])
  //   setSliceIndex(Math.max(0, Math.min(maxIndex, targetSlice)))
  // }

  const visibleModalities =
    layoutMode === 'single'
      ? MODALITY_META.filter((m) => m.key === focusedModality)
      : MODALITY_META

  function handleFocusToggle(modalityKey) {
    if (layoutMode === 'single' && focusedModality === modalityKey) {
      setLayoutMode('quad')
    } else {
      setFocusedModality(modalityKey)
      setLayoutMode('single')
    }
  }

  const metrics = refineData?.metrics

  function handleHintOver(e) {
    const target = e.target.closest('[data-hint]')
    if (!target) return
    const text = target.getAttribute('data-hint')
    if (!text) return
    clearTimeout(hintTimerRef.current)
    const rect = target.getBoundingClientRect()
    hintTimerRef.current = setTimeout(() => {
      const left = Math.max(120, Math.min(window.innerWidth - 120, rect.left + rect.width / 2))
      const top = rect.bottom + 2
      setHint({ text, left, top })
    }, 350)
  }

  function handleHintOut(e) {
    const from = e.target.closest('[data-hint]')
    const to = e.relatedTarget?.closest?.('[data-hint]')
    if (from && from !== to) {
      clearTimeout(hintTimerRef.current)
      setHint(null)
    }
  }

  return (
    <div className="app-shell" onMouseOver={handleHintOver} onMouseOut={handleHintOut}>
      {hint && (
        <div className="hover-hint" style={{ left: hint.left, top: hint.top }}>
          {hint.text}
        </div>
      )}
      {/* Slim PACS Workstation Header */}
      <header className="topbar">
        <div className="brand-group">
          <span className="brand-title">
            VAD for Uncertainty-Aware Brain Tumor Segmentation &amp; Boundary Refinement
          </span>
        </div>

        <div className="toolbar-controls">
          <div className="tool-group" role="group" aria-label="Annotation Tool">
            <button
              type="button"
              className={`tool-btn ${editTool === 'inspect' ? 'active' : ''}`}
              onClick={() => setEditTool('inspect')}
              data-hint="Inspect MRI slices and use the hover magnifier"
            >
              <MousePointer size={12} />
              Pointer
            </button>
            <button
              type="button"
              className={`tool-btn ${editTool === 'fg' ? 'active-fg' : ''}`}
              onClick={() => setEditTool('fg')}
              disabled={!analysisData}
              data-hint="Click on the MRI to place a Foreground (Tumor) correction seed"
            >
              <Plus size={12} />
              FG Seed
            </button>
            <button
              type="button"
              className={`tool-btn ${editTool === 'bg' ? 'active-bg' : ''}`}
              onClick={() => setEditTool('bg')}
              disabled={!analysisData}
              data-hint="Click on the MRI to place a Background (Healthy) correction seed"
            >
              <Minus size={12} />
              BG Seed
            </button>
            {(fgSeeds.length > 0 || bgSeeds.length > 0) && (
              <button
                type="button"
                className="tool-btn"
                onClick={() => {
                  setFgSeeds([])
                  setBgSeeds([])
                }}
                data-hint="Remove all placed correction seeds on this slice"
              >
                <Eraser size={12} />
                Clear ({fgSeeds.length + bgSeeds.length})
              </button>
            )}
          </div>

          <div className="tool-group" role="group" aria-label="Plane">
            {PLANES.map((p) => (
              <button
                key={p}
                type="button"
                className={`tool-btn ${plane === p ? 'active' : ''}`}
                onClick={() => handlePlaneChange(p)}
                data-hint={`Switch view to ${p} anatomical plane`}
              >
                {p.slice(0, 3).toUpperCase()}
              </button>
            ))}
          </div>

          <div className="tool-group" role="group" aria-label="Layout">
            <button
              type="button"
              className={`tool-btn ${layoutMode === 'quad' ? 'active' : ''}`}
              onClick={() => setLayoutMode('quad')}
              data-hint="Show all 4 MRI sequences (FLAIR, T1ce, T1, T2) together"
            >
              <Grid2x2 size={12} />
              2×2
            </button>
            <button
              type="button"
              className={`tool-btn ${layoutMode === 'single' ? 'active' : ''}`}
              onClick={() => setLayoutMode('single')}
              data-hint="Focus on a single MRI sequence"
            >
              <Maximize2 size={12} />
              1×1
            </button>
          </div>

          <div className="tool-group" role="group" aria-label="Viewport Zoom">
            <button
              type="button"
              className="tool-btn"
              onClick={() => setViewZoom((z) => Math.max(1, Number((z - 0.2).toFixed(1))))}
              disabled={viewZoom <= 1}
              data-hint="Zoom out MRI viewport by 20%"
            >
              <Minus size={11} />
            </button>
            <button
              type="button"
              className={`tool-btn ${viewZoom > 1 ? 'active' : ''}`}
              onClick={() => setViewZoom(1)}
              data-hint="Reset MRI viewport zoom to 100%"
            >
              <span className="mono">{Math.round(viewZoom * 100)}%</span>
            </button>
            <button
              type="button"
              className="tool-btn"
              onClick={() => setViewZoom((z) => Math.min(3, Number((z + 0.2).toFixed(1))))}
              disabled={viewZoom >= 3}
              data-hint="Zoom in MRI viewport by 20%"
            >
              <Plus size={11} />
            </button>
          </div>

          <div className="tool-group" role="group" aria-label="Magnifier">
            {[1, 2, 3].map((z) => (
              <button
                key={z}
                type="button"
                className={`tool-btn ${loupeZoom === z ? 'active' : ''}`}
                onClick={() => setLoupeZoom(z)}
                data-hint={z === 1 ? 'Disable cursor hover magnifier' : `Enable ${z}× cursor hover magnifier lens`}
              >
                <ZoomIn size={11} />
                {z === 1 ? '1×' : `${z}×`}
              </button>
            ))}
          </div>

          <button
            type="button"
            className={`flat-btn ${showCrosshair ? 'active' : ''}`}
            onClick={() => setShowCrosshair((v) => !v)}
            data-hint="Toggle synchronized cursor crosshair across all MRI views"
          >
            <Crosshair size={12} />
          </button>
        </div>
      </header>

      <div className="workspace">
        {/* Flat Clinical Inspector */}
        <aside className="sidebar">
          <section className="inspector-section">
            <div className="section-header">
              <span>Study Selection</span>
              <span className="mono">{filteredPatients.length}</span>
            </div>

            <input
              type="text"
              className="input-field"
              placeholder="Filter case ID..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />

            <select
              className="select-field mono"
              value={selectedPatient}
              onChange={(e) => handlePatientChange(e.target.value)}
            >
              {filteredPatients.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.id} [{p.split === 'Training' ? 'Train+GT' : 'Val'}]
                </option>
              ))}
            </select>

            {metadata && (
              <div className="kv-table mono">
                <span className="kv-key">Volume</span>
                <span className="kv-val">{metadata.shape.join('×')}</span>
                <span className="kv-key">Spacing</span>
                <span className="kv-val">{metadata.spacing.join('×')} mm</span>
                <span className="kv-key">Ground Truth</span>
                <span className="kv-val">{metadata.has_gt ? 'Available' : 'None'}</span>
              </div>
            )}

            <button
              type="button"
              className="action-btn"
              disabled={!selectedPatient || analyzing}
              onClick={() => {
                if (analysisData?.peak_uncertainty_slice !== undefined) {
                  setFgSeeds([])
                  setBgSeeds([])
                  setSliceIndex(analysisData.peak_uncertainty_slice)
                } else {
                  runAnalysis(region, plane, false)
                }
              }}
            >
              <Play size={11} />
              {analyzing
                ? 'Running 3D Inference...'
                : analysisData
                  ? 'Jump to Peak Uncertainty'
                  : 'Run AI Detection'}
            </button>
          </section>

          <section className="inspector-section">
            <div className="section-header">
              <span>Regions</span>
              <button
                type="button"
                role="switch"
                aria-checked={showOverlays.atlas}
                className={`toggle-switch ${showOverlays.atlas ? 'on' : ''}`}
                data-hint="Toggle Harvard-Oxford brain region parcellation overlay"
                onClick={() =>
                  setShowOverlays((prev) => ({ ...prev, atlas: !prev.atlas }))
                }
              >
                <span className="toggle-thumb" />
              </button>
            </div>
            {showOverlays.atlas && (
              <div className="slider-label">
                <span>Region Set</span>
                <select
                  className="select-field"
                  style={{ width: 'auto', padding: '3px 8px' }}
                  value={atlasType}
                  onChange={(e) => setAtlasType(e.target.value)}
                >
                  <option value="all">All (Cortical + Subcortical)</option>
                  <option value="cortical">Cortical</option>
                  <option value="subcortical">Subcortical</option>
                </select>
              </div>
            )}
          </section>

          {analysisData && (
            <section className="inspector-section">
              <div className="section-header">
                <span>Geodesic Refinement</span>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => {
                    setThreshold(0.5)
                    setLam(0.5)
                    setDelta(0.5)
                    setFgSeeds([])
                    setBgSeeds([])
                  }}
                >
                  Reset
                </button>
              </div>

              <div className="tool-group" style={{ width: '100%' }}>
                {REGIONS.map((r) => (
                  <button
                    key={r.key}
                    type="button"
                    className={`tool-btn ${region === r.key ? 'active' : ''}`}
                    style={{ flex: 1, justifyContent: 'center' }}
                    onClick={() => setRegion(r.key)}
                    data-hint={
                      r.key === 'wt'
                        ? 'Whole Tumor (edema + core + enhancing)'
                        : r.key === 'tc'
                          ? 'Tumor Core (necrosis + enhancing)'
                          : 'Enhancing Tumor rim'
                    }
                  >
                    {r.label}
                  </button>
                ))}
              </div>

              <div className="slider-label">
                <span>Guide Sequence</span>
                <select
                  className="select-field"
                  style={{ width: 'auto', padding: '2px 6px' }}
                  value={guideModality}
                  onChange={(e) => setGuideModality(e.target.value)}
                >
                  {MODALITY_META.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              {[
                {
                  label: 'Prob. Threshold',
                  value: threshold,
                  min: 0.15,
                  max: 0.85,
                  step: 0.05,
                  setter: setThreshold,
                  hint: 'Minimum probability required to classify a voxel as tumor',
                },
                {
                  label: 'Gradient Weight (λ)',
                  value: lam,
                  min: 0,
                  max: 1,
                  step: 0.05,
                  setter: setLam,
                  hint: 'Controls how strongly the boundary snaps to MRI intensity edges',
                },
                {
                  label: 'SiNG Margin (δ)',
                  value: delta,
                  min: 0,
                  max: 0.9,
                  step: 0.05,
                  setter: setDelta,
                  hint: 'Margin separating foreground and background in the geodesic map',
                },
              ].map((param) => (
                <div key={param.label} className="stepper-row">
                  <span data-hint={param.hint}>{param.label}</span>
                  <div className="tool-group">
                    <button
                      type="button"
                      className="tool-btn"
                      disabled={param.value <= param.min}
                      data-hint={`Decrease ${param.label} by ${param.step}`}
                      onClick={() =>
                        param.setter((v) =>
                          Math.max(param.min, Number((v - param.step).toFixed(2)))
                        )
                      }
                    >
                      <Minus size={11} />
                    </button>
                    <span className="stepper-val mono">{param.value.toFixed(2)}</span>
                    <button
                      type="button"
                      className="tool-btn"
                      disabled={param.value >= param.max}
                      data-hint={`Increase ${param.label} by ${param.step}`}
                      onClick={() =>
                        param.setter((v) =>
                          Math.min(param.max, Number((v + param.step).toFixed(2)))
                        )
                      }
                    >
                      <Plus size={11} />
                    </button>
                  </div>
                </div>
              ))}

              <div className="section-header" style={{ marginTop: 2 }}>
                <span>Overlays</span>
              </div>
              <div className="overlay-grid">
                {[
                  { key: 'mask', label: 'Mask / Edge', hint: 'Show segmented tumor mask and outer boundary' },
                  { key: 'uncertainty', label: 'Uncertainty', hint: 'Show boundary uncertainty heatmap' },
                  { key: 'delta', label: 'Delta (±)', hint: 'Show voxels added (green) or removed (red) vs baseline' },
                  { key: 'gt', label: 'GT Edge', disabled: !metadata?.has_gt, hint: 'Show ground truth contour (Training cases only)' },
                ].map((ov) => (
                  <button
                    key={ov.key}
                    type="button"
                    disabled={ov.disabled}
                    className={`flat-btn ${showOverlays[ov.key] ? 'active' : ''}`}
                    style={{ justifyContent: 'center' }}
                    data-hint={ov.hint}
                    onClick={() =>
                      setShowOverlays((prev) => ({ ...prev, [ov.key]: !prev[ov.key] }))
                    }
                  >
                    {ov.label}
                  </button>
                ))}
              </div>
            </section>
          )}

          {metrics && (
            <section className="inspector-section">
              <div className="section-header">
                <span>Quantitative Delta</span>
                <span className="mono">{refining ? 'Computing...' : 'Synced'}</span>
              </div>
              <div className="kv-table mono">
                <span className="kv-key">Area (Base → Ref)</span>
                <span className="kv-val">
                  {metrics.baseline_area_cm2} → {metrics.refined_area_cm2} cm²
                </span>
                <span className="kv-key">Voxel Delta</span>
                <span className="kv-val">
                  <span style={{ color: '#22c55e' }}>+{metrics.added_voxels}</span> /{' '}
                  <span style={{ color: '#ef4444' }}>-{metrics.removed_voxels}</span>
                </span>
                {metrics.has_gt && metrics.baseline_metrics && (
                  <>
                    <span className="kv-key">Dice (Base → Ref)</span>
                    <span className="kv-val">
                      {metrics.baseline_metrics.dice}% → {metrics.refined_metrics.dice}%
                    </span>
                    <span className="kv-key">HD95 (mm)</span>
                    <span className="kv-val">
                      {metrics.baseline_metrics.hd95 ?? '—'} → {metrics.refined_metrics.hd95 ?? '—'}
                    </span>
                  </>
                )}
              </div>
            </section>
          )}

          <section className="inspector-section">
            <div className="section-header">
              <span>Window / Level</span>
              <button
                type="button"
                className="link-btn"
                onClick={() => {
                  setContrast(105)
                  setBrightness(100)
                }}
              >
                Reset
              </button>
            </div>
            <div className="slider-row">
              <div className="slider-label">
                <span>Window (Contrast)</span>
                <span className="mono">{contrast}%</span>
              </div>
              <input
                type="range"
                min={50}
                max={220}
                value={contrast}
                onChange={(e) => setContrast(Number(e.target.value))}
              />
            </div>
            <div className="slider-row">
              <div className="slider-label">
                <span>Level (Brightness)</span>
                <span className="mono">{brightness}%</span>
              </div>
              <input
                type="range"
                min={50}
                max={180}
                value={brightness}
                onChange={(e) => setBrightness(Number(e.target.value))}
              />
            </div>
          </section>
        </aside>

        {/* Main Viewport & Analytics Stage */}
        <main className="viewer-stage">
          {error && <div className="error-banner">{error}</div>}

          <div className={`mri-grid ${layoutMode}`}>
            {visibleModalities.map((mod) => (
              <MriViewport
                key={mod.key}
                modality={mod.key}
                label={mod.label}
                subtitle={mod.subtitle}
                imageSrc={sliceData?.slices?.[mod.key]}
                overlays={refineData?.overlays || atlasSlice}
                showOverlays={showOverlays}
                fgSeeds={fgSeeds}
                bgSeeds={bgSeeds}
                editTool={editTool}
                onAddSeed={handleAddSeed}
                atlasLabels={analysisData?.atlas_labels || atlasSlice?.atlas_labels}
                width={sliceData?.width}
                height={sliceData?.height}
                sliceIndex={sliceIndex}
                maxIndex={maxIndex}
                contrast={contrast}
                brightness={brightness}
                viewZoom={viewZoom}
                loupeZoom={loupeZoom}
                showCrosshair={showCrosshair}
                sharedCursor={sharedCursor}
                onCursorMove={setSharedCursor}
                onWheelSlice={stepSlice}
                onFocusSelect={handleFocusToggle}
                isFocused={layoutMode === 'single'}
              />
            ))}
          </div>

          <div className="scrubber-bar">
            <button
              type="button"
              className="flat-btn"
              onClick={() => stepSlice(-1)}
              data-hint="Previous slice (Down / Left Arrow)"
            >
              <ChevronLeft size={13} />
            </button>

            <input
              type="range"
              className="scrubber-slider"
              min={0}
              max={maxIndex}
              value={sliceIndex}
              onChange={(e) => {
                setFgSeeds([])
                setBgSeeds([])
                setSliceIndex(Number(e.target.value))
              }}
            />

            <button
              type="button"
              className="flat-btn"
              onClick={() => stepSlice(1)}
              data-hint="Next slice (Up / Right Arrow)"
            >
              <ChevronRight size={13} />
            </button>

            <span className="mono" style={{ fontSize: 11, color: '#9ca3af' }}>
              {plane.toUpperCase()} {sliceIndex}/{maxIndex}
            </span>

            {sharedCursor?.regionName && (
              <span className="atlas-readout">{sharedCursor.regionName}</span>
            )}
          </div>

          {analysisData && (
            <section className="analytics-section" aria-label="Analytical Views">
              <div className="analytics-header">
                <span>Brain Maps &amp; Overlap Analytics</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={showAnalytics}
                  className={`toggle-switch ${showAnalytics ? 'on' : ''}`}
                  data-hint="Toggle brain maps and overlap analytics section"
                  onClick={() => setShowAnalytics((v) => !v)}
                >
                  <span className="toggle-thumb" />
                </button>
              </div>
              {showAnalytics && (
                <div className="va-dock">
                  <div className="va-chart-card">
                    <BrainSliceMap
                      overlays={refineData?.overlays}
                      atlasLabels={analysisData?.atlas_labels}
                      selectedRegionIds={selectedRegionIds}
                      onToggleRegion={toggleRegionId}
                      onToggleFullscreen={() => setFullscreenBrain('2d')}
                    />
                  </div>
                  <div className="va-chart-card">
                    <RegionRiskList
                      atlasRisk={refineData?.atlas_risk}
                      selectedRegionIds={selectedRegionIds}
                      onToggleRegion={toggleRegionId}
                      onClearRegions={() => setSelectedRegionIds([])}
                    />
                  </div>
                  <div className="va-chart-card">
                    <GlassBrain3D
                      glassBrain3d={analysisData?.glass_brain_3d}
                      regionMeshes={selectedRegionMeshes}
                      atlasLabels={analysisData?.atlas_labels}
                      atlasRisk={refineData?.atlas_risk}
                      selectedRegionIds={selectedRegionIds}
                      onToggleRegion={toggleRegionId}
                      onClearRegions={() => setSelectedRegionIds([])}
                      onToggleFullscreen={() => setFullscreenBrain('3d')}
                    />
                  </div>
                  <div className="va-chart-card" style={{ gridColumn: '1 / -1', minHeight: 345 }}>
                    <AnatomicalRiskChart atlasRisk={refineData?.atlas_risk} />
                  </div>
                </div>
              )}
            </section>
          )}
        </main>
      </div>

      {fullscreenBrain && analysisData && (
        <div className="brain-fs-overlay">
          {fullscreenBrain === '2d' ? (
            <BrainSliceMap
              overlays={refineData?.overlays}
              atlasLabels={analysisData?.atlas_labels}
              selectedRegionIds={selectedRegionIds}
              onToggleRegion={toggleRegionId}
              isFullscreen
              onToggleFullscreen={() => setFullscreenBrain(null)}
            />
          ) : (
            <GlassBrain3D
              glassBrain3d={analysisData?.glass_brain_3d}
              regionMeshes={selectedRegionMeshes}
              atlasLabels={analysisData?.atlas_labels}
              atlasRisk={refineData?.atlas_risk}
              selectedRegionIds={selectedRegionIds}
              onToggleRegion={toggleRegionId}
              onClearRegions={() => setSelectedRegionIds([])}
              isFullscreen
              onToggleFullscreen={() => setFullscreenBrain(null)}
            />
          )}
        </div>
      )}
    </div>
  )
}
