import { useEffect, useRef, useState } from 'react'

function useDecodedImage(src, onLoaded) {
  const ref = useRef(null)
  useEffect(() => {
    if (!src) {
      ref.current = null
      onLoaded?.()
      return
    }
    const img = new Image()
    img.onload = () => {
      ref.current = img
      onLoaded?.()
    }
    img.src = src
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src])
  return ref
}

/**
 * DICOM/PACS-style MRI viewport with overlays, corner HUD annotations,
 * synchronized crosshair, 60fps hover magnifier, and seed placement.
 */
export default function MriViewport({
  modality,
  label,
  subtitle,
  imageSrc,
  overlays,
  showOverlays,
  fgSeeds,
  bgSeeds,
  editTool,
  onAddSeed,
  atlasLabels,
  width,
  height,
  sliceIndex,
  maxIndex,
  contrast,
  brightness,
  viewZoom = 1,
  loupeZoom,
  showCrosshair,
  sharedCursor,
  onCursorMove,
  onWheelSlice,
  onFocusSelect,
  isFocused,
}) {
  const viewportRef = useRef(null)
  const canvasRef = useRef(null)
  const atlasCanvasRef = useRef(null)
  const onWheelSliceRef = useRef(onWheelSlice)
  const [renderTick, setRenderTick] = useState(0)
  const [localHover, setLocalHover] = useState(false)
  const [pixelIntensity, setPixelIntensity] = useState(null)

  useEffect(() => {
    onWheelSliceRef.current = onWheelSlice
  }, [onWheelSlice])

  const bump = () => setRenderTick((t) => t + 1)

  const baseImgRef = useDecodedImage(imageSrc, bump)
  const atlasImgRef = useDecodedImage(showOverlays?.atlas ? overlays?.atlas : null, bump)
  const maskImgRef = useDecodedImage(showOverlays?.mask ? overlays?.mask : null, bump)
  const uncImgRef = useDecodedImage(showOverlays?.uncertainty ? overlays?.uncertainty : null, bump)
  const deltaImgRef = useDecodedImage(showOverlays?.delta ? overlays?.delta : null, bump)
  const gtImgRef = useDecodedImage(showOverlays?.gt ? overlays?.gt : null, bump)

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
    }
    img.src = src
  }, [overlays?.atlas_id_map])

  function compositeLayers(ctx, w, h, srcRect = null, dstRect = null) {
    const baseImg = baseImgRef.current
    if (!baseImg) return

    const sx = srcRect ? srcRect.x : 0
    const sy = srcRect ? srcRect.y : 0
    const sw = srcRect ? srcRect.w : w
    const sh = srcRect ? srcRect.h : h
    const dx = dstRect ? dstRect.x : 0
    const dy = dstRect ? dstRect.y : 0
    const dw = dstRect ? dstRect.w : w
    const dh = dstRect ? dstRect.h : h

    ctx.save()
    ctx.filter = `contrast(${contrast}%) brightness(${brightness}%)`
    ctx.drawImage(baseImg, sx, sy, sw, sh, dx, dy, dw, dh)
    ctx.restore()

    const layerRefs = [atlasImgRef, maskImgRef, uncImgRef, deltaImgRef, gtImgRef]
    for (const lRef of layerRefs) {
      if (lRef.current) {
        ctx.drawImage(lRef.current, sx, sy, sw, sh, dx, dy, dw, dh)
      }
    }
  }

  function drawScene() {
    const canvas = canvasRef.current
    const baseImg = baseImgRef.current
    if (!canvas || !baseImg) return

    const w = width || baseImg.width
    const h = height || baseImg.height
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }

    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.clearRect(0, 0, w, h)
    compositeLayers(ctx, w, h)

    const drawSeeds = (seeds, color, symbol) => {
      if (!seeds || seeds.length === 0) return
      ctx.save()
      for (const [sx, sy] of seeds) {
        ctx.beginPath()
        ctx.arc(sx, sy, 3.5, 0, Math.PI * 2)
        ctx.fillStyle = color
        ctx.fill()
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 1
        ctx.stroke()

        ctx.fillStyle = '#ffffff'
        ctx.font = 'bold 8px sans-serif'
        ctx.textAlign = 'center'
        ctx.textBaseline = 'middle'
        ctx.fillText(symbol, sx, sy + 0.5)
      }
      ctx.restore()
    }
    drawSeeds(fgSeeds, '#22c55e', '+')
    drawSeeds(bgSeeds, '#ef4444', '-')

    if (showCrosshair && sharedCursor) {
      const cx = Math.round(sharedCursor.x)
      const cy = Math.round(sharedCursor.y)
      if (cx >= 0 && cx < w && cy >= 0 && cy < h) {
        ctx.save()
        ctx.strokeStyle = 'rgba(59, 130, 246, 0.55)'
        ctx.lineWidth = 1
        ctx.setLineDash([3, 3])
        ctx.beginPath()
        ctx.moveTo(cx + 0.5, 0)
        ctx.lineTo(cx + 0.5, h)
        ctx.moveTo(0, cy + 0.5)
        ctx.lineTo(w, cy + 0.5)
        ctx.stroke()
        ctx.restore()
      }
    }

    if (loupeZoom > 1 && localHover && sharedCursor) {
      const cx = sharedCursor.x
      const cy = sharedCursor.y
      const loupeRadius = Math.max(36, Math.min(w, h) * 0.19)
      const srcRadius = loupeRadius / loupeZoom

      const lx = Math.max(loupeRadius + 4, Math.min(w - loupeRadius - 4, cx))
      const ly = Math.max(loupeRadius + 4, Math.min(h - loupeRadius - 4, cy))

      ctx.save()
      ctx.beginPath()
      ctx.arc(lx, ly, loupeRadius, 0, Math.PI * 2)
      ctx.clip()

      ctx.fillStyle = '#000000'
      ctx.fillRect(lx - loupeRadius, ly - loupeRadius, loupeRadius * 2, loupeRadius * 2)

      ctx.imageSmoothingEnabled = false
      compositeLayers(
        ctx,
        w,
        h,
        { x: cx - srcRadius, y: cy - srcRadius, w: srcRadius * 2, h: srcRadius * 2 },
        { x: lx - loupeRadius, y: ly - loupeRadius, w: loupeRadius * 2, h: loupeRadius * 2 }
      )

      ctx.strokeStyle = 'rgba(147, 197, 253, 0.9)'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(lx - 5, ly)
      ctx.lineTo(lx + 5, ly)
      ctx.moveTo(lx, ly - 5)
      ctx.lineTo(lx, ly + 5)
      ctx.stroke()
      ctx.restore()

      ctx.save()
      ctx.beginPath()
      ctx.arc(lx, ly, loupeRadius, 0, Math.PI * 2)
      ctx.strokeStyle = 'rgba(147, 197, 253, 0.85)'
      ctx.lineWidth = 1.25
      ctx.stroke()
      ctx.restore()
    }
  }

  useEffect(() => {
    drawScene()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    renderTick,
    contrast,
    brightness,
    loupeZoom,
    showCrosshair,
    sharedCursor,
    localHover,
    fgSeeds,
    bgSeeds,
  ])

  function getCanvasCoords(e) {
    const canvas = canvasRef.current
    if (!canvas) return null
    const rect = canvas.getBoundingClientRect()
    if (rect.width === 0 || rect.height === 0) return null
    const x = Math.max(0, Math.min(canvas.width - 1, ((e.clientX - rect.left) / rect.width) * canvas.width))
    const y = Math.max(0, Math.min(canvas.height - 1, ((e.clientY - rect.top) / rect.height) * canvas.height))
    return { x, y, canvas }
  }

  function lookupAtlasRegion(ix, iy) {
    const off = atlasCanvasRef.current
    if (!off || !atlasLabels) return null
    const ctx = off.getContext('2d', { willReadFrequently: true })
    const data = ctx.getImageData(ix, iy, 1, 1).data
    const id = data[0] + (data[1] << 8)
    if (id <= 0) return null
    return atlasLabels[String(id)] || null
  }

  function handlePointerMove(e) {
    const coords = getCanvasCoords(e)
    if (!coords) return
    const { x, y, canvas } = coords
    const ix = Math.floor(x)
    const iy = Math.floor(y)
    const px = canvas.getContext('2d', { willReadFrequently: true }).getImageData(ix, iy, 1, 1).data[0]
    const regionName = lookupAtlasRegion(ix, iy)
    setPixelIntensity(px)
    setLocalHover(true)
    onCursorMove({ x, y, modality, regionName })
  }

  function handlePointerLeave() {
    setLocalHover(false)
    setPixelIntensity(null)
    onCursorMove(null)
  }

  function handleClick(e) {
    if (!editTool || editTool === 'inspect' || !onAddSeed) return
    const coords = getCanvasCoords(e)
    if (!coords) return
    onAddSeed(Math.round(coords.x), Math.round(coords.y), editTool)
  }

  useEffect(() => {
    const el = viewportRef.current
    if (!el) return
    const handleNativeWheel = (e) => {
      e.preventDefault()
      onWheelSliceRef.current?.(e.deltaY > 0 ? 1 : -1)
    }
    el.addEventListener('wheel', handleNativeWheel, { passive: false })
    return () => el.removeEventListener('wheel', handleNativeWheel)
  }, [])

  return (
    <div
      ref={viewportRef}
      className="viewport-card"
      style={{ cursor: editTool && editTool !== 'inspect' ? 'cell' : 'crosshair' }}
    >
      <canvas
        ref={canvasRef}
        className="viewport-canvas"
        style={{
          transform: viewZoom > 1 ? `scale(${viewZoom})` : undefined,
          transformOrigin: 'center center',
        }}
        onMouseMove={handlePointerMove}
        onMouseLeave={handlePointerLeave}
        onClick={handleClick}
      />

      {/* DICOM-style Top-Left Sequence Annotation */}
      <div className="hud-tl">
        <span className="hud-mod">{label}</span>
        <span className="hud-sub">{subtitle}</span>
      </div>

      {/* Top-Right Focus Toggle */}
      <div className="hud-tr">
        {onFocusSelect && (
          <button
            type="button"
            className="hud-btn"
            onClick={() => onFocusSelect(modality)}
          >
            {isFocused ? '2×2' : '1×1'}
          </button>
        )}
      </div>

      {/* Bottom-Left Slice, Pixel & Atlas Readout */}
      <div className="hud-bl mono">
        Im {sliceIndex}/{maxIndex} · W:{contrast} L:{brightness}
        {localHover && sharedCursor && pixelIntensity !== null
          ? ` · (${Math.floor(sharedCursor.x)},${Math.floor(sharedCursor.y)}) Val:${pixelIntensity}`
          : ''}
        {localHover && sharedCursor?.regionName ? ` · ${sharedCursor.regionName}` : ''}
      </div>
    </div>
  )
}
