import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

const CLINICAL_LAYOUT = {
  paper_bgcolor: '#12151c',
  plot_bgcolor: '#0c0e12',
  font: { color: '#9ca3af', size: 10, family: '-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif' },
  margin: { l: 40, r: 12, t: 26, b: 28 },
  xaxis: { gridcolor: '#1f2430', zerolinecolor: '#2d3545' },
  yaxis: { gridcolor: '#1f2430', zerolinecolor: '#2d3545' },
}

const PLOT_CONFIG = {
  responsive: true,
  displayModeBar: false,
}

export function SliceUncertaintyChart({ profile, currentSlice, onSelectSlice }) {
  const containerRef = useRef(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el || !profile || profile.length === 0) return

    const slices = profile.map((d) => d.slice)
    const ambiguous = profile.map((d) => d.ambiguous_voxels)
    const tumor = profile.map((d) => d.tumor_voxels)

    const traces = [
      {
        x: slices,
        y: tumor,
        name: 'Tumor',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#60a5fa', width: 1.25 },
        fill: 'tozeroy',
        fillcolor: 'rgba(96, 165, 250, 0.08)',
      },
      {
        x: slices,
        y: ambiguous,
        name: 'Uncertain Band',
        type: 'scatter',
        mode: 'lines',
        line: { color: '#eab308', width: 1.5 },
      },
    ]

    const layout = {
      ...CLINICAL_LAYOUT,
      title: { text: 'Slice Uncertainty Profile', font: { size: 11, color: '#d1d5db' }, x: 0.02, xanchor: 'left' },
      legend: { orientation: 'h', y: 1.15, x: 1, xanchor: 'right', font: { size: 9 } },
      xaxis: { ...CLINICAL_LAYOUT.xaxis, title: { text: 'Slice', font: { size: 9 } } },
      yaxis: { ...CLINICAL_LAYOUT.yaxis, title: { text: 'Voxels', font: { size: 9 } } },
      shapes: [
        {
          type: 'line',
          x0: currentSlice,
          x1: currentSlice,
          y0: 0,
          y1: 1,
          yref: 'paper',
          line: { color: '#ef4444', width: 1.25, dash: 'dot' },
        },
      ],
    }

    Plotly.react(el, traces, layout, PLOT_CONFIG)

    const handleClick = (evt) => {
      if (evt?.points?.[0]?.x !== undefined) {
        onSelectSlice(Math.round(evt.points[0].x))
      }
    }
    el.on('plotly_click', handleClick)
    return () => {
      el.removeAllListeners?.('plotly_click')
    }
  }, [profile, currentSlice, onSelectSlice])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(() => Plotly.Plots.resize(el))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  return <div ref={containerRef} className="plotly-box" />
}

export function AnatomicalRiskChart({ atlasRisk }) {
  const containerRef = useRef(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const rows = atlasRisk || []
    const labels = rows.map((r) =>
      r.region.length > 22 ? `${r.region.slice(0, 20)}…` : r.region
    )

    const traces = [
      {
        x: labels,
        y: rows.map((r) => r.tumor_voxels),
        name: 'Tumor',
        type: 'bar',
        marker: { color: '#3b82f6' },
      },
      {
        x: labels,
        y: rows.map((r) => r.uncertain_voxels),
        name: 'Uncertain',
        type: 'bar',
        marker: { color: '#eab308' },
      },
    ]

    const layout = {
      ...CLINICAL_LAYOUT,
      barmode: 'group',
      margin: { l: 48, r: 14, t: 28, b: 78 },
      title: { text: 'Overlapping Regions and Uncertainty', font: { size: 11, color: '#d1d5db' }, x: 0.01, xanchor: 'left' },
      legend: { orientation: 'h', y: 1.15, x: 1, xanchor: 'right', font: { size: 9 } },
      xaxis: { ...CLINICAL_LAYOUT.xaxis, tickangle: -25, automargin: true },
      yaxis: { ...CLINICAL_LAYOUT.yaxis, title: { text: 'Voxels', font: { size: 9 } } },
    }

    Plotly.react(el, traces, layout, PLOT_CONFIG)
  }, [atlasRisk])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(() => Plotly.Plots.resize(el))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  return <div ref={containerRef} className="plotly-box" />
}
