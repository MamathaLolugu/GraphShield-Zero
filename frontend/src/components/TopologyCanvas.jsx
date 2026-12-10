import { useEffect, useMemo, useRef, useState } from 'react'
import { ZoomIn, ZoomOut, RotateCcw } from 'lucide-react'

const WIDTH = 820
const HEIGHT = 480

function getNodeColors(node, isSelected, isHovered, saliency, inferenceIsUnknown, inferenceVerdict) {
  if (isSelected) {
    return { fill: '#00d4ff', stroke: '#ffffff', glow: '#00d4ff' }
  }
  if (isHovered) {
    return { fill: '#38bdf8', stroke: '#e0f2fe', glow: '#38bdf8' }
  }
  if (inferenceVerdict) {
    const isBenignVerdict = !inferenceIsUnknown && (inferenceVerdict.toLowerCase().includes('benign') || inferenceVerdict.toLowerCase().includes('normal'))
    if (inferenceIsUnknown && (node.status === 'unknown' || (saliency !== undefined && saliency >= 0.35))) {
      return { fill: '#a855f7', stroke: '#d8b4fe', glow: '#a855f7' }
    }
    if (!inferenceIsUnknown && !isBenignVerdict && (node.status === 'suspicious' || (saliency !== undefined && saliency >= 0.35))) {
      return { fill: '#ff4040', stroke: '#fca5a5', glow: '#ff4040' }
    }
    if (isBenignVerdict) {
      return node.status === 'hub'
        ? { fill: '#38bdf8', stroke: '#7dd3fc', glow: '#00d4ff' }
        : { fill: '#10b981', stroke: '#6ee7b7', glow: '#10b981' }
    }
  }
  if (node.status === 'unknown') {
    return { fill: '#a855f7', stroke: '#d8b4fe', glow: '#a855f7' }
  }
  if (node.status === 'suspicious' || (saliency !== undefined && saliency >= 0.65)) {
    return { fill: '#ff4040', stroke: '#fca5a5', glow: '#ff4040' }
  }
  if (node.status === 'hub') {
    return { fill: '#38bdf8', stroke: '#7dd3fc', glow: '#00d4ff' }
  }
  return { fill: '#10b981', stroke: '#6ee7b7', glow: '#10b981' }
}

function getEdgeStroke(edge, isSelected) {
  if (isSelected) return '#00d4ff'
  if (edge.category === 'zero_day') return '#a855f7'
  if (edge.category === 'attack') return '#ff4040'
  return '#64748b'
}

/**
 * Compute deterministic, clean initial positions for Force / Radial / Focus Hub modes,
 * then refine Force mode with lightweight spring-repulsion iterations.
 */
function computeLayout(nodes, edges, mode) {
  const n = nodes.length
  if (n === 0) return {}
  const cx = WIDTH / 2
  const cy = HEIGHT / 2
  const pos = {}

  if (mode === 'radial') {
    const sorted = [...nodes].sort((a, b) => b.degree - a.degree)
    sorted.forEach((node, idx) => {
      if (idx === 0) {
        pos[node.id] = { x: cx, y: cy }
      } else {
        const ring = idx <= Math.min(10, Math.floor(n / 3)) ? 115 : 195
        const ringIdx = idx <= Math.min(10, Math.floor(n / 3)) ? idx - 1 : idx - Math.min(10, Math.floor(n / 3)) - 1
        const ringTotal = idx <= Math.min(10, Math.floor(n / 3))
          ? Math.min(10, Math.floor(n / 3))
          : Math.max(1, n - Math.min(10, Math.floor(n / 3)) - 1)
        const angle = (ringIdx / ringTotal) * Math.PI * 2
        pos[node.id] = {
          x: cx + Math.cos(angle) * ring,
          y: cy + Math.sin(angle) * ring * 0.85,
        }
      }
    })
    return pos
  }

  if (mode === 'focus') {
    const hub = [...nodes].sort((a, b) => b.degree - a.degree)[0]
    const neighbors = new Set()
    edges.forEach(e => {
      if (e.source === hub.id) neighbors.add(e.target)
      if (e.target === hub.id) neighbors.add(e.source)
    })
    pos[hub.id] = { x: cx, y: cy }
    const ring1 = nodes.filter(nd => nd.id !== hub.id && neighbors.has(nd.id))
    const ring2 = nodes.filter(nd => nd.id !== hub.id && !neighbors.has(nd.id))
    ring1.forEach((nd, i) => {
      const a = (i / Math.max(ring1.length, 1)) * Math.PI * 2
      pos[nd.id] = { x: cx + Math.cos(a) * 120, y: cy + Math.sin(a) * 100 }
    })
    ring2.forEach((nd, i) => {
      const a = (i / Math.max(ring2.length, 1)) * Math.PI * 2 + 0.3
      pos[nd.id] = { x: cx + Math.cos(a) * 215, y: cy + Math.sin(a) * 180 }
    })
    return pos
  }

  // Force-directed layout (deterministic seed on golden angle + 70 fast spring iterations)
  const sorted = [...nodes].sort((a, b) => b.degree - a.degree)
  sorted.forEach((nd, i) => {
    const angle = i * 2.39996
    const r = i === 0 ? 15 : 35 + Math.sqrt(i) * 28
    pos[nd.id] = {
      x: cx + Math.cos(angle) * r,
      y: cy + Math.sin(angle) * r * 0.85,
    }
  })

  const disp = {}
  const k = Math.sqrt((WIDTH * HEIGHT) / Math.max(n, 4)) * 0.45
  for (let iter = 0; iter < 70; iter++) {
    nodes.forEach(u => { disp[u.id] = { x: 0, y: 0 } })
    // Repulsion
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const u = nodes[i].id
        const v = nodes[j].id
        const dx = pos[u].x - pos[v].x
        const dy = pos[u].y - pos[v].y
        const dist = Math.max(12, Math.hypot(dx, dy))
        const force = (k * k) / dist
        const fx = (dx / dist) * force
        const fy = (dy / dist) * force
        disp[u].x += fx
        disp[u].y += fy
        disp[v].x -= fx
        disp[v].y -= fy
      }
    }
    // Attraction along edges
    edges.forEach(e => {
      if (!pos[e.source] || !pos[e.target] || e.source === e.target) return
      const dx = pos[e.source].x - pos[e.target].x
      const dy = pos[e.source].y - pos[e.target].y
      const dist = Math.max(12, Math.hypot(dx, dy))
      const force = (dist * dist) / (k * 1.45)
      const fx = (dx / dist) * force
      const fy = (dy / dist) * force
      disp[e.source].x -= fx
      disp[e.source].y -= fy
      disp[e.target].x += fx
      disp[e.target].y += fy
    })
    // Gravity toward center + clamp
    const temp = Math.max(2, 16 * (1 - iter / 70))
    nodes.forEach(nd => {
      const id = nd.id
      disp[id].x += (cx - pos[id].x) * 0.08
      disp[id].y += (cy - pos[id].y) * 0.08
      const dLen = Math.max(1, Math.hypot(disp[id].x, disp[id].y))
      pos[id].x = Math.min(WIDTH - 45, Math.max(45, pos[id].x + (disp[id].x / dLen) * Math.min(dLen, temp)))
      pos[id].y = Math.min(HEIGHT - 45, Math.max(45, pos[id].y + (disp[id].y / dLen) * Math.min(dLen, temp)))
    })
  }
  return pos
}

export default function TopologyCanvas({
  windowData,
  selectedNodeId,
  selectedEdgeId,
  onSelectNode,
  onSelectEdge,
  nodeSaliency,
  inferenceVerdict,
  inferenceIsUnknown,
}) {
  const svgRef = useRef(null)
  const [layoutMode, setLayoutMode] = useState('force')
  const [positions, setPositions] = useState({})
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [hoveredNode, setHoveredNode] = useState(null)
  const [dragState, setDragState] = useState(null) // { type: 'pan'|'node', nodeId?, startX, startY, origX, origY }

  const nodes = windowData?.nodes || []
  const edges = windowData?.edges || []

  // Recompute positions when window or layout mode changes
  useEffect(() => {
    setPositions(computeLayout(nodes, edges, layoutMode))
  }, [windowData?.window_id, windowData?.graph_index, layoutMode])

  const maxFlow = useMemo(
    () => Math.max(1, ...edges.map(e => e.flow_count || 1)),
    [edges]
  )

  function toSvgCoords(clientX, clientY) {
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect) return { x: 0, y: 0 }
    return {
      x: ((clientX - rect.left) / rect.width) * WIDTH,
      y: ((clientY - rect.top) / rect.height) * HEIGHT,
    }
  }

  function handleCanvasMouseDown(e) {
    if (e.target.dataset?.role === 'bg') {
      const pt = toSvgCoords(e.clientX, e.clientY)
      setDragState({
        type: 'pan',
        startX: pt.x,
        startY: pt.y,
        origX: pan.x,
        origY: pan.y,
      })
    }
  }

  function handleNodeMouseDown(e, node) {
    e.stopPropagation()
    const pt = toSvgCoords(e.clientX, e.clientY)
    const cur = positions[node.id] || { x: WIDTH / 2, y: HEIGHT / 2 }
    setDragState({
      type: 'node',
      nodeId: node.id,
      startX: pt.x,
      startY: pt.y,
      origX: cur.x,
      origY: cur.y,
      moved: false,
    })
  }

  function handleMouseMove(e) {
    if (!dragState) return
    const pt = toSvgCoords(e.clientX, e.clientY)
    const dx = pt.x - dragState.startX
    const dy = pt.y - dragState.startY
    if (dragState.type === 'pan') {
      setPan({ x: dragState.origX + dx, y: dragState.origY + dy })
    } else if (dragState.type === 'node') {
      const moved = dragState.moved || Math.hypot(dx, dy) > 2
      setDragState(prev => (prev ? { ...prev, moved } : null))
      setPositions(prev => ({
        ...prev,
        [dragState.nodeId]: {
          x: dragState.origX + dx / zoom,
          y: dragState.origY + dy / zoom,
        },
      }))
    }
  }

  function handleMouseUp(e) {
    if (dragState?.type === 'node' && !dragState.moved) {
      const node = nodes.find(n => n.id === dragState.nodeId)
      if (node) onSelectNode(node)
    }
    setDragState(null)
  }

  function handleWheel(e) {
    e.preventDefault()
    const factor = e.deltaY < 0 ? 1.12 : 0.89
    setZoom(z => Math.min(3.2, Math.max(0.45, +(z * factor).toFixed(2))))
  }

  function resetView() {
    setZoom(1)
    setPan({ x: 0, y: 0 })
    setPositions(computeLayout(nodes, edges, layoutMode))
  }

  const effectiveSaliency = (idx) => {
    if (!nodeSaliency || idx >= nodeSaliency.length) return undefined
    return nodeSaliency[idx]
  }

  return (
    <div className="gs-card p-0 overflow-hidden flex flex-col h-full min-h-[520px] bg-[#040b1c] border-navy-700">
      {/* Top canvas control bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-navy-700/80 bg-navy-900/70">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
          <span className="text-xs font-mono font-semibold text-gray-200 tracking-wide">
            COMMUNICATION TOPOLOGY — {windowData?.window_id || 'W1'}
          </span>
          <span className="text-[11px] font-mono text-gray-500">
            | {nodes.length} NODES / {windowData?.telemetry?.raw_edges || 0} EDGES ({edges.length} LINKS)
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {['force', 'radial', 'focus'].map(mode => (
            <button
              key={mode}
              onClick={() => setLayoutMode(mode)}
              className={`px-2 py-1 text-[10px] font-mono uppercase rounded border transition ${
                layoutMode === mode
                  ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                  : 'bg-navy-800 text-gray-400 border-navy-700 hover:text-white'
              }`}
            >
              {mode === 'focus' ? 'FOCUS HUB' : mode}
            </button>
          ))}
          <div className="h-4 w-px bg-navy-700 mx-1" />
          <button
            onClick={() => setZoom(z => Math.min(3.2, +(z + 0.2).toFixed(2)))}
            title="Zoom In"
            className="p-1 rounded bg-navy-800 border border-navy-700 text-gray-300 hover:text-white"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setZoom(z => Math.max(0.45, +(z - 0.2).toFixed(2)))}
            title="Zoom Out"
            className="p-1 rounded bg-navy-800 border border-navy-700 text-gray-300 hover:text-white"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={resetView}
            className="px-2 py-1 rounded bg-navy-800 border border-navy-700 text-[10px] font-mono text-gray-300 hover:text-white flex items-center gap-1"
          >
            <RotateCcw className="w-3 h-3" /> RESET
          </button>
        </div>
      </div>

      {/* Interactive SVG Topology */}
      <div className="relative flex-1 select-none overflow-hidden">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full h-full cursor-grab active:cursor-grabbing"
          onMouseDown={handleCanvasMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onWheel={handleWheel}
        >
          <defs>
            <pattern id="cyber-grid" width="28" height="28" patternUnits="userSpaceOnUse">
              <path d="M 28 0 L 0 0 0 28" fill="none" stroke="#0e2042" strokeWidth="0.7" />
            </pattern>
            <marker id="arrow-benign" viewBox="0 0 10 10" refX="15" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#64748b" />
            </marker>
            <marker id="arrow-attack" viewBox="0 0 10 10" refX="15" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#ff4040" />
            </marker>
            <marker id="arrow-zeroday" viewBox="0 0 10 10" refX="15" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#a855f7" />
            </marker>
            <marker id="arrow-selected" viewBox="0 0 10 10" refX="15" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#00d4ff" />
            </marker>
          </defs>

          <rect width={WIDTH} height={HEIGHT} fill="url(#cyber-grid)" data-role="bg" />

          <g transform={`translate(${pan.x}, ${pan.y}) translate(${WIDTH / 2}, ${HEIGHT / 2}) scale(${zoom}) translate(${-WIDTH / 2}, ${-HEIGHT / 2})`}>
            {/* Edges */}
            {edges.map(edge => {
              const s = positions[edge.source]
              const t = positions[edge.target]
              if (!s || !t) return null
              const isSel = selectedEdgeId === edge.id
              const stroke = getEdgeStroke(edge, isSel)
              const width = isSel ? 2.6 : 0.8 + (edge.flow_count / maxFlow) * 2.0
              const markerId = isSel
                ? 'url(#arrow-selected)'
                : edge.category === 'zero_day'
                  ? 'url(#arrow-zeroday)'
                  : edge.category === 'attack'
                    ? 'url(#arrow-attack)'
                    : 'url(#arrow-benign)'

              // Self-loop rendering
              if (edge.source === edge.target) {
                return (
                  <circle
                    key={edge.id}
                    cx={s.x + 12}
                    cy={s.y - 12}
                    r={11}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={width}
                    strokeOpacity={isSel ? 1 : 0.45}
                    className="cursor-pointer"
                    onClick={ev => { ev.stopPropagation(); onSelectEdge(edge) }}
                  />
                )
              }

              return (
                <g key={edge.id} className="cursor-pointer" onClick={ev => { ev.stopPropagation(); onSelectEdge(edge) }}>
                  {/* Invisible wider hit area for easy edge clicking */}
                  <line x1={s.x} y1={s.y} x2={t.x} y2={t.y} stroke="transparent" strokeWidth={10} />
                  <line
                    x1={s.x}
                    y1={s.y}
                    x2={t.x}
                    y2={t.y}
                    stroke={stroke}
                    strokeWidth={width}
                    strokeOpacity={isSel ? 0.98 : 0.48}
                    markerEnd={markerId}
                  />
                </g>
              )
            })}

            {/* Nodes */}
            {nodes.map(node => {
              const p = positions[node.id]
              if (!p) return null
              const isSel = selectedNodeId === node.id
              const isHov = hoveredNode === node.id
              const sal = effectiveSaliency(node.id)
              const colors = getNodeColors(node, isSel, isHov, sal, inferenceIsUnknown, inferenceVerdict)
              const radius = Math.min(14, Math.max(5.5, 5 + Math.sqrt(node.degree || 1) * 1.1))
              const showLabel = isSel || isHov || node.is_new || node.degree >= 12 || nodes.length <= 16

              return (
                <g
                  key={node.id}
                  transform={`translate(${p.x}, ${p.y})`}
                  className="cursor-pointer"
                  onMouseDown={e => handleNodeMouseDown(e, node)}
                  onMouseEnter={() => setHoveredNode(node.id)}
                  onMouseLeave={() => setHoveredNode(null)}
                >
                  {/* Temporal newly-appeared dashed halo */}
                  {node.is_new && (
                    <circle
                      r={radius + 5}
                      fill="none"
                      stroke="#fbbf24"
                      strokeWidth={1.3}
                      strokeDasharray="3 2"
                    />
                  )}
                  {/* Model saliency / selected halo */}
                  {(isSel || (sal !== undefined && sal >= 0.65)) && (
                    <circle
                      r={radius + 3.5}
                      fill={colors.glow}
                      fillOpacity={0.2}
                      stroke={colors.glow}
                      strokeWidth={1}
                    />
                  )}
                  <circle
                    r={radius}
                    fill={colors.fill}
                    stroke={colors.stroke}
                    strokeWidth={isSel ? 2 : 1.1}
                  />
                  {showLabel && (
                    <text
                      y={-radius - 5}
                      textAnchor="middle"
                      className="text-[9px] font-mono fill-gray-200 pointer-events-none"
                      style={{ textShadow: '0 1px 3px #020818' }}
                    >
                      {node.label}{node.is_new ? ' [NEW]' : ''}
                    </text>
                  )}
                </g>
              )
            })}
          </g>
        </svg>

        {/* Top-left hint + zoom pill */}
        <div className="absolute top-3 left-3 flex items-center gap-2 pointer-events-none">
          <span className="px-2 py-0.5 rounded bg-navy-900/85 border border-navy-700 text-[10px] font-mono text-gray-400">
            ZOOM {(zoom * 100).toFixed(0)}% · DRAG NODE / PAN / SCROLL
          </span>
          {inferenceVerdict && (
            <span className="px-2 py-0.5 rounded bg-cyan-950/90 border border-cyan-700/50 text-[10px] font-mono text-cyan-300">
              MODEL SALIENCY ACTIVE: {inferenceVerdict}
            </span>
          )}
        </div>

        {/* Bottom-right Legend matching reference screenshot */}
        <div className="absolute bottom-3 right-3 bg-navy-950/90 border border-navy-700 rounded-lg px-3 py-2 text-[10px] font-mono space-y-1">
          <div className="flex items-center gap-2 text-cyan-300">
            <span className="w-2.5 h-2.5 rounded-full bg-[#00d4ff] inline-block" /> Selected / Hovered Node
          </div>
          <div className="flex items-center gap-2 text-emerald-300">
            <span className="w-2.5 h-2.5 rounded-full bg-[#10b981] inline-block" /> Benign Host Cluster
          </div>
          <div className="flex items-center gap-2 text-sky-300">
            <span className="w-2.5 h-2.5 rounded-full bg-[#38bdf8] inline-block" /> Central Hub / Relay
          </div>
          <div className="flex items-center gap-2 text-red-400">
            <span className="w-2.5 h-2.5 rounded-full bg-[#ff4040] inline-block" /> Malicious / High Saliency
          </div>
          <div className="flex items-center gap-2 text-purple-400">
            <span className="w-2.5 h-2.5 rounded-full bg-[#a855f7] inline-block" /> Unknown / Zero-Day Suspect
          </div>
          <div className="flex items-center gap-2 text-amber-300">
            <span className="w-2.5 h-2.5 rounded-full border border-dashed border-amber-400 inline-block" /> New Node in Window
          </div>
        </div>
      </div>
    </div>
  )
}
