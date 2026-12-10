import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  Network, Play, Download, Upload, Activity, Cpu, ShieldAlert,
  ChevronLeft, ChevronRight, Layers, GitCommitHorizontal, Sparkles, Lightbulb
} from 'lucide-react'
import {
  getGraphSequences,
  getGraphSequence,
  analyzeGraphSequence,
  uploadGraphCsv,
} from '../api/client'
import TopologyCanvas from '../components/TopologyCanvas.jsx'

const PIPELINE_STEPS = [
  { id: 1, title: 'TRAFFIC GRAPH',       sub: 'M1 Construction' },
  { id: 2, title: 'SPATIAL ANALYSIS',    sub: 'M2 EC-GAT' },
  { id: 3, title: 'TEMPORAL ANALYSIS',   sub: 'M4 Transformer' },
  { id: 4, title: 'DECISION FUSION',     sub: 'M5 Gate' },
  { id: 5, title: 'THREAT CLASSIFY',     sub: 'M6 Classifier' },
  { id: 6, title: 'NOVELTY DETECTION',   sub: 'M7 Open-Set' },
  { id: 7, title: 'EXPLAINABILITY',      sub: 'M8 Attribution' },
]

export default function GraphTopologyPage() {
  const [searchParams] = useSearchParams()
  const initialSeqParam = searchParams.get('seq') || ''
  const fileInputRef = useRef(null)

  const [dataset, setDataset] = useState(() => initialSeqParam.split(':')[0] || 'cic')
  const [sequences, setSequences] = useState([])
  const [selectedKey, setSelectedKey] = useState(initialSeqParam)
  const [seqData, setSeqData] = useState(null)
  const [activeWinIdx, setActiveWinIdx] = useState(0)
  const [selectedNode, setSelectedNode] = useState(null)
  const [selectedEdge, setSelectedEdge] = useState(null)
  const [analysis, setAnalysis] = useState(null)
  const [loadingSeq, setLoadingSeq] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState(null)
  const skipNextFetchRef = useRef(false)

  // Load curated real sequences when dataset switches
  useEffect(() => {
    let active = true
    setLoadingSeq(true)
    setError(null)
    setSequences([])
    setSelectedKey('')
    setSeqData(null)
    setAnalysis(null)
    setSelectedNode(null)
    setSelectedEdge(null)
    getGraphSequences(dataset)
      .then(res => {
        if (!active) return
        const list = res.data?.sequences || []
        setSequences(list)
        if (list.length > 0) {
          const hasRequested = initialSeqParam && list.some(s => s.sequence_key === initialSeqParam)
          if (hasRequested) {
            setSelectedKey(initialSeqParam)
          } else {
            setSelectedKey(list[0].sequence_key)
          }
        }
      })
      .catch(e => {
        if (!active) return
        setError(e.response?.data?.detail || 'Failed to load graph sequences')
      })
      .finally(() => {
        if (active) setLoadingSeq(false)
      })
    return () => { active = false }
  }, [dataset])

  // Load 8-window sequence topology when sequence selection changes
  useEffect(() => {
    if (!selectedKey) return
    if (skipNextFetchRef.current) {
      skipNextFetchRef.current = false
      return
    }
    const [ds, split, idxStr] = selectedKey.split(':')
    const idx = parseInt(idxStr, 10)
    if (!ds || !split || Number.isNaN(idx)) return

    setLoadingSeq(true)
    setError(null)
    setAnalysis(null)
    setSelectedNode(null)
    setSelectedEdge(null)
    setActiveWinIdx(0)
    setPlaying(false)

    getGraphSequence(ds, split, idx, 8)
      .then(async res => {
        setSeqData(res.data)
        const wins = res.data?.windows || []
        if (wins.length > 0) {
          setActiveWinIdx(wins.length - 1)
        }
        // Auto-analyze uploaded sequences immediately so the user gets graph + verdict + 4-line explanation
        if (split === 'uploaded') {
          setAnalyzing(true)
          try {
            const aRes = await analyzeGraphSequence({
              dataset: ds,
              split,
              start_idx: idx,
              seq_len: res.data.seq_len,
              log_alert: false,
            })
            setAnalysis(aRes.data)
          } catch {}
          setAnalyzing(false)
        }
      })
      .catch(e => {
        setError(e.response?.data?.detail || 'Failed to load sequence topology')
      })
      .finally(() => setLoadingSeq(false))
  }, [selectedKey])

  // Temporal playback across windows W1..W8
  useEffect(() => {
    if (!playing || !seqData?.windows?.length) return
    const timer = setInterval(() => {
      setActiveWinIdx(prev => (prev + 1) % seqData.windows.length)
    }, 1500)
    return () => clearInterval(timer)
  }, [playing, seqData])

  const windows = seqData?.windows || []
  const currentWin = windows[activeWinIdx] || null

  // Switch selected window safely and clear stale node/edge selection
  function selectWindow(idx) {
    setActiveWinIdx(idx)
    setSelectedNode(null)
    setSelectedEdge(null)
  }

  // Execute real SSTG-OSXAI + OpenSetDetector inference
  async function handleAnalyzeSequence() {
    if (!seqData) return
    setAnalyzing(true)
    setError(null)
    try {
      const res = await analyzeGraphSequence({
        dataset: seqData.dataset,
        split: seqData.split,
        start_idx: seqData.start_idx,
        seq_len: seqData.seq_len,
        log_alert: true,
      })
      setAnalysis(res.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Model inference failed')
    } finally {
      setAnalyzing(false)
    }
  }

  // Export real topology + inference trace as JSON
  function handleExportJson() {
    if (!seqData) return
    const payload = {
      exported_at: new Date().toISOString(),
      sequence: seqData,
      model_analysis: analysis,
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `graphshield_${seqData.dataset}_${seqData.split}_seq${seqData.start_idx}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  // Upload any traffic CSV directly into the Graph Workstation
  async function handleCsvUpload(e) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return

    setUploading(true)
    setError(null)
    setSelectedNode(null)
    setSelectedEdge(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await uploadGraphCsv(fd, dataset)
      const { sequence_key, sequence, analysis: autoAnalysis } = res.data
      const seqListRes = await getGraphSequences(dataset)
      setSequences(seqListRes.data?.sequences || [])
      skipNextFetchRef.current = true
      setSelectedKey(sequence_key)
      setSeqData(sequence)
      setActiveWinIdx(Math.max(0, (sequence.windows?.length || 1) - 1))
      setAnalysis(autoAnalysis)
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'CSV upload failed')
    } finally {
      setUploading(false)
    }
  }

  const maxWinEdges = Math.max(1, ...windows.map(w => w.telemetry?.raw_edges || 1))
  const isFinalWindow = activeWinIdx === windows.length - 1

  return (
    <div className="p-4 lg:p-5 space-y-4 bg-navy-950 min-h-full">
      {/* ── Top Control Header ── */}
      <div className="gs-card py-4 px-5 border-navy-700 bg-navy-900/90">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-[10px] font-mono text-cyan-400 tracking-widest uppercase">
              GRAPHSHIELD-ZERO // MODULE M1–M8 FORENSIC TOPOLOGY WORKSTATION
            </div>
            <h1 className="text-lg font-bold text-white flex items-center gap-2 mt-0.5">
              <Network className="w-5 h-5 text-cyan-400" />
              Traffic Intelligence — Dynamic Graph Topology Explorer
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Dataset switcher */}
            <div className="flex rounded-lg overflow-hidden border border-navy-700 bg-navy-950">
              {['cic', 'unsw'].map(ds => (
                <button
                  key={ds}
                  onClick={() => setDataset(ds)}
                  className={`px-3 py-1.5 text-xs font-mono font-semibold transition ${
                    dataset === ds
                      ? 'bg-cyan-600 text-white'
                      : 'text-gray-400 hover:text-white'
                  }`}
                >
                  {ds === 'cic' ? 'CIC-IDS2017' : 'UNSW-NB15'}
                </button>
              ))}
            </div>

            {/* Sequence selector */}
            <select
              value={selectedKey}
              onChange={e => setSelectedKey(e.target.value)}
              className="gs-input w-64 text-xs font-mono py-1.5"
              disabled={loadingSeq || sequences.length === 0}
            >
              {sequences.map(s => (
                <option key={s.sequence_key} value={s.sequence_key}>
                  {s.title}
                </option>
              ))}
            </select>

            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              onChange={handleCsvUpload}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="btn-secondary flex items-center gap-1.5 font-mono text-xs py-2 border-cyan-700/60 text-cyan-300 hover:text-white"
            >
              <Upload className="w-3.5 h-3.5" />
              {uploading ? 'BUILDING GRAPH …' : 'UPLOAD CSV'}
            </button>

            <button
              onClick={handleAnalyzeSequence}
              disabled={analyzing || !seqData}
              className="btn-primary flex items-center gap-1.5 font-mono text-xs py-2"
            >
              <Play className="w-3.5 h-3.5" />
              {analyzing ? 'ANALYZING …' : 'ANALYZE SEQUENCE'}
            </button>

            <button
              onClick={handleExportJson}
              disabled={!seqData}
              className="btn-secondary flex items-center gap-1.5 font-mono text-xs py-2"
            >
              <Download className="w-3.5 h-3.5" />
              EXPORT GRAPH JSON
            </button>
          </div>
        </div>

        {/* Status pills row */}
        {seqData && (
          <div className="flex flex-wrap items-center justify-between gap-2 mt-3 pt-3 border-t border-navy-800 text-[11px] font-mono">
            <div className="flex flex-wrap items-center gap-2">
              <span className="badge-blue">SEQ #{seqData.start_idx} LOADED</span>
              <span className="px-2 py-0.5 rounded bg-navy-800 border border-navy-700 text-gray-300">
                {seqData.seq_len} CONSECUTIVE WINDOWS
              </span>
              <span className="px-2 py-0.5 rounded bg-navy-800 border border-navy-700 text-cyan-300">
                TOTAL NODES: {seqData.total_nodes}
              </span>
              <span className="px-2 py-0.5 rounded bg-navy-800 border border-navy-700 text-purple-300">
                TOTAL EDGES: {seqData.total_edges.toLocaleString()}
              </span>
            </div>
            <div className="text-gray-400">
              Source: <span className="text-gray-300">{seqData.source_file}</span>
              {' | '}Ground Truth:{' '}
              <span className={
                seqData.ground_truth.toLowerCase().includes('benign') || seqData.ground_truth.toLowerCase().includes('normal')
                  ? 'text-emerald-400 font-bold'
                  : seqData.ground_truth.toLowerCase().includes('zero-day') || seqData.ground_truth.toLowerCase().includes('unseen')
                    ? 'text-purple-400 font-bold'
                    : 'text-red-400 font-bold'
              }>
                {seqData.ground_truth.toUpperCase()}
              </span>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="gs-card py-3 border-red-700/60 bg-red-950/30 text-xs text-red-300 font-mono">
          ⚠ {error}
        </div>
      )}

      {/* ── Temporal Sequence Slices (W1..W8) ── */}
      <div className="gs-card py-3 px-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <div className="flex items-center gap-2 text-xs font-mono text-gray-300">
            <Layers className="w-3.5 h-3.5 text-cyan-400" />
            <span>TEMPORAL SEQUENCE SLICES (T={windows.length})</span>
            <span className="text-gray-500">// CLICK ANY WINDOW TO INSPECT TOPOLOGY EVOLUTION</span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              onClick={() => selectWindow((activeWinIdx - 1 + windows.length) % Math.max(windows.length, 1))}
              disabled={windows.length === 0}
              className="p-1 rounded bg-navy-800 border border-navy-700 text-gray-300 hover:text-white"
              title="Previous Window"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setPlaying(p => !p)}
              disabled={windows.length === 0}
              className={`px-2 py-1 rounded border text-[10px] font-mono ${
                playing
                  ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                  : 'bg-navy-800 text-gray-400 border-navy-700 hover:text-white'
              }`}
            >
              {playing ? '❚❚ PAUSE' : '▶ STEP PLAY'}
            </button>
            <button
              onClick={() => selectWindow((activeWinIdx + 1) % Math.max(windows.length, 1))}
              disabled={windows.length === 0}
              className="p-1 rounded bg-navy-800 border border-navy-700 text-gray-300 hover:text-white"
              title="Next Window"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
          {windows.map((w, idx) => {
            const isActive = idx === activeWinIdx
            const pct = Math.max(8, Math.round((w.telemetry.raw_edges / maxWinEdges) * 100))
            const attn = analysis?.temporal_window_weights?.[idx]
            return (
              <button
                key={w.window_id}
                onClick={() => selectWindow(idx)}
                className={`text-left p-2.5 rounded-lg border transition ${
                  isActive
                    ? 'bg-cyan-950/50 border-cyan-400 shadow-[0_0_12px_#00d4ff33]'
                    : 'bg-navy-950/80 border-navy-800 hover:border-navy-600'
                }`}
              >
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className={isActive ? 'text-cyan-300 font-bold' : 'text-gray-300 font-semibold'}>
                    {w.window_id}
                  </span>
                  <span className="text-[10px] text-gray-500">#{w.graph_index}</span>
                </div>
                <div className="mt-1 text-[10px] font-mono text-gray-400">
                  Nodes: <span className="text-white">{w.telemetry.num_nodes}</span>
                </div>
                <div className="text-[10px] font-mono text-gray-400">
                  Edges: <span className="text-white">{w.telemetry.raw_edges}</span>
                </div>
                <div className="flex items-center justify-between text-[9px] font-mono mt-1">
                  {w.telemetry.new_nodes_count > 0 ? (
                    <span className="text-amber-400">+{w.telemetry.new_nodes_count} new</span>
                  ) : (
                    <span className="text-gray-600">stable</span>
                  )}
                  {attn !== undefined && (
                    <span className="text-purple-400">t={(attn * 100).toFixed(0)}%</span>
                  )}
                </div>
                <div className="w-full h-1 bg-navy-800 rounded-full mt-1.5 overflow-hidden">
                  <div
                    className={`h-full ${isActive ? 'bg-cyan-400' : 'bg-cyan-700'}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </button>
            )
          })}
        </div>
      </div>

      {/* ── Main 3-Column Workstation (Left Inspector | Center Graph | Right Telemetry & Inference) ── */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* LEFT PANEL: Node Features + Edge Attributes */}
        <div className="xl:col-span-3 space-y-4">
          {/* Node Features */}
          <div className="gs-card p-4">
            <div className="flex items-center justify-between border-b border-navy-800 pb-2 mb-3">
              <span className="text-xs font-mono font-bold text-gray-200">NODE FEATURES</span>
              <span className="text-[10px] font-mono text-gray-500">
                {seqData?.node_feature_dim || 78} DIMS
              </span>
            </div>

            {selectedNode ? (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-mono font-bold text-cyan-300">{selectedNode.label}</span>
                  <div className="flex items-center gap-1">
                    {selectedNode.is_new && <span className="badge-amber">NEW</span>}
                    <span className={
                      selectedNode.status === 'unknown' ? 'badge-purple'
                        : selectedNode.status === 'suspicious' ? 'badge-red'
                          : 'badge-green'
                    }>
                      {selectedNode.status.toUpperCase()}
                    </span>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono bg-navy-950 p-2 rounded border border-navy-800">
                  <div className="text-gray-500">Role:</div>
                  <div className="text-gray-200 text-right truncate">{selectedNode.role}</div>
                  <div className="text-gray-500">In / Out Deg:</div>
                  <div className="text-white text-right">{selectedNode.in_degree} / {selectedNode.out_degree}</div>
                  <div className="text-gray-500">Feature ||x||:</div>
                  <div className="text-cyan-300 text-right">{selectedNode.feature_norm}</div>
                  {isFinalWindow && analysis?.node_saliency && (
                    <>
                      <div className="text-gray-500">Model Saliency:</div>
                      <div className="text-amber-300 text-right font-bold">
                        {((analysis.node_saliency[selectedNode.id] || 0) * 100).toFixed(1)}%
                      </div>
                    </>
                  )}
                </div>

                <div className="text-[10px] font-mono text-gray-500 uppercase">
                  Top Salient Network Features
                </div>
                <div className="max-h-48 overflow-y-auto space-y-1 pr-1">
                  {selectedNode.features.map(f => (
                    <div key={f.name} className="flex items-center justify-between text-[11px] font-mono py-1 border-b border-navy-800/60">
                      <span className="text-gray-400 truncate max-w-[140px]" title={f.name}>
                        {f.name}
                      </span>
                      <span className="text-gray-200">{f.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="py-10 text-center space-y-1.5">
                <p className="text-xs font-mono text-gray-400">SELECT A NODE</p>
                <p className="text-[11px] text-gray-500">
                  Click any host node on the topology canvas to inspect its network features.
                </p>
              </div>
            )}
          </div>

          {/* Edge Attributes */}
          <div className="gs-card p-4">
            <div className="flex items-center justify-between border-b border-navy-800 pb-2 mb-3">
              <span className="text-xs font-mono font-bold text-gray-200">EDGE ATTRIBUTES</span>
              <span className="text-[10px] font-mono text-gray-500">
                {seqData?.edge_feature_dim || 10} DIMS
              </span>
            </div>

            {selectedEdge ? (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className="text-cyan-300 font-bold flex items-center gap-1">
                    <GitCommitHorizontal className="w-3.5 h-3.5" />
                    Host #{selectedEdge.source} → Host #{selectedEdge.target}
                  </span>
                  <span className="badge-blue">×{selectedEdge.flow_count} flows</span>
                </div>

                <div className="max-h-48 overflow-y-auto space-y-1 pr-1">
                  {selectedEdge.attributes.map(a => (
                    <div key={a.name} className="flex items-center justify-between text-[11px] font-mono py-1 border-b border-navy-800/60">
                      <span className="text-gray-400 truncate max-w-[155px]" title={a.name}>
                        {a.name}
                      </span>
                      <span className={Math.abs(a.z_score) > 1.5 ? 'text-amber-300' : 'text-gray-200'}>
                        {a.z_score} σ
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="py-10 text-center space-y-1.5">
                <p className="text-xs font-mono text-gray-400">SELECT AN EDGE</p>
                <p className="text-[11px] text-gray-500">
                  Click any directed link on the topology canvas to inspect flow attributes.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* CENTER PANEL: Interactive Network Topology */}
        <div className="xl:col-span-6">
          <TopologyCanvas
            windowData={currentWin}
            selectedNodeId={selectedNode?.id ?? null}
            selectedEdgeId={selectedEdge?.id ?? null}
            onSelectNode={nd => { setSelectedNode(nd); setSelectedEdge(null) }}
            onSelectEdge={ed => { setSelectedEdge(ed); setSelectedNode(null) }}
            nodeSaliency={isFinalWindow ? analysis?.node_saliency : null}
            inferenceVerdict={analysis?.verdict}
            inferenceIsUnknown={analysis?.is_unknown}
          />
        </div>

        {/* RIGHT PANEL: Telemetry + Model Inference Bridge */}
        <div className="xl:col-span-3 space-y-4">
          {/* Window Telemetry */}
          <div className="gs-card p-4">
            <div className="flex items-center justify-between border-b border-navy-800 pb-2 mb-3">
              <span className="text-xs font-mono font-bold text-gray-200 flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-cyan-400" />
                WINDOW {currentWin?.window_id || 'W1'} TELEMETRY
              </span>
              <span className="text-[10px] font-mono text-gray-500">GRAPH #{currentWin?.graph_index ?? 0}</span>
            </div>

            {currentWin ? (
              <div className="space-y-2 text-xs font-mono">
                {[
                  ['Nodes (V)', `${currentWin.telemetry.num_nodes} hosts`],
                  ['Directed Edges (E)', `${currentWin.telemetry.raw_edges.toLocaleString()} flows`],
                  ['Unique Links', `${currentWin.telemetry.unique_links} pairs`],
                  ['Graph Density', currentWin.telemetry.density.toFixed(4)],
                  ['Average Degree', currentWin.telemetry.avg_degree.toFixed(2)],
                  ['Max Node Degree', currentWin.telemetry.max_degree],
                  [
                    'Node Churn (Δ)',
                    `+${currentWin.telemetry.new_nodes_count} new / -${currentWin.telemetry.disappeared_nodes_count} gone`,
                  ],
                  [
                    'Edge Delta',
                    currentWin.telemetry.edge_delta >= 0
                      ? `+${currentWin.telemetry.edge_delta}`
                      : `${currentWin.telemetry.edge_delta}`,
                  ],
                ].map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between py-1 border-b border-navy-800/60">
                    <span className="text-gray-500">{k}</span>
                    <span className="text-gray-100">{v}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="py-8 text-center text-xs text-gray-500">Loading telemetry…</div>
            )}
          </div>

          {/* Model Inference Bridge */}
          <div className="gs-card p-4">
            <div className="flex items-center justify-between border-b border-navy-800 pb-2 mb-3">
              <span className="text-xs font-mono font-bold text-gray-200 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-purple-400" />
                MODEL INFERENCE BRIDGE
              </span>
              <span className={`text-[10px] font-mono ${analysis ? 'text-emerald-400' : 'text-amber-400'}`}>
                {analysis ? 'EVALUATED' : 'AWAITING'}
              </span>
            </div>

            {analysis ? (
              <div className="space-y-2.5 text-xs font-mono">
                <div className="p-2.5 rounded-lg bg-navy-950 border border-navy-800 flex items-center justify-between">
                  <span className="text-gray-400">VERDICT</span>
                  <span className={
                    analysis.is_unknown
                      ? 'badge-purple'
                      : ['benign', 'normal'].includes(analysis.predicted_class.toLowerCase())
                        ? 'badge-green'
                        : 'badge-red'
                  }>
                    {analysis.verdict}
                  </span>
                </div>

                {[
                  ['Classifier Top-1', `${analysis.predicted_class} (${(analysis.confidence * 100).toFixed(1)}%)`],
                  ['Novelty Score', analysis.novelty_score],
                  [
                    'Open-Set Dist / Thr',
                    analysis.open_set_distance !== null
                      ? `${analysis.open_set_distance} / ${analysis.open_set_threshold}`
                      : 'N/A',
                  ],
                  ['Fusion Gate (S/T)', `${(analysis.spatial_gate_weight * 100).toFixed(0)}% / ${(analysis.temporal_gate_weight * 100).toFixed(0)}%`],
                  ['Latency', `${analysis.inference_time_ms} ms`],
                ].map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between py-1 border-b border-navy-800/60">
                    <span className="text-gray-500">{k}</span>
                    <span className="text-white">{v}</span>
                  </div>
                ))}

                {analysis.top_attributions?.length > 0 && (
                  <div className="pt-1">
                    <div className="text-[10px] text-gray-500 uppercase mb-1 flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-amber-400" /> Top Gradient Attributions (M8)
                    </div>
                    {analysis.top_attributions.slice(0, 4).map(a => (
                      <div key={a.feature} className="flex justify-between text-[10px] text-gray-300 py-0.5">
                        <span className="truncate max-w-[155px]">{a.feature}</span>
                        <span className="text-cyan-400">{a.importance}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="py-6 text-center space-y-3">
                <ShieldAlert className="w-8 h-8 text-gray-600 mx-auto" />
                <div>
                  <p className="text-xs font-mono text-gray-300">INFERENCE NOT RUN</p>
                  <p className="text-[11px] text-gray-500 mt-1">
                    Click Analyze Sequence to run real SSTG-OSXAI + Open-Set detection on W1–W{windows.length || 8}.
                  </p>
                </div>
                <button
                  onClick={handleAnalyzeSequence}
                  disabled={analyzing || !seqData}
                  className="btn-primary w-full font-mono text-xs"
                >
                  {analyzing ? 'RUNNING SSTG-OSXAI …' : '▶ RUN ANALYZE SEQUENCE'}
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* ── 4-Line Plain-English Explanation (M8) ── */}
      {analysis?.summary_lines?.length > 0 && (
        <div className="gs-card py-4 px-5 border-amber-700/40 bg-amber-950/10">
          <div className="flex items-center justify-between mb-2.5">
            <span className="text-xs font-mono font-bold text-amber-300 flex items-center gap-2">
              <Lightbulb className="w-4 h-4 text-amber-400" />
              WHAT HAPPENED IN THIS GRAPH — 4-LINE EXPLANATION
            </span>
            <span className={
              analysis.is_unknown
                ? 'badge-purple'
                : ['benign', 'normal'].includes(analysis.predicted_class.toLowerCase())
                  ? 'badge-green'
                  : 'badge-red'
            }>
              {analysis.verdict}
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {analysis.summary_lines.slice(0, 4).map((line, i) => (
              <div
                key={i}
                className="flex items-start gap-2.5 p-2.5 rounded-lg bg-navy-950/90 border border-navy-800"
              >
                <span className="text-xs font-mono font-bold text-cyan-400 mt-0.5">{i + 1}.</span>
                <p className="text-xs text-gray-200 leading-relaxed">{line}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Bottom Pipeline Trace & Flow Volumes ── */}
      <div className="gs-card py-3.5 px-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="text-xs font-mono text-gray-300">
            RUNTIME INFERENCE PIPELINE TRACE <span className="text-gray-500">// GRAPHSHIELD-ZERO M1–M8 EXECUTION</span>
          </div>
          <div className="text-[11px] font-mono text-gray-500">
            FLOW VOLUMES: W1–W{windows.length || 8} EDGES
          </div>
        </div>

        <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 flex-1">
            {PIPELINE_STEPS.map((step, i) => {
              const trace = analysis?.pipeline_trace?.[i]
              const done = Boolean(trace)
              return (
                <div key={step.id} className="flex items-center gap-2">
                  <div className={`px-2.5 py-1.5 rounded border text-[10px] font-mono ${
                    done
                      ? 'bg-cyan-950/60 border-cyan-500/60 text-cyan-200'
                      : 'bg-navy-950 border-navy-700 text-gray-400'
                  }`}>
                    <div className="font-bold">{step.id}. {step.title}</div>
                    <div className="text-[9px] text-gray-400">
                      {trace ? `${trace.module} · ${trace.detail}` : step.sub}
                    </div>
                  </div>
                  {i < PIPELINE_STEPS.length - 1 && (
                    <span className="text-navy-600 font-mono text-xs hidden sm:inline">→</span>
                  )}
                </div>
              )
            })}
          </div>

          {/* Mini edge volume bars across W1..W8 */}
          <div className="flex items-end gap-1 h-10 px-3 py-1.5 rounded bg-navy-950 border border-navy-800">
            {windows.map((w, idx) => {
              const hPct = Math.max(15, Math.round((w.telemetry.raw_edges / maxWinEdges) * 100))
              return (
                <div
                  key={w.window_id}
                  title={`${w.window_id}: ${w.telemetry.raw_edges} flows`}
                  onClick={() => selectWindow(idx)}
                  className={`w-2.5 rounded-t cursor-pointer transition ${
                    idx === activeWinIdx ? 'bg-cyan-400' : 'bg-cyan-800 hover:bg-cyan-600'
                  }`}
                  style={{ height: `${hPct}%` }}
                />
              )
            })}
          </div>
        </div>
      </div>
    </div>
  )
}
