import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Zap, Upload, AlertCircle, CheckCircle, Network } from 'lucide-react'
import { predictSingle, predictBatch, predictOpenSet } from '../api/client'

// CIC-IDS2017 feature list (a subset for the demo form)
const SAMPLE_FEATURES = {
  ' Destination Port': 80,
  ' Flow Duration': 123456,
  ' Total Fwd Packets': 10,
  ' Total Backward Packets': 8,
  ' Total Length of Fwd Packets': 1200,
  ' Total Length of Bwd Packets': 900,
  ' Fwd Packet Length Max': 500,
  ' Fwd Packet Length Min': 40,
  ' Bwd Packet Length Max': 300,
  ' Bwd Packet Length Min': 40,
}

function ResultCard({ result }) {
  const cls  = result?.predicted_class  || result?.class
  const conf = result?.confidence
  const unk  = result?.is_unknown
  const nov  = result?.novelty_score

  return (
    <div className={`gs-card border ${unk ? 'border-purple-700/50' : 'border-emerald-700/40'}`}>
      <div className="flex items-center justify-between mb-3">
        <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Prediction Result</span>
        {unk ? <span className="badge-purple">ZERO-DAY SUSPECT</span> : <span className="badge-green">CLASSIFIED</span>}
      </div>
      <div className="space-y-2">
        <div className="flex justify-between text-sm">
          <span className="text-gray-500">Predicted Class</span>
          <span className={`font-bold ${unk ? 'text-purple-400' : 'text-cyan-400'}`}>
            {unk ? '⚠ UNKNOWN' : cls}
          </span>
        </div>
        {conf !== undefined && (
          <div className="flex justify-between text-sm">
            <span className="text-gray-500">Confidence</span>
            <span className="font-mono text-white">{(conf * 100).toFixed(2)}%</span>
          </div>
        )}
        {nov !== undefined && (
          <div className="flex justify-between text-sm">
            <span className="text-gray-500">Novelty Score</span>
            <span className={`font-mono ${nov > 0.7 ? 'text-red-400' : 'text-gray-300'}`}>
              {nov.toFixed(4)}
            </span>
          </div>
        )}
        {result?.shap_top_features && (
          <div className="mt-3">
            <p className="text-xs text-gray-500 mb-1">Top influential features:</p>
            {result.shap_top_features.map(([feat, val], i) => (
              <div key={i} className="flex justify-between text-xs font-mono">
                <span className="text-gray-400">{feat}</span>
                <span className={val > 0 ? 'text-red-400' : 'text-emerald-400'}>
                  {val > 0 ? '+' : ''}{val.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

export default function PredictPage() {
  const navigate = useNavigate()
  const [mode,     setMode]     = useState('single')
  const [features, setFeatures] = useState(JSON.stringify(SAMPLE_FEATURES, null, 2))
  const [result,   setResult]   = useState(null)
  const [loading,  setLoading]  = useState(false)
  const [error,    setError]    = useState(null)
  const [file,     setFile]     = useState(null)
  const [batchRes, setBatchRes] = useState(null)

  async function handleSinglePredict() {
    setLoading(true)
    setError(null)
    try {
      const feats = JSON.parse(features)
      const res   = await predictSingle({ features: feats })
      setResult(res.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message || 'API error — is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  async function handleBatchPredict() {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await predictBatch(fd)
      setBatchRes(res.data)
    } catch (e) {
      setError(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white flex items-center gap-2">
          <Zap className="w-5 h-5 text-cyan-400" /> Traffic Prediction
        </h1>
        <p className="text-sm text-gray-500">Run the SSTG-OSXAI model on network traffic samples</p>
      </div>

      {/* Mode tabs */}
      <div className="flex gap-2">
        {['single', 'batch'].map(m => (
          <button key={m} onClick={() => setMode(m)}
            className={mode === m ? 'btn-primary' : 'btn-secondary'}>
            {m === 'single' ? 'Single Sample' : 'Batch CSV Upload'}
          </button>
        ))}
      </div>

      {error && (
        <div className="flex items-start gap-2 text-sm text-red-400 bg-red-900/20 border border-red-700/50 rounded-lg p-3">
          <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* ── Single sample ── */}
      {mode === 'single' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-4">
            <div className="gs-card">
              <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">
                Feature Values (JSON)
              </label>
              <textarea
                value={features}
                onChange={e => setFeatures(e.target.value)}
                rows={16}
                className="gs-input font-mono text-xs resize-none"
              />
              <button
                onClick={handleSinglePredict}
                disabled={loading}
                className="btn-primary w-full mt-3"
              >
                {loading ? 'Running model …' : '▶ Predict'}
              </button>
            </div>
          </div>
          <div>
            {result ? (
              <ResultCard result={result} />
            ) : (
              <div className="gs-card h-full flex flex-col items-center justify-center text-gray-600 gap-2">
                <Zap className="w-10 h-10 opacity-30" />
                <p className="text-sm">Run a prediction to see results here</p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── Batch ── */}
      {mode === 'batch' && (
        <div className="space-y-4">
          <div className="gs-card">
            <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider mb-3">
              Upload CSV File
            </label>
            <div className="border-2 border-dashed border-navy-600 rounded-lg p-8 text-center">
              <Upload className="w-8 h-8 text-gray-600 mx-auto mb-2" />
              <p className="text-sm text-gray-500">Drop a CSV file or click to browse</p>
              <input
                type="file"
                accept=".csv"
                onChange={e => setFile(e.target.files[0])}
                className="mt-3 text-sm text-gray-400 file:btn-secondary file:mr-3 file:cursor-pointer"
              />
            </div>
            {file && (
              <p className="text-xs text-emerald-400 mt-2">✓ Selected: {file.name}</p>
            )}
            <button
              onClick={handleBatchPredict}
              disabled={loading || !file}
              className="btn-primary w-full mt-3"
            >
              {loading ? 'Processing …' : '▶ Run Batch Prediction'}
            </button>
          </div>

          {batchRes && (
            <div className="gs-card">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <h3 className="text-sm font-semibold text-gray-300">Batch Results</h3>
                {batchRes.uploaded_sequence_key && (
                  <button
                    onClick={() => navigate(`/topology?seq=${encodeURIComponent(batchRes.uploaded_sequence_key)}`)}
                    className="btn-primary flex items-center gap-1.5 text-xs py-1.5"
                  >
                    <Network className="w-3.5 h-3.5" /> View Attack Graph &amp; Explanation →
                  </button>
                )}
              </div>
              <div className="grid grid-cols-3 gap-4 mb-4">
                <div className="stat-box">
                  <span className="stat-label">Total Samples</span>
                  <span className="stat-value">{batchRes.total}</span>
                </div>
                <div className="stat-box">
                  <span className="stat-label">Attacks Detected</span>
                  <span className="stat-value text-red-400">{batchRes.attacks}</span>
                </div>
                <div className="stat-box">
                  <span className="stat-label">Zero-Day Suspects</span>
                  <span className="stat-value text-purple-400">{batchRes.unknowns}</span>
                </div>
              </div>
              <table className="gs-table">
                <thead>
                  <tr><th>#</th><th>Predicted Class</th><th>Confidence</th><th>Zero-Day</th></tr>
                </thead>
                <tbody>
                  {(batchRes.predictions || []).slice(0, 15).map((p, i) => (
                    <tr key={i}>
                      <td className="text-gray-500">{i + 1}</td>
                      <td className={p.is_unknown ? 'text-purple-400' : 'text-gray-200'}>
                        {p.is_unknown ? '⚠ UNKNOWN' : p.predicted_class}
                      </td>
                      <td className="font-mono text-xs">{((p.confidence||0)*100).toFixed(1)}%</td>
                      <td>{p.is_unknown ? <span className="badge-purple">YES</span> : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
