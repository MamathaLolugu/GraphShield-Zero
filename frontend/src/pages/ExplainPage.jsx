import { useState } from 'react'
import { Lightbulb, AlertCircle } from 'lucide-react'
import { explainSample } from '../api/client'

const SAMPLE = {
  ' Destination Port': 21,
  ' Flow Duration': 999999,
  ' Total Fwd Packets': 50,
  ' Total Backward Packets': 2,
  ' Fwd Packet Length Max': 100,
  ' Bwd Packet Length Max': 60,
  ' Flow Bytes/s': 500000,
  ' Flow Packets/s': 1200,
  ' Fwd IAT Total': 10000,
  ' Bwd IAT Total': 50000,
}

const DEMO_LINES = [
  "Verdict: 'FTP-Patator' attack detected (91.0% confidence).",
  'Why Flagged: The model relied mainly on Destination Port, Flow Bytes/s, and Total Fwd Packets.',
  'Traffic Behaviour: Targeted port 21 (FTP) with high packet burst rate (50 forward packets).',
  'Action: High-risk brute-force login behaviour — block source IP and inspect FTP logs.',
]

export default function ExplainPage() {
  const [features, setFeatures] = useState(JSON.stringify(SAMPLE, null, 2))
  const [result,   setResult]   = useState(null)
  const [loading,  setLoading]  = useState(false)
  const [error,    setError]    = useState(null)
  const [usedDemo, setUsedDemo] = useState(false)

  async function handleExplain() {
    setLoading(true)
    setError(null)
    setUsedDemo(false)
    try {
      const feats = JSON.parse(features)
      const res   = await explainSample({ features: feats })
      setResult(res.data)
    } catch (e) {
      if (e.response?.status === 503 || !e.response) {
        // Backend offline — show 4-line demo explanation
        setResult({
          predicted_class: 'FTP-Patator',
          confidence: 0.91,
          is_unknown: false,
          summary_lines: DEMO_LINES,
        })
        setUsedDemo(true)
      } else {
        setError(e.response?.data?.detail || e.message)
      }
    } finally {
      setLoading(false)
    }
  }

  const summaryLines = result?.summary_lines || []
  const isBenign = !result?.is_unknown && ['Benign', 'Normal'].includes(result?.predicted_class)
  const verdictColor = result?.is_unknown
    ? 'text-purple-400'
    : isBenign
      ? 'text-emerald-400'
      : 'text-red-400'

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white flex items-center gap-2">
          <Lightbulb className="w-5 h-5 text-amber-400" /> Explainability (XAI)
        </h1>
        <p className="text-sm text-gray-500">
          Understand WHY the model classified a sample — in 4 clear lines
        </p>
      </div>

      {/* Explanation box */}
      <div className="gs-card border-amber-700/20 bg-amber-900/5">
        <p className="text-xs text-gray-400">
          <strong className="text-amber-400">How XAI works:</strong> Paste any traffic sample below and click
          {' '}<span className="text-white font-medium">Explain This Sample</span>. Instead of raw numbers,
          the AI summarizes in 4 plain lines <strong className="text-gray-300">what attack it is</strong>,
          {' '}<strong className="text-gray-300">why it was flagged</strong>, and
          {' '}<strong className="text-gray-300">what action to take</strong>.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input */}
        <div className="gs-card space-y-3">
          <label className="block text-xs font-semibold text-gray-500 uppercase tracking-wider">
            Feature Values (JSON)
          </label>
          <textarea
            value={features}
            onChange={e => setFeatures(e.target.value)}
            rows={14}
            className="gs-input font-mono text-xs resize-none"
          />
          <button onClick={handleExplain} disabled={loading} className="btn-primary w-full">
            {loading ? 'Computing explanation …' : '▶ Explain This Sample'}
          </button>
          {error && (
            <div className="flex items-start gap-2 text-xs text-red-400 bg-red-900/20 border border-red-700/50 rounded-lg p-2">
              <AlertCircle className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" /> {error}
            </div>
          )}
        </div>

        {/* Result */}
        <div className="space-y-4">
          {result && (
            <>
              <div className="gs-card">
                <div className="flex justify-between items-center mb-3">
                  <span className="text-xs font-semibold text-gray-500 uppercase tracking-wider">Prediction</span>
                  {usedDemo ? (
                    <span className="badge-amber">DEMO DATA</span>
                  ) : result.is_unknown ? (
                    <span className="badge-purple">ZERO-DAY SUSPECT</span>
                  ) : isBenign ? (
                    <span className="badge-green">BENIGN</span>
                  ) : (
                    <span className="badge-red">ATTACK DETECTED</span>
                  )}
                </div>
                <div className="flex justify-between text-sm mb-1">
                  <span className="text-gray-500">Class</span>
                  <span className={`font-bold ${verdictColor}`}>
                    {result.is_unknown ? `⚠ UNKNOWN (${result.predicted_class})` : result.predicted_class}
                  </span>
                </div>
                {result.confidence !== undefined && (
                  <div className="flex justify-between text-sm">
                    <span className="text-gray-500">Confidence</span>
                    <span className="font-mono text-white">{(result.confidence * 100).toFixed(1)}%</span>
                  </div>
                )}
              </div>

              {summaryLines.length > 0 && (
                <div className="gs-card space-y-3">
                  <h3 className="text-sm font-semibold text-gray-300">
                    Why This Happened (4-Line Explanation)
                  </h3>
                  <div className="space-y-2.5">
                    {summaryLines.slice(0, 4).map((line, i) => (
                      <div
                        key={i}
                        className="flex items-start gap-2.5 p-2.5 rounded-lg bg-navy-800/70 border border-navy-700/60"
                      >
                        <span className="text-xs font-mono font-bold text-cyan-400 mt-0.5">
                          {i + 1}.
                        </span>
                        <p className="text-sm text-gray-200 leading-relaxed">{line}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}

          {!result && (
            <div className="gs-card h-64 flex flex-col items-center justify-center text-gray-600 gap-2">
              <Lightbulb className="w-10 h-10 opacity-30" />
              <p className="text-sm">Run an explanation to see the 4-line summary here</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
