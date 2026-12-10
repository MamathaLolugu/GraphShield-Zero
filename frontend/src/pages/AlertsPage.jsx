import { useEffect, useState } from 'react'
import { Bell, RefreshCw } from 'lucide-react'
import { getAlerts } from '../api/client'

const SEVERITY_ORDER = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3, INFO: 4 }

export default function AlertsPage() {
  const [alerts,  setAlerts]  = useState([])
  const [loading, setLoading] = useState(false)
  const [filter,  setFilter]  = useState('ALL')

  async function fetchAlerts() {
    setLoading(true)
    try {
      const res = await getAlerts(100)
      setAlerts(res.data?.alerts || [])
    } catch {
      // Demo data when backend offline
      setAlerts([
        { id: 1, timestamp: new Date().toISOString(), predicted_class: 'DDoS',         severity: 'CRITICAL', confidence: 0.98, is_unknown: false },
        { id: 2, timestamp: new Date().toISOString(), predicted_class: 'DoS Hulk',     severity: 'HIGH',     confidence: 0.94, is_unknown: false },
        { id: 3, timestamp: new Date().toISOString(), predicted_class: 'UNKNOWN',      severity: 'CRITICAL', confidence: 0.00, is_unknown: true  },
        { id: 4, timestamp: new Date().toISOString(), predicted_class: 'PortScan',     severity: 'MEDIUM',   confidence: 0.87, is_unknown: false },
        { id: 5, timestamp: new Date().toISOString(), predicted_class: 'FTP-Patator',  severity: 'HIGH',     confidence: 0.91, is_unknown: false },
      ])
    }
    setLoading(false)
  }

  useEffect(() => { fetchAlerts() }, [])

  const filtered = filter === 'ALL' ? alerts
    : filter === 'ZERODAY' ? alerts.filter(a => a.is_unknown)
    : alerts.filter(a => a.severity === filter)

  const counts = {
    CRITICAL: alerts.filter(a => a.severity === 'CRITICAL').length,
    HIGH:     alerts.filter(a => a.severity === 'HIGH').length,
    ZERODAY:  alerts.filter(a => a.is_unknown).length,
  }

  return (
    <div className="p-6 space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Bell className="w-5 h-5 text-red-400" /> Security Alerts
          </h1>
          <p className="text-sm text-gray-500">Real-time intrusion detection notifications</p>
        </div>
        <button onClick={fetchAlerts} disabled={loading} className="btn-secondary flex items-center gap-2">
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} /> Refresh
        </button>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-3 gap-4">
        <div className="stat-box border-red-700/40">
          <span className="stat-label">Critical</span>
          <span className="stat-value text-red-400">{counts.CRITICAL}</span>
        </div>
        <div className="stat-box border-amber-700/40">
          <span className="stat-label">High</span>
          <span className="stat-value text-amber-400">{counts.HIGH}</span>
        </div>
        <div className="stat-box border-purple-700/40">
          <span className="stat-label">Zero-Day Suspects</span>
          <span className="stat-value text-purple-400">{counts.ZERODAY}</span>
        </div>
      </div>

      {/* Filters */}
      <div className="flex gap-2 flex-wrap">
        {['ALL', 'CRITICAL', 'HIGH', 'MEDIUM', 'ZERODAY'].map(f => (
          <button key={f} onClick={() => setFilter(f)}
            className={filter === f ? 'btn-primary' : 'btn-secondary'}>
            {f === 'ZERODAY' ? '⚠ Zero-Day' : f}
          </button>
        ))}
      </div>

      {/* Alerts table */}
      <div className="gs-card p-0 overflow-hidden">
        <table className="gs-table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Attack Type</th>
              <th>Severity</th>
              <th>Confidence</th>
              <th>Zero-Day</th>
              <th>Source Port</th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={6} className="text-center py-10 text-gray-600">
                  No alerts matching filter
                </td>
              </tr>
            ) : filtered.map((a, i) => (
              <tr key={i}>
                <td className="font-mono text-xs text-gray-500">
                  {a.timestamp ? new Date(a.timestamp).toLocaleTimeString() : '—'}
                </td>
                <td className={`font-semibold ${a.is_unknown ? 'text-purple-400' : 'text-gray-200'}`}>
                  {a.is_unknown ? '⚠ UNKNOWN' : a.predicted_class}
                </td>
                <td>
                  {a.severity === 'CRITICAL' && <span className="badge-red">CRITICAL</span>}
                  {a.severity === 'HIGH'     && <span className="badge-amber">HIGH</span>}
                  {a.severity === 'MEDIUM'   && <span className="badge-blue">MEDIUM</span>}
                  {a.severity === 'LOW'      && <span className="text-xs text-gray-500">LOW</span>}
                  {!a.severity              && <span className="text-xs text-gray-500">—</span>}
                </td>
                <td className="font-mono text-xs text-cyan-400">
                  {a.confidence ? `${(a.confidence * 100).toFixed(1)}%` : '—'}
                </td>
                <td>
                  {a.is_unknown
                    ? <span className="badge-purple">YES</span>
                    : <span className="text-xs text-gray-600">No</span>}
                </td>
                <td className="font-mono text-xs text-gray-500">
                  {a.dst_port || a.source_port || '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
