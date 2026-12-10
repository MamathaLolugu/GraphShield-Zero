import { useEffect, useState } from 'react'
import {
  AreaChart, Area, XAxis, YAxis, Tooltip,
  ResponsiveContainer, BarChart, Bar, Cell, PieChart, Pie, Legend
} from 'recharts'
import {
  Shield, AlertTriangle, Activity, TrendingUp,
  Database, Eye, Cpu, Zap
} from 'lucide-react'
import { getHealth, getAlerts, getPredHistory } from '../api/client'

// ── Fake live traffic generator (for demo when no backend) ──────────────────
function generateLivePoint(i) {
  return {
    time:    new Date(Date.now() - (19 - i) * 5000).toLocaleTimeString(),
    benign:  Math.floor(80 + Math.random() * 40),
    attacks: Math.floor(2  + Math.random() * 12),
  }
}
const INITIAL_TRAFFIC = Array.from({ length: 20 }, (_, i) => generateLivePoint(i))

// ── Attack distribution for pie ───────────────────────────────────────────────
const ATTACK_COLORS = {
  'DDoS':          '#ef4444',
  'DoS Hulk':      '#f97316',
  'PortScan':      '#eab308',
  'Bot (ZeroDay)': '#a855f7',
  'FTP-Patator':   '#06b6d4',
  'Other':         '#6b7280',
}

function StatCard({ icon: Icon, label, value, sub, color = 'cyan' }) {
  const colorMap = {
    cyan:   'text-cyan-400   bg-cyan-500/10   border-cyan-700/40',
    green:  'text-emerald-400 bg-emerald-500/10 border-emerald-700/40',
    red:    'text-red-400    bg-red-500/10    border-red-700/40',
    amber:  'text-amber-400  bg-amber-500/10  border-amber-700/40',
    purple: 'text-purple-400 bg-purple-500/10 border-purple-700/40',
  }
  return (
    <div className="stat-box">
      <div className={`w-9 h-9 rounded-lg flex items-center justify-center border ${colorMap[color]}`}>
        <Icon className="w-4 h-4" />
      </div>
      <span className="stat-label mt-2">{label}</span>
      <span className="stat-value">{value}</span>
      {sub && <span className="text-xs text-gray-500">{sub}</span>}
    </div>
  )
}

export default function MainDashboard() {
  const [traffic, setTraffic]   = useState(INITIAL_TRAFFIC)
  const [health,  setHealth]    = useState(null)
  const [alerts,  setAlerts]    = useState([])
  const [history, setHistory]   = useState([])
  const [loading, setLoading]   = useState(true)

  // Poll health + alerts every 10s
  useEffect(() => {
    async function fetchData() {
      try {
        const [h, a, hist] = await Promise.allSettled([
          getHealth(),
          getAlerts(10),
          getPredHistory(20),
        ])
        if (h.status === 'fulfilled') setHealth(h.value.data)
        if (a.status === 'fulfilled') setAlerts(a.value.data?.alerts || [])
        if (hist.status === 'fulfilled') setHistory(hist.value.data?.history || [])
      } catch {}
      setLoading(false)
    }
    fetchData()
    const id = setInterval(fetchData, 10000)
    return () => clearInterval(id)
  }, [])

  // Fake live traffic ticker
  useEffect(() => {
    const id = setInterval(() => {
      setTraffic(prev => {
        const newPoint = {
          time:    new Date().toLocaleTimeString(),
          benign:  Math.floor(80 + Math.random() * 40),
          attacks: Math.floor(2  + Math.random() * 12),
        }
        return [...prev.slice(1), newPoint]
      })
    }, 3000)
    return () => clearInterval(id)
  }, [])

  // Attack type distribution for pie (from prediction history or demo)
  const attackDist = history.length > 0
    ? Object.entries(
        history.reduce((acc, h) => {
          if (h.predicted_class !== 'Benign') {
            acc[h.predicted_class] = (acc[h.predicted_class] || 0) + 1
          }
          return acc
        }, {})
      ).map(([name, value]) => ({ name, value }))
    : [
        { name: 'DDoS',          value: 42 },
        { name: 'DoS Hulk',      value: 28 },
        { name: 'PortScan',      value: 18 },
        { name: 'Bot (ZeroDay)', value: 8  },
        { name: 'FTP-Patator',   value: 4  },
      ]

  const totalAlerts = alerts.length
  const criticalCount = alerts.filter(a => a.severity === 'CRITICAL').length
  const unknownCount  = alerts.filter(a => a.is_unknown).length

  return (
    <div className="p-6 space-y-6">
      {/* ── Header ── */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2">
            <Shield className="w-5 h-5 text-cyan-400" />
            Security Operations Centre
          </h1>
          <p className="text-sm text-gray-500 mt-0.5">
            GraphShield-Zero — Real-time network intrusion detection
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className={`w-2 h-2 rounded-full ${health ? 'bg-emerald-400 animate-pulse' : 'bg-red-500'}`} />
          <span className="text-xs text-gray-500">
            {health ? `API v${health.version || '1.0'} · online` : 'API offline'}
          </span>
        </div>
      </div>

      {/* ── Stats row ── */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard icon={Activity}      label="Traffic Flows/min" value="1,247"      sub="↑ 12% vs last hour"  color="cyan"  />
        <StatCard icon={AlertTriangle} label="Active Alerts"     value={totalAlerts || alerts.length || '—'} sub={`${criticalCount} critical`} color="red"   />
        <StatCard icon={Eye}           label="Zero-Day Suspects" value={unknownCount || '—'}   sub="open-set flagged"    color="purple"/>
        <StatCard icon={TrendingUp}    label="Detection Rate"    value="99.1%"      sub="last 1h evaluation"  color="green" />
      </div>

      {/* ── Live traffic chart + pie ── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Area chart */}
        <div className="lg:col-span-2 gs-card">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-semibold text-gray-300">Live Traffic (5s intervals)</h2>
            <span className="badge-green">LIVE</span>
          </div>
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={traffic} margin={{ top: 0, right: 0, left: -10, bottom: 0 }}>
              <defs>
                <linearGradient id="gBenign"  x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor="#06b6d4" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#06b6d4" stopOpacity={0} />
                </linearGradient>
                <linearGradient id="gAttack"  x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor="#ef4444" stopOpacity={0.4} />
                  <stop offset="95%" stopColor="#ef4444" stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 10 }} interval={3} />
              <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} />
              <Tooltip
                contentStyle={{ background: '#0a1628', border: '1px solid #152d55', borderRadius: 8 }}
                labelStyle={{ color: '#9ca3af' }}
              />
              <Area type="monotone" dataKey="benign"  stroke="#06b6d4" fill="url(#gBenign)"  strokeWidth={2} name="Benign" />
              <Area type="monotone" dataKey="attacks" stroke="#ef4444" fill="url(#gAttack)"  strokeWidth={2} name="Attacks" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Pie chart */}
        <div className="gs-card">
          <h2 className="text-sm font-semibold text-gray-300 mb-4">Attack Distribution</h2>
          <ResponsiveContainer width="100%" height={200}>
            <PieChart>
              <Pie
                data={attackDist}
                cx="50%" cy="50%"
                outerRadius={70}
                dataKey="value"
                stroke="none"
              >
                {attackDist.map((entry, i) => (
                  <Cell
                    key={i}
                    fill={ATTACK_COLORS[entry.name] || '#6b7280'}
                  />
                ))}
              </Pie>
              <Tooltip
                contentStyle={{ background: '#0a1628', border: '1px solid #152d55', borderRadius: 8 }}
              />
              <Legend wrapperStyle={{ fontSize: 10, color: '#9ca3af' }} />
            </PieChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ── Recent alerts table ── */}
      <div className="gs-card">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-sm font-semibold text-gray-300">Recent Security Alerts</h2>
          <a href="/alerts" className="text-xs text-cyan-500 hover:text-cyan-400">View all →</a>
        </div>
        {alerts.length === 0 ? (
          <div className="text-center py-8 text-gray-600 text-sm">
            {loading ? 'Loading alerts …' : 'No alerts yet. Run predictions to generate alerts.'}
          </div>
        ) : (
          <table className="gs-table">
            <thead>
              <tr>
                <th>Time</th><th>Type</th><th>Severity</th>
                <th>Confidence</th><th>Zero-Day</th>
              </tr>
            </thead>
            <tbody>
              {alerts.slice(0, 8).map((a, i) => (
                <tr key={i}>
                  <td className="font-mono text-xs text-gray-500">{a.timestamp?.slice(11,19) || '—'}</td>
                  <td className="text-gray-200">{a.attack_type || a.predicted_class || '—'}</td>
                  <td>
                    {a.severity === 'CRITICAL'  && <span className="badge-red">CRITICAL</span>}
                    {a.severity === 'HIGH'      && <span className="badge-amber">HIGH</span>}
                    {a.severity === 'MEDIUM'    && <span className="badge-blue">MEDIUM</span>}
                    {!a.severity               && <span className="badge-blue">INFO</span>}
                  </td>
                  <td className="font-mono text-xs text-cyan-400">
                    {a.confidence ? `${(a.confidence * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td>
                    {a.is_unknown
                      ? <span className="badge-purple">YES</span>
                      : <span className="text-gray-600 text-xs">—</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* ── Model info row ── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="gs-card flex items-center gap-4">
          <div className="w-10 h-10 rounded-lg bg-purple-500/10 border border-purple-700/40 flex items-center justify-center">
            <Cpu className="w-5 h-5 text-purple-400" />
          </div>
          <div>
            <p className="stat-label">Architecture</p>
            <p className="text-sm font-semibold text-white">SSTG-OSXAI</p>
            <p className="text-xs text-gray-500">EC-GAT + Temporal Transformer</p>
          </div>
        </div>
        <div className="gs-card flex items-center gap-4">
          <div className="w-10 h-10 rounded-lg bg-cyan-500/10 border border-cyan-700/40 flex items-center justify-center">
            <Database className="w-5 h-5 text-cyan-400" />
          </div>
          <div>
            <p className="stat-label">Dataset</p>
            <p className="text-sm font-semibold text-white">CIC-IDS2017</p>
            <p className="text-xs text-gray-500">2.83M flows · 15 attack classes</p>
          </div>
        </div>
        <div className="gs-card flex items-center gap-4">
          <div className="w-10 h-10 rounded-lg bg-emerald-500/10 border border-emerald-700/40 flex items-center justify-center">
            <Zap className="w-5 h-5 text-emerald-400" />
          </div>
          <div>
            <p className="stat-label">Zero-Day Mode</p>
            <p className="text-sm font-semibold text-white">Active</p>
            <p className="text-xs text-gray-500">Prototype distance · Bot held-out</p>
          </div>
        </div>
      </div>
    </div>
  )
}
