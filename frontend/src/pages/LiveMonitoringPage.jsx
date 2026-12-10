import { useEffect, useState } from 'react'
import {
  AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer,
  BarChart, Bar, Cell, CartesianGrid,
} from 'recharts'
import {
  Globe, Server, Smartphone, Play, Pause, Square, Trash2,
  ShieldCheck, ShieldAlert, Activity, Lightbulb, Bell,
  CheckCircle2, AlertTriangle, Link2, Terminal, RefreshCw, Plus,
  FlaskConical, Radio, Clock, Cpu, ChevronDown, ChevronRight
} from 'lucide-react'
import {
  getMonitoringTargets,
  registerMonitoringTarget,
  setMonitoringState,
  deleteMonitoringTarget,
  checkMonitoringUrl,
  replayMonitoringTest,
  getMonitoringAlerts,
} from '../api/client'

const TARGET_TYPES = [
  {
    id: 'website',
    label: 'Website',
    icon: Globe,
    defaultMode: 'passive',
    hint: 'Monitor your owned website URL using passive reverse-proxy or flow telemetry.',
  },
  {
    id: 'webapp',
    label: 'Web Application',
    icon: Server,
    defaultMode: 'proxy_logs',
    hint: 'Connect authorized server-side telemetry, reverse-proxy logs, or backend flow agents.',
  },
  {
    id: 'mobile',
    label: 'Mobile Application',
    icon: Smartphone,
    defaultMode: 'android_vpn',
    hint: 'Monitor an Android device through an authorized local VPN capture or monitoring agent.',
  },
]

const MODE_LABELS = {
  passive:     'Passive Monitoring (Recommended)',
  proxy_logs:  'Reverse Proxy / Gateway Logs',
  agent:       'Server-Side Telemetry Agent',
  android_vpn: 'Android VPN / Device Agent',
}

const CHART_COLORS = ['#06b6d4', '#3b82f6', '#10b981', '#a855f7', '#f59e0b', '#ec4899']

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return 'Not available'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${Math.round(bytes)} B`
}

function formatNoveltyBadge(predOrAlert) {
  const ratio = predOrAlert?.novelty_ratio ?? predOrAlert?.novelty_score
  if (ratio === null || ratio === undefined) return 'N/A'
  return `${Number(ratio).toFixed(2)}x`
}

function EmptyChartBox({ text }) {
  return (
    <div className="h-44 flex items-center justify-center border border-dashed border-navy-800 rounded-lg text-xs text-gray-500 text-center px-4">
      {text}
    </div>
  )
}

function StreamAnalyticsSection({
  streamType, // "LIVE TELEMETRY" | "TEST DATASET"
  stats,
  prediction,
  streamAlerts,
  target,
}) {
  const [alertFilter, setAlertFilter] = useState('ALL')
  const isLive = streamType === 'LIVE TELEMETRY'

  const packetDisplay =
    stats.total_flows > 0 && !stats.packets_available
      ? 'Not available'
      : (stats.total_packets || 0).toLocaleString()

  const volumeDisplay =
    stats.total_flows > 0 && !stats.bytes_available
      ? 'Not available'
      : stats.total_flows === 0
      ? '0 B'
      : formatBytes(stats.total_bytes || 0)

  const protoChartData = Object.entries(stats.protocol_distribution || {}).map(([name, count]) => ({
    name,
    count,
  }))
  const categoryChartData = Object.entries(stats.attack_category_distribution || {}).map(([name, count]) => ({
    name,
    count,
  }))
  const sourceChartData = Object.entries(stats.source_distribution || {}).map(([name, count]) => ({
    name,
    count,
  }))
  const volumeTrendData = (stats.trend || []).filter(
    pt => pt.packets !== null && pt.packets !== undefined
  )
  const timeline = stats.detection_timeline || []
  const recentFlows = stats.recent_flows || []
  const xai = prediction?.explanation || null

  const filteredAlerts = streamAlerts.filter(a => {
    if (alertFilter === 'UNKNOWN') return a.is_unknown
    if (alertFilter === 'CRITICAL' || alertFilter === 'HIGH') return a.severity === alertFilter
    return true
  })

  const noveltyRatio = prediction ? Number(prediction.novelty_ratio ?? prediction.novelty_score ?? 0) : 0
  const noveltyBarPct = Math.min(100, Math.max(4, Math.round((noveltyRatio / 2.0) * 100)))

  return (
    <div className="space-y-4">
      {/* Stream Notice Banner */}
      <div
        className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border px-4 py-2.5 text-xs ${
          isLive
            ? 'border-cyan-500/30 bg-cyan-950/20 text-cyan-200'
            : 'border-violet-500/30 bg-violet-950/20 text-violet-200'
        }`}
      >
        <div className="flex items-center gap-2">
          {isLive ? (
            <Radio className="w-4 h-4 text-cyan-400 flex-shrink-0" />
          ) : (
            <FlaskConical className="w-4 h-4 text-violet-400 flex-shrink-0" />
          )}
          <span className="font-mono font-bold px-2 py-0.5 rounded bg-navy-900 border border-navy-700">
            {streamType}
          </span>
          <span>
            {isLive
              ? 'Genuine telemetry received from authorized website/app/device collectors. Test dataset replays never appear here.'
              : 'Offline CSV capture validation sandbox. Results test SSTG-OSXAI and do NOT represent attacks against your registered website.'}
          </span>
        </div>
        <span className="text-[11px] font-mono text-gray-400">
          Target: {target.name}
        </span>
      </div>

      {/* 6 KPI Counters */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
        <div className="stat-box">
          <span className="stat-label">Total Packets</span>
          <span className={`font-bold mt-1 ${
            packetDisplay === 'Not available' ? 'text-xs font-mono text-amber-300' : 'stat-value text-white'
          }`}>
            {packetDisplay}
          </span>
        </div>
        <div className="stat-box">
          <span className="stat-label">Total Flows</span>
          <span className="stat-value text-cyan-400">{(stats.total_flows || 0).toLocaleString()}</span>
        </div>
        <div className="stat-box border-emerald-700/40">
          <span className="stat-label">Benign Traffic</span>
          <span className="stat-value text-emerald-400">{(stats.benign_flows || 0).toLocaleString()}</span>
        </div>
        <div className="stat-box border-red-700/40">
          <span className="stat-label">Malicious Traffic</span>
          <span className="stat-value text-red-400">{(stats.malicious_flows || 0).toLocaleString()}</span>
        </div>
        <div className="stat-box border-purple-700/40">
          <span className="stat-label">Unknown Traffic</span>
          <span className="stat-value text-purple-400">{(stats.unknown_flows || 0).toLocaleString()}</span>
        </div>
        <div className="stat-box">
          <span className="stat-label">Traffic Volume</span>
          <span className={`font-bold mt-1 ${
            volumeDisplay === 'Not available' ? 'text-xs font-mono text-amber-300' : 'stat-value text-gray-200'
          }`}>
            {volumeDisplay}
          </span>
        </div>
      </div>

      {/* 6 Data-Driven Graphs Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* 1. Packet & Byte Volume Over Time */}
        <div className="lg:col-span-6 gs-card">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold text-white">1. Packet &amp; Byte Volume Over Time</h4>
            <span className="text-[10px] font-mono text-gray-500">{streamType}</span>
          </div>
          {volumeTrendData.length === 0 ? (
            <EmptyChartBox
              text={
                stats.total_flows > 0 && !stats.packets_available
                  ? 'Connected source sends socket metadata without packet/byte counts (Not available).'
                  : 'Waiting for genuine traffic volume telemetry — no fabricated data is plotted.'
              }
            />
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={volumeTrendData}>
                <CartesianGrid stroke="#162844" strokeDasharray="3 3" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0a1628', borderColor: '#1e3a5f', fontSize: 11 }} />
                <Area type="monotone" dataKey="packets" stroke="#06b6d4" fill="#06b6d433" name="Packets" />
                <Area type="monotone" dataKey="kb" stroke="#3b82f6" fill="#3b82f633" name="Volume (KB)" />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* 2. Benign, Known Malicious & Unknown Flow Counts Over Time */}
        <div className="lg:col-span-6 gs-card">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold text-white">2. Benign, Malicious &amp; Unknown Flow Counts</h4>
            <span className="text-[10px] font-mono text-gray-500">
              {stats.trend?.length ? `${stats.trend.length} batch(es)` : 'No data yet'}
            </span>
          </div>
          {!stats.trend?.length ? (
            <EmptyChartBox text="No classified flow batches recorded in this stream yet." />
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={stats.trend}>
                <CartesianGrid stroke="#162844" strokeDasharray="3 3" />
                <XAxis dataKey="time" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0a1628', borderColor: '#1e3a5f', fontSize: 11 }} />
                <Area type="monotone" dataKey="benign" stackId="1" stroke="#10b981" fill="#10b98133" name="Benign Flows" />
                <Area type="monotone" dataKey="malicious" stackId="1" stroke="#ef4444" fill="#ef444444" name="Malicious Flows" />
                <Area type="monotone" dataKey="unknown" stackId="1" stroke="#a855f7" fill="#a855f744" name="Unknown Flows" />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* 3. Attack Category Distribution */}
        <div className="lg:col-span-4 gs-card">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold text-white">3. Attack Category Distribution</h4>
            <span className="text-[10px] font-mono text-gray-500">Model Output</span>
          </div>
          {categoryChartData.length === 0 ? (
            <EmptyChartBox text="Category counts appear once SSTG-OSXAI evaluates flows." />
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={categoryChartData}>
                <XAxis dataKey="name" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0a1628', borderColor: '#1e3a5f', fontSize: 11 }} />
                <Bar dataKey="count" radius={[5, 5, 0, 0]} name="Flows">
                  {categoryChartData.map((_, i) => (
                    <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* 4. Protocol Distribution */}
        <div className="lg:col-span-4 gs-card">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold text-white">4. Protocol Distribution</h4>
            <span className="text-[10px] font-mono text-gray-500">Observed Flows</span>
          </div>
          {protoChartData.length === 0 ? (
            <EmptyChartBox text="Protocol distribution appears when telemetry flows arrive." />
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={protoChartData}>
                <XAxis dataKey="name" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0a1628', borderColor: '#1e3a5f', fontSize: 11 }} />
                <Bar dataKey="count" radius={[5, 5, 0, 0]} name="Flows">
                  {protoChartData.map((_, i) => (
                    <Cell key={i} fill={CHART_COLORS[(i + 1) % CHART_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* 5. Traffic Source Distribution */}
        <div className="lg:col-span-4 gs-card">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold text-white">5. Traffic Source Distribution</h4>
            <span className="text-[10px] font-mono text-gray-500">Source Hosts</span>
          </div>
          {sourceChartData.length === 0 ? (
            <EmptyChartBox text="Source IP/collector counts appear when flows arrive." />
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={sourceChartData.slice(0, 8)}>
                <XAxis dataKey="name" stroke="#64748b" tick={{ fontSize: 9 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0a1628', borderColor: '#1e3a5f', fontSize: 11 }} />
                <Bar dataKey="count" radius={[5, 5, 0, 0]} name="Flows">
                  {sourceChartData.slice(0, 8).map((_, i) => (
                    <Cell key={i} fill={CHART_COLORS[(i + 2) % CHART_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* 6. Detection Timeline */}
      <div className="gs-card space-y-2">
        <div className="flex items-center justify-between">
          <h4 className="text-xs font-semibold text-white flex items-center gap-2">
            <Clock className="w-3.5 h-3.5 text-cyan-400" />
            6. Detection Timeline ({streamType})
          </h4>
          <span className="text-[10px] font-mono text-gray-500">
            {timeline.length} prediction event(s)
          </span>
        </div>
        {timeline.length === 0 ? (
          <div className="rounded-lg border border-dashed border-navy-800 py-6 text-center text-xs text-gray-500">
            No detection events recorded in this stream yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="gs-table text-xs">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Source</th>
                  <th>Classification</th>
                  <th>Confidence</th>
                  <th>Novelty Ratio</th>
                  <th>Flows / Pkts / Bytes</th>
                </tr>
              </thead>
              <tbody>
                {timeline.slice(0, 10).map((ev, i) => (
                  <tr key={i}>
                    <td className="font-mono text-gray-400">{ev.time}</td>
                    <td className="font-mono text-gray-300">
                      <span className="badge-blue mr-1.5">{ev.source_type}</span>
                      {ev.source_name}
                    </td>
                    <td className={ev.is_unknown ? 'text-purple-300 font-semibold' : ev.predicted_class.toLowerCase() === 'benign' ? 'text-emerald-300 font-semibold' : 'text-red-300 font-semibold'}>
                      {ev.predicted_class}
                    </td>
                    <td className="font-mono text-cyan-300">{(ev.confidence * 100).toFixed(1)}%</td>
                    <td className="font-mono text-gray-300">{Number(ev.novelty_ratio).toFixed(2)}x</td>
                    <td className="font-mono text-gray-400">
                      {ev.flows} flows · {ev.packets !== null && ev.packets !== undefined ? `${ev.packets.toLocaleString()} pkts` : 'Not available'} · {formatBytes(ev.bytes)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* SSTG-OSXAI Verdict & Plain-English XAI */}
      <div className="gs-card space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Lightbulb className="w-5 h-5 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">
              SSTG-OSXAI Verdict &amp; Plain-English Explainable AI ({streamType})
            </h3>
          </div>
          {prediction && (
            <span className="text-[11px] font-mono text-gray-400">
              {prediction.source_name} · {prediction.flows_evaluated} flows analyzed · {prediction.inference_time_ms} ms
            </span>
          )}
        </div>

        {!prediction ? (
          <div className="rounded-lg border border-dashed border-navy-700 bg-navy-950/60 p-6 text-center text-xs text-gray-400">
            {isLive
              ? 'No full-feature live traffic has been evaluated for this target yet.'
              : 'Click one of the Authorized Test Dataset buttons above to inspect SSTG-OSXAI classification and XAI in offline sandbox mode.'}
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* What Was Detected */}
              <div
                className={`rounded-xl border p-4 ${
                  prediction.is_unknown
                    ? 'border-purple-500/50 bg-purple-900/15'
                    : prediction.predicted_class.toLowerCase() === 'benign' ||
                      prediction.predicted_class.toLowerCase() === 'normal'
                    ? 'border-emerald-500/40 bg-emerald-900/15'
                    : 'border-red-500/50 bg-red-900/15'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-mono text-gray-400 uppercase">Classification</span>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-navy-900 text-cyan-300 border border-navy-700">
                    {prediction.source_type}
                  </span>
                </div>
                <div className="flex items-center gap-2 mt-1.5">
                  {prediction.is_unknown ||
                  (prediction.predicted_class.toLowerCase() !== 'benign' &&
                    prediction.predicted_class.toLowerCase() !== 'normal') ? (
                    <ShieldAlert className={`w-5 h-5 ${prediction.is_unknown ? 'text-purple-400' : 'text-red-400'}`} />
                  ) : (
                    <ShieldCheck className="w-5 h-5 text-emerald-400" />
                  )}
                  <span className="text-lg font-bold text-white">{prediction.predicted_class}</span>
                </div>
                <div className="text-xs text-gray-300 mt-1">{xai?.classification_type}</div>
              </div>

              {/* Confidence */}
              <div className="rounded-xl border border-navy-700 bg-navy-950/70 p-4">
                <div className="flex justify-between text-[11px] font-mono text-gray-400">
                  <span>CLOSED-SET CONFIDENCE</span>
                  <span className="text-cyan-300 font-bold">{(prediction.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="w-full h-2 bg-navy-800 rounded-full mt-2 overflow-hidden">
                  <div
                    className="h-full bg-cyan-500 rounded-full"
                    style={{ width: `${Math.min(100, Math.round(prediction.confidence * 100))}%` }}
                  />
                </div>
                <p className="text-xs text-gray-300 mt-2">{xai?.confidence_plain}</p>
              </div>

              {/* Corrected Novelty Ratio (Never displayed as misleading %) */}
              <div className="rounded-xl border border-navy-700 bg-navy-950/70 p-4">
                <div className="flex justify-between text-[11px] font-mono text-gray-400">
                  <span>NOVELTY RATIO (DIST / THRESH)</span>
                  <span className={`font-bold ${prediction.is_unknown ? 'text-purple-300' : 'text-emerald-300'}`}>
                    {noveltyRatio.toFixed(2)}x
                  </span>
                </div>
                <div className="relative w-full h-2 bg-navy-800 rounded-full mt-2 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${prediction.is_unknown ? 'bg-purple-500' : 'bg-emerald-500'}`}
                    style={{ width: `${noveltyBarPct}%` }}
                  />
                  {/* Threshold 1.00x marker sits at 50% of [0..2.0x] scale */}
                  <div
                    title="Calibrated Threshold (1.00x)"
                    className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-amber-300"
                  />
                </div>
                <p className="text-xs text-gray-300 mt-2">{xai?.novelty_plain}</p>
                {prediction.open_set_distance !== null && prediction.open_set_threshold !== null && (
                  <p className="text-[10px] font-mono text-gray-500 mt-1">
                    Formula: distance ({prediction.open_set_distance}) / threshold ({prediction.open_set_threshold}) · {'>'} 1.00x triggers UNKNOWN
                  </p>
                )}
              </div>
            </div>

            {xai && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-xl border border-navy-700 bg-navy-900/70 p-4 space-y-2">
                  <div className="text-xs font-semibold text-cyan-300">What the model detected &amp; why</div>
                  <p className="text-xs text-amber-200/90 font-mono">{xai.scope_note}</p>
                  <p className="text-sm text-gray-200 leading-relaxed">
                    <strong>Detected:</strong> {xai.what_detected}
                  </p>
                  <p className="text-sm text-gray-300 leading-relaxed">
                    <strong>Why classified this way:</strong> {xai.why_classified}
                  </p>
                  <p className="text-sm text-gray-300 leading-relaxed">
                    <strong>Assessment:</strong> {xai.category_assessment}
                  </p>
                </div>

                <div className="rounded-xl border border-navy-700 bg-navy-900/70 p-4 space-y-2">
                  <div className="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5" />
                    Actual Contributing Input Features (SSTG Gradient × Input)
                  </div>
                  {(xai.contributing_features || []).length === 0 ? (
                    <p className="text-xs text-gray-500">Feature attributions unavailable for this batch.</p>
                  ) : (
                    <div className="space-y-1.5">
                      {xai.contributing_features.map((f, idx) => (
                        <div key={idx} className="flex items-center justify-between text-xs bg-navy-950/70 px-2.5 py-1.5 rounded border border-navy-800">
                          <div>
                            <span className="text-gray-200 font-medium">{f.label}</span>
                            <span className="text-[10px] font-mono text-gray-500 ml-2">({f.feature})</span>
                          </div>
                          <span className="font-mono text-cyan-300">{Number(f.importance).toFixed(4)}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="pt-2 border-t border-navy-800">
                    <div className="text-xs font-semibold text-emerald-300 mb-1">
                      What should the administrator investigate next?
                    </div>
                    <ul className="space-y-1 text-xs text-gray-200 list-disc list-inside">
                      {(xai.what_to_do || []).map((step, i) => (
                        <li key={i}>{step}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Security Alerts + Recent Collected Flow Metadata */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 gs-card space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Bell className="w-4 h-4 text-red-400" />
              {streamType} Security Alerts ({filteredAlerts.length})
            </h3>
            <div className="flex gap-1.5">
              {['ALL', 'CRITICAL', 'HIGH', 'UNKNOWN'].map(f => (
                <button
                  key={f}
                  onClick={() => setAlertFilter(f)}
                  className={`px-2 py-0.5 rounded text-[10px] font-mono ${
                    alertFilter === f ? 'bg-cyan-600 text-white' : 'bg-navy-800 text-gray-400 hover:text-white'
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="gs-table text-xs">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Source Label</th>
                  <th>Category</th>
                  <th>Severity</th>
                  <th>Conf / Novelty</th>
                  <th>Summary &amp; Next Step</th>
                </tr>
              </thead>
              <tbody>
                {filteredAlerts.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="text-center py-6 text-gray-500">
                      No {streamType} alerts recorded for this filter.
                    </td>
                  </tr>
                ) : (
                  filteredAlerts.map(a => (
                    <tr key={a.id}>
                      <td className="font-mono text-gray-400 whitespace-nowrap">
                        {new Date(a.timestamp).toLocaleTimeString()}
                      </td>
                      <td>
                        <span className="badge-blue">{a.source_type || streamType}</span>
                      </td>
                      <td className={`font-semibold ${a.is_unknown ? 'text-purple-300' : 'text-red-300'}`}>
                        {a.attack_category}
                      </td>
                      <td>
                        <span className={a.severity === 'CRITICAL' ? 'badge-red' : 'badge-amber'}>
                          {a.severity}
                        </span>
                      </td>
                      <td className="font-mono text-gray-300 whitespace-nowrap">
                        {(a.confidence * 100).toFixed(1)}% / {formatNoveltyBadge(a)}
                      </td>
                      <td className="text-gray-300 max-w-xs">
                        <div>{a.explanation?.why_classified || a.explanation?.why_flagged}</div>
                        <div className="text-[11px] text-emerald-300 mt-0.5">
                          Next: {a.recommended_actions?.[0]}
                        </div>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-5 gs-card space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Recent Flow Metadata ({streamType})</h3>
            <span className="text-[10px] font-mono text-gray-500">Metadata Only (No Payloads)</span>
          </div>
          <div className="overflow-x-auto">
            <table className="gs-table text-xs">
              <thead>
                <tr>
                  <th>Source IP</th>
                  <th>Port</th>
                  <th>Proto</th>
                  <th>Packets / Bytes</th>
                  <th>Schema</th>
                </tr>
              </thead>
              <tbody>
                {recentFlows.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="text-center py-6 text-gray-500">
                      No {streamType} flow metadata collected yet.
                    </td>
                  </tr>
                ) : (
                  recentFlows.slice(0, 10).map((f, idx) => (
                    <tr key={idx}>
                      <td className="font-mono text-gray-300">{f.src_ip}</td>
                      <td className="font-mono text-cyan-300">{f.dst_port ?? '—'}</td>
                      <td className="font-mono text-gray-400">{f.protocol}</td>
                      <td className="font-mono text-gray-300">
                        {f.packets === null || f.packets === undefined ? 'Not available' : f.packets.toLocaleString()} / {formatBytes(f.bytes)}
                      </td>
                      <td>
                        <span className={f.feature_status === 'valid' ? 'text-emerald-400' : 'text-amber-300'}>
                          {f.feature_status === 'valid' ? 'Validated' : 'Incomplete'}
                        </span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}

export default function LiveMonitoringPage() {
  const [activeTab, setActiveTab]       = useState('website')
  const [targets, setTargets]           = useState([])
  const [selectedId, setSelectedId]     = useState('')
  const [alerts, setAlerts]             = useState([])
  const [loading, setLoading]           = useState(false)
  const [actionBusy, setActionBusy]     = useState(false)
  const [error, setError]               = useState('')
  const [infoBanner, setInfoBanner]     = useState('')
  const [showConnector, setShowConnector] = useState(false)
  const [showTestSandbox, setShowTestSandbox] = useState(true)

  // Registration form state
  const [name, setName]                 = useState('')
  const [urlInput, setUrlInput]         = useState('')
  const [appIdInput, setAppIdInput]     = useState('')
  const [mode, setMode]                 = useState('passive')
  const [dataset, setDataset]           = useState('cic')
  const [ownerConfirmed, setOwnerConfirmed] = useState(false)

  async function refreshAll(preserveSelected = true) {
    try {
      const [tRes, aRes] = await Promise.all([
        getMonitoringTargets(),
        getMonitoringAlerts({ limit: 150 }),
      ])
      const list = tRes.data?.targets || []
      setTargets(list)
      setAlerts(aRes.data?.alerts || [])
      if (list.length > 0) {
        if (!preserveSelected || !list.some(t => t.target_id === selectedId)) {
          const matchingTab = list.find(t => t.target_type === activeTab) || list[0]
          setSelectedId(matchingTab.target_id)
        }
      } else {
        setSelectedId('')
      }
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not load monitoring status from backend.')
    }
  }

  useEffect(() => {
    refreshAll(true)
  }, [])

  const selectedTarget = targets.find(t => t.target_id === selectedId) || null
  const isRunningState =
    selectedTarget && (selectedTarget.status === 'waiting_for_telemetry' || selectedTarget.status === 'active')

  useEffect(() => {
    if (!isRunningState) return
    const id = setInterval(() => { refreshAll(true) }, 4000)
    return () => clearInterval(id)
  }, [isRunningState, selectedId])

  function handleTabSwitch(tabId) {
    setActiveTab(tabId)
    const meta = TARGET_TYPES.find(t => t.id === tabId)
    if (meta) setMode(meta.defaultMode)
    const match = targets.find(t => t.target_type === tabId)
    if (match) setSelectedId(match.target_id)
    setError('')
  }

  async function handleRegister(e) {
    e.preventDefault()
    setError('')
    setInfoBanner('')
    setLoading(true)
    try {
      const payload = {
        name: name.trim(),
        target_type: activeTab,
        url: activeTab === 'mobile' ? null : urlInput.trim(),
        app_identifier: activeTab === 'mobile' ? appIdInput.trim() : null,
        monitoring_mode: mode,
        dataset,
        owner_confirmed: ownerConfirmed,
      }
      const res = await registerMonitoringTarget(payload)
      const created = res.data?.target
      setName('')
      setUrlInput('')
      setAppIdInput('')
      setOwnerConfirmed(false)
      await refreshAll(false)
      if (created?.target_id) setSelectedId(created.target_id)
      setInfoBanner(`Registered '${created?.name}'. Click "Start Monitoring" and connect an authorized telemetry collector.`)
    } catch (err) {
      setError(err.response?.data?.detail || 'Target registration failed.')
    } finally {
      setLoading(false)
    }
  }

  async function handleLifecycle(action) {
    if (!selectedTarget) return
    setActionBusy(true)
    setError('')
    setInfoBanner('')
    try {
      const res = await setMonitoringState(selectedTarget.target_id, action)
      const updated = res.data?.target
      setTargets(prev => prev.map(t => (t.target_id === updated.target_id ? updated : t)))
      if (action === 'start' && !updated.telemetry_connected) {
        setInfoBanner(
          'Monitoring Status is Running and waiting for an authorized live telemetry collector. Live Telemetry Connection remains Not Connected until real flows arrive.'
        )
      }
    } catch (err) {
      setError(err.response?.data?.detail || `Failed to ${action} monitoring.`)
    } finally {
      setActionBusy(false)
    }
  }

  async function handleUrlCheck() {
    if (!selectedTarget) return
    setActionBusy(true)
    setError('')
    try {
      await checkMonitoringUrl(selectedTarget.target_id)
      await refreshAll(true)
    } catch (err) {
      setError(err.response?.data?.detail || 'URL reachability check failed.')
    } finally {
      setActionBusy(false)
    }
  }

  async function handleDeleteTarget() {
    if (!selectedTarget) return
    setActionBusy(true)
    setError('')
    try {
      await deleteMonitoringTarget(selectedTarget.target_id)
      await refreshAll(false)
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not remove target.')
    } finally {
      setActionBusy(false)
    }
  }

  async function handleAuthorizedTest(scenario) {
    if (!selectedTarget) return
    setActionBusy(true)
    setError('')
    setInfoBanner('')
    try {
      const res = await replayMonitoringTest(selectedTarget.target_id, scenario)
      setShowTestSandbox(true)
      await refreshAll(true)
      setInfoBanner(
        `Evaluated TEST DATASET CSV (${res.data?.test_source_file || scenario}) inside the offline validation sandbox. Live Website Telemetry remains unchanged.`
      )
    } catch (err) {
      setError(err.response?.data?.detail || 'Test dataset evaluation failed.')
    } finally {
      setActionBusy(false)
    }
  }

  const tabMeta = TARGET_TYPES.find(t => t.id === activeTab)
  const targetAlerts = alerts.filter(a => !selectedTarget || a.target_id === selectedTarget.target_id)
  const liveAlerts = targetAlerts.filter(a => (a.source_type || 'LIVE TELEMETRY') === 'LIVE TELEMETRY')
  const testAlerts = targetAlerts.filter(a => a.source_type === 'TEST DATASET')

  const isTrueLiveActive = Boolean(
    selectedTarget && selectedTarget.telemetry_connected && selectedTarget.status === 'active'
  )

  return (
    <div className="p-6 space-y-5 bg-navy-950 min-h-full">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-[10px] font-mono text-cyan-400 tracking-widest uppercase">
            GRAPHSHIELD-ZERO // AUTHORIZED LIVE TARGET TELEMETRY &amp; XAI
          </div>
          <h1 className="text-xl font-bold text-white flex items-center gap-2 mt-0.5">
            <Globe className="w-5 h-5 text-cyan-400" />
            Live Network Monitoring — Websites &amp; Applications
          </h1>
          <p className="text-xs text-gray-400 mt-1">
            Monitor owned websites, web apps, and mobile devices with strict separation between live telemetry and offline CSV validation tests.
          </p>
        </div>

        <button
          onClick={() => refreshAll(true)}
          className="btn-secondary flex items-center gap-2 text-xs font-mono"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh Telemetry
        </button>
      </div>

      {/* Target Type Selector Tabs */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {TARGET_TYPES.map(({ id, label, icon: Icon, hint }) => {
          const active = activeTab === id
          return (
            <button
              key={id}
              type="button"
              onClick={() => handleTabSwitch(id)}
              className={`text-left p-4 rounded-xl border transition ${
                active
                  ? 'bg-cyan-500/10 border-cyan-500/50 text-white'
                  : 'bg-navy-900 border-navy-700 text-gray-400 hover:border-navy-600'
              }`}
            >
              <div className="flex items-center gap-2 font-semibold text-sm">
                <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-gray-500'}`} />
                {label}
              </div>
              <p className="text-xs text-gray-500 mt-1">{hint}</p>
            </button>
          )
        })}
      </div>

      {error && (
        <div className="flex items-center gap-2 text-xs text-red-300 bg-red-900/20 border border-red-700/50 rounded-lg px-4 py-2.5">
          <AlertTriangle className="w-4 h-4 text-red-400 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}
      {infoBanner && (
        <div className="flex items-center gap-2 text-xs text-cyan-200 bg-cyan-900/20 border border-cyan-700/40 rounded-lg px-4 py-2.5">
          <CheckCircle2 className="w-4 h-4 text-cyan-400 flex-shrink-0" />
          <span>{infoBanner}</span>
        </div>
      )}

      {/* Top Row: Registration Form + Target Control & 4 Separate Connection Statuses */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <form onSubmit={handleRegister} className="xl:col-span-4 gs-card space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Plus className="w-4 h-4 text-cyan-400" />
              Register Authorized {tabMeta?.label}
            </h2>
            <span className="badge-blue text-[10px]">
              {activeTab === 'website' ? 'Passive Recommended' : activeTab === 'webapp' ? 'Telemetry / Proxy' : 'VPN / Agent'}
            </span>
          </div>

          <div>
            <label className="block text-[11px] font-mono text-gray-400 mb-1">Display Name</label>
            <input
              className="gs-input text-xs"
              placeholder={
                activeTab === 'website'
                  ? 'My Portfolio Website'
                  : activeTab === 'webapp'
                  ? 'Order API Web App'
                  : 'Campus Android Client'
              }
              value={name}
              onChange={e => setName(e.target.value)}
              required
            />
          </div>

          {activeTab !== 'mobile' ? (
            <div>
              <label className="block text-[11px] font-mono text-gray-400 mb-1">Website / Application URL</label>
              <input
                className="gs-input text-xs font-mono"
                placeholder="https://example.com"
                value={urlInput}
                onChange={e => setUrlInput(e.target.value)}
                required
              />
              <p className="text-[11px] text-amber-300/80 mt-1">
                Note: A URL checks HTTP/TLS reachability only. Attack detection requires an authorized telemetry agent or proxy collector.
              </p>
            </div>
          ) : (
            <div>
              <label className="block text-[11px] font-mono text-gray-400 mb-1">
                Android Package / Device Identifier
              </label>
              <input
                className="gs-input text-xs font-mono"
                placeholder="com.myorg.campusapp (Android 14 Pixel)"
                value={appIdInput}
                onChange={e => setAppIdInput(e.target.value)}
                required
              />
            </div>
          )}

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[11px] font-mono text-gray-400 mb-1">Monitoring Mode</label>
              <select className="gs-input text-xs" value={mode} onChange={e => setMode(e.target.value)}>
                <option value="passive">Passive Monitoring (Recommended)</option>
                <option value="proxy_logs">Reverse Proxy Telemetry</option>
                <option value="agent">Server Monitoring Agent</option>
                <option value="android_vpn">Android VPN Capture</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-mono text-gray-400 mb-1">Model Schema</label>
              <select className="gs-input text-xs" value={dataset} onChange={e => setDataset(e.target.value)}>
                <option value="cic">CIC-IDS2017 (78 Features)</option>
                <option value="unsw">UNSW-NB15 (42 Features)</option>
              </select>
            </div>
          </div>

          <label className="flex items-start gap-2 text-xs text-gray-300 pt-1 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={ownerConfirmed}
              onChange={e => setOwnerConfirmed(e.target.checked)}
              className="mt-0.5 rounded border-navy-600 bg-navy-950 text-cyan-500"
            />
            <span>I confirm I own or have explicit authorization to monitor traffic for this target.</span>
          </label>

          <button
            type="submit"
            disabled={loading || !ownerConfirmed || !name.trim()}
            className="btn-primary w-full text-xs font-mono py-2.5"
          >
            {loading ? 'Registering …' : `Register ${tabMeta?.label}`}
          </button>
        </form>

        {/* Active Target Controls & 4 Distinct Connection Status Indicators */}
        <div className="xl:col-span-8 gs-card flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-cyan-400" />
                <span className="text-sm font-semibold text-white">Target Controls &amp; Connection Status</span>
              </div>

              {selectedTarget && (
                <span
                  className={`px-2.5 py-0.5 rounded-full text-[10px] font-mono border ${
                    isTrueLiveActive
                      ? 'bg-emerald-900/30 text-emerald-300 border-emerald-500/50'
                      : isRunningState
                      ? 'bg-amber-900/30 text-amber-300 border-amber-600/50'
                      : 'bg-navy-800 text-gray-300 border-navy-600'
                  }`}
                >
                  {isTrueLiveActive
                    ? 'ACTIVE — LIVE TELEMETRY CONNECTED'
                    : `${(selectedTarget.monitoring_status || 'Not Started').toUpperCase()} — ${
                        selectedTarget.telemetry_connected ? 'TELEMETRY CONNECTED' : 'NO TELEMETRY CONNECTED'
                      }`}
                </span>
              )}
            </div>

            {targets.length === 0 ? (
              <div className="rounded-xl border border-dashed border-navy-700 bg-navy-950/60 p-6 text-center space-y-1.5">
                <p className="text-sm text-gray-300 font-medium">No monitored website or application registered yet</p>
                <p className="text-xs text-gray-500">
                  Register your owned website, web app, or mobile app on the left to inspect status and connect authorized telemetry.
                </p>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    className="gs-input flex-1 min-w-[220px] text-xs font-mono"
                    value={selectedId}
                    onChange={e => setSelectedId(e.target.value)}
                  >
                    {targets.map(t => (
                      <option key={t.target_id} value={t.target_id}>
                        [{t.target_type.toUpperCase()}] {t.name} ({t.url || t.app_identifier})
                      </option>
                    ))}
                  </select>

                  <button
                    onClick={() => handleLifecycle('start')}
                    disabled={actionBusy || isRunningState}
                    className="btn-primary flex items-center gap-1.5 text-xs font-mono py-2 px-3"
                  >
                    <Play className="w-3.5 h-3.5" /> Start
                  </button>
                  <button
                    onClick={() => handleLifecycle('pause')}
                    disabled={actionBusy || selectedTarget?.status === 'paused' || selectedTarget?.status === 'inactive'}
                    className="btn-secondary flex items-center gap-1.5 text-xs font-mono py-2 px-3"
                  >
                    <Pause className="w-3.5 h-3.5" /> Pause
                  </button>
                  <button
                    onClick={() => handleLifecycle('stop')}
                    disabled={actionBusy || selectedTarget?.status === 'stopped' || selectedTarget?.status === 'inactive'}
                    className="btn-secondary flex items-center gap-1.5 text-xs font-mono py-2 px-3"
                  >
                    <Square className="w-3.5 h-3.5" /> Stop
                  </button>
                  <button
                    onClick={handleDeleteTarget}
                    disabled={actionBusy}
                    title="Remove Target"
                    className="btn-secondary text-red-400 hover:text-red-300 py-2 px-2.5"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>

                {/* 4 Separate Status Cards */}
                {selectedTarget && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                    {/* 1. URL Reachability */}
                    <div className="rounded-lg bg-navy-950/70 border border-navy-800 p-3 space-y-1">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] font-mono text-gray-500 uppercase">URL Reachability</span>
                        {selectedTarget.target_type !== 'mobile' && (
                          <button
                            onClick={handleUrlCheck}
                            disabled={actionBusy}
                            className="text-[10px] font-mono text-cyan-400 hover:text-cyan-300 flex items-center gap-1"
                          >
                            <Link2 className="w-3 h-3" /> Check
                          </button>
                        )}
                      </div>
                      {selectedTarget.target_type === 'mobile' ? (
                        <div className="text-gray-400">N/A (Mobile Device)</div>
                      ) : selectedTarget.url_reachability ? (
                        <>
                          <div className={selectedTarget.url_reachability.reachable ? 'text-emerald-300 font-semibold' : 'text-red-300 font-semibold'}>
                            {selectedTarget.url_reachability.reachable
                              ? `HTTP ${selectedTarget.url_reachability.http_status} (${selectedTarget.url_reachability.latency_ms} ms)`
                              : 'Unreachable'}
                          </div>
                          <div className="text-[10px] text-gray-500">
                            {selectedTarget.url_reachability.https_enabled ? 'TLS Active' : 'No TLS'} · HTTP check only
                          </div>
                        </>
                      ) : (
                        <div className="text-gray-400">Not checked yet</div>
                      )}
                    </div>

                    {/* 2. Telemetry Connection */}
                    <div className="rounded-lg bg-navy-950/70 border border-navy-800 p-3 space-y-1">
                      <div className="text-[10px] font-mono text-gray-500 uppercase">Telemetry Connection</div>
                      <div className={selectedTarget.telemetry_connected ? 'text-emerald-400 font-semibold' : 'text-amber-300 font-semibold'}>
                        {selectedTarget.telemetry_connection_label || 'Not Connected'}
                      </div>
                      <div className="text-[10px] text-gray-500">
                        {selectedTarget.telemetry_connected
                          ? 'Authorized collector active'
                          : MODE_LABELS[selectedTarget.monitoring_mode]}
                      </div>
                    </div>

                    {/* 3. Last Telemetry Received */}
                    <div className="rounded-lg bg-navy-950/70 border border-navy-800 p-3 space-y-1">
                      <div className="text-[10px] font-mono text-gray-500 uppercase">Last Telemetry Received</div>
                      <div className="text-gray-200 font-mono font-semibold">
                        {selectedTarget.last_telemetry_at
                          ? new Date(selectedTarget.last_telemetry_at).toLocaleTimeString()
                          : 'Never received'}
                      </div>
                      <div className="text-[10px] text-gray-500">
                        {selectedTarget.last_telemetry_at
                          ? new Date(selectedTarget.last_telemetry_at).toLocaleDateString()
                          : 'No live collector timestamps'}
                      </div>
                    </div>

                    {/* 4. Monitoring Status */}
                    <div className="rounded-lg bg-navy-950/70 border border-navy-800 p-3 space-y-1">
                      <div className="text-[10px] font-mono text-gray-500 uppercase">Monitoring Status</div>
                      <div className={`font-semibold ${
                        selectedTarget.monitoring_status === 'Running'
                          ? 'text-cyan-300'
                          : selectedTarget.monitoring_status === 'Paused'
                          ? 'text-yellow-300'
                          : 'text-gray-300'
                      }`}>
                        {selectedTarget.monitoring_status || 'Not Started'}
                      </div>
                      <div className="text-[10px] text-gray-500">
                        {selectedTarget.url || selectedTarget.app_identifier}
                      </div>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>

          {selectedTarget && (
            <div className="pt-3 border-t border-navy-800 space-y-2">
              <button
                type="button"
                onClick={() => setShowConnector(v => !v)}
                className="text-xs font-mono text-cyan-400 hover:text-cyan-300 flex items-center gap-1.5"
              >
                <Terminal className="w-3.5 h-3.5" />
                {showConnector ? 'Hide Live Collector Command' : 'Connect Authorized Proxy / Server Agent / Android VPN'}
              </button>

              {showConnector && (
                <div className="rounded-lg bg-navy-950 border border-navy-700 p-3 text-[11px] font-mono text-gray-300 space-y-1.5">
                  <div className="text-cyan-400">Authorized Live Telemetry Shipper (Target ID: {selectedTarget.target_id}):</div>
                  <div className="bg-navy-900 px-2.5 py-1.5 rounded border border-navy-800 overflow-x-auto text-emerald-300">
                    python scripts/live_telemetry_agent.py --target-id {selectedTarget.target_id} --mode os-metadata
                  </div>
                  <div className="text-gray-400">
                    Or stream full flow features from an authorized exporter:
                    <span className="text-emerald-300 ml-1">
                      python scripts/live_telemetry_agent.py --target-id {selectedTarget.target_id} --dataset {selectedTarget.dataset} --csv &lt;path-to-flow-csv&gt;
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* ════════════════════════════════════════════════════════════════════ */}
      {/* SECTION 1: LIVE WEBSITE TELEMETRY (Strictly Live Collector Data)    */}
      {/* ════════════════════════════════════════════════════════════════════ */}
      {selectedTarget && (
        <section className="rounded-2xl border border-cyan-500/25 bg-navy-900/30 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-[10px] font-mono text-cyan-400 uppercase tracking-wider">
                SECTION 1 // REAL AUTHORIZED TELEMETRY STREAM
              </div>
              <h2 className="text-base font-bold text-white">Live Website &amp; Application Telemetry</h2>
            </div>
            <span className="badge-blue">SOURCE: LIVE TELEMETRY</span>
          </div>

          <StreamAnalyticsSection
            streamType="LIVE TELEMETRY"
            stats={selectedTarget.live_stats || {}}
            prediction={selectedTarget.latest_live_prediction || null}
            streamAlerts={liveAlerts}
            target={selectedTarget}
          />
        </section>
      )}

      {/* ════════════════════════════════════════════════════════════════════ */}
      {/* SECTION 2: AUTHORIZED TEST DATASET SANDBOX (Strictly Separated)     */}
      {/* ════════════════════════════════════════════════════════════════════ */}
      {selectedTarget && (
        <section className="rounded-2xl border border-violet-500/30 bg-navy-900/30 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => setShowTestSandbox(v => !v)}
              className="flex items-center gap-2 text-left"
            >
              {showTestSandbox ? (
                <ChevronDown className="w-4 h-4 text-violet-400" />
              ) : (
                <ChevronRight className="w-4 h-4 text-violet-400" />
              )}
              <div>
                <div className="text-[10px] font-mono text-violet-300 uppercase tracking-wider">
                  SECTION 2 // OFFLINE MODEL VALIDATION SANDBOX
                </div>
                <h2 className="text-base font-bold text-white">Authorized Test Dataset Validation (TEST DATASET)</h2>
              </div>
            </button>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] font-mono text-gray-400 mr-1">RUN TEST CSV:</span>
              <button
                onClick={() => handleAuthorizedTest('benign')}
                disabled={actionBusy}
                className="btn-secondary text-[11px] py-1.5 px-3 text-emerald-300"
              >
                Benign Test CSV
              </button>
              <button
                onClick={() => handleAuthorizedTest('dos_hulk')}
                disabled={actionBusy}
                className="btn-secondary text-[11px] py-1.5 px-3 text-amber-300"
              >
                Known Attack Test CSV
              </button>
              {selectedTarget.dataset === 'cic' && (
                <button
                  onClick={() => handleAuthorizedTest('unknown')}
                  disabled={actionBusy}
                  className="btn-secondary text-[11px] py-1.5 px-3 text-purple-300"
                >
                  Unfamiliar Traffic Test CSV
                </button>
              )}
            </div>
          </div>

          {showTestSandbox && (
            <StreamAnalyticsSection
              streamType="TEST DATASET"
              stats={selectedTarget.test_stats || {}}
              prediction={selectedTarget.latest_test_prediction || null}
              streamAlerts={testAlerts}
              target={selectedTarget}
            />
          )}
        </section>
      )}
    </div>
  )
}
