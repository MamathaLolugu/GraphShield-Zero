import { NavLink, useNavigate } from 'react-router-dom'
import {
  Shield, LayoutDashboard, Network, Globe, Database, Cpu, Zap,
  Bell, Lightbulb, BarChart3, LogOut, Activity
} from 'lucide-react'
import clsx from 'clsx'

const NAV_ITEMS = [
  { to: '/dashboard',  icon: LayoutDashboard, label: 'Command Center' },
  { to: '/topology',   icon: Network,         label: 'Traffic Intelligence' },
  { to: '/monitoring', icon: Globe,           label: 'Live Network Monitoring' },
  { to: '/alerts',     icon: Bell,            label: 'Alerts' },
  { to: '/predict',    icon: Zap,             label: 'Open-Set Detection' },
  { to: '/explain',    icon: Lightbulb,       label: 'Explainable AI' },
  { to: '/training',   icon: Cpu,             label: 'Architecture Lab' },
  { to: '/model',      icon: BarChart3,       label: 'Experiments' },
  { to: '/dataset',    icon: Database,        label: 'System & Datasets' },
]

export default function DashboardLayout({ children, onLogout }) {
  const navigate = useNavigate()

  function handleLogout() {
    onLogout()
    navigate('/login')
  }

  return (
    <div className="flex h-screen overflow-hidden bg-navy-950">
      {/* ── Sidebar ──────────────────────────────────────────────────────── */}
      <aside className="w-60 flex-shrink-0 flex flex-col bg-navy-900 border-r border-navy-700">
        {/* Logo */}
        <div className="flex items-center gap-3 px-5 py-5 border-b border-navy-700">
          <div className="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center">
            <Shield className="w-4 h-4 text-cyan-400" />
          </div>
          <div>
            <div className="text-sm font-bold text-white leading-tight">GraphShield</div>
            <div className="text-[10px] text-cyan-600 font-mono tracking-widest">ZERO v1.0</div>
          </div>
        </div>

        {/* Nav */}
        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          <p className="section-header px-2">Navigation</p>
          {NAV_ITEMS.map(({ to, icon: Icon, label }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) =>
                clsx('nav-item', isActive && 'active')
              }
            >
              <Icon className="w-4 h-4 flex-shrink-0" />
              {label}
            </NavLink>
          ))}
        </nav>

        {/* Status + Logout */}
        <div className="px-3 py-4 border-t border-navy-700 space-y-3">
          <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-navy-800">
            <Activity className="w-3.5 h-3.5 text-emerald-400 animate-pulse" />
            <span className="text-xs text-gray-400">Backend connected</span>
          </div>
          <button
            onClick={handleLogout}
            className="nav-item w-full text-red-400 hover:text-red-300 hover:bg-red-900/20"
          >
            <LogOut className="w-4 h-4" />
            Sign Out
          </button>
        </div>
      </aside>

      {/* ── Main content ─────────────────────────────────────────────────── */}
      <main className="flex-1 overflow-y-auto">
        {children}
      </main>
    </div>
  )
}
