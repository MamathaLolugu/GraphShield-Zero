import { Navigate } from 'react-router-dom'
import { useState } from 'react'
import { Shield, Lock, Terminal } from 'lucide-react'

export default function LoginPage({ onLogin, isAuth }) {
  if (isAuth) return <Navigate to="/dashboard" replace />

  const [username, setUsername] = useState('analyst@graphshield.local')
  const [password, setPassword] = useState('')
  const [error,    setError]    = useState('')
  const [loading,  setLoading]  = useState(false)

  async function handleSubmit(e) {
    e.preventDefault()
    setLoading(true)
    setError('')
    const res = await onLogin(password, username)
    if (!res?.ok) {
      setError(res?.error || 'Incorrect access code. Use: graphshield')
    }
    setLoading(false)
  }

  return (
    <div className="min-h-screen bg-navy-950 flex flex-col items-center justify-center p-4">
      {/* Grid overlay */}
      <div
        className="fixed inset-0 pointer-events-none opacity-5"
        style={{
          backgroundImage: 'linear-gradient(#00d4ff 1px,transparent 1px),linear-gradient(90deg,#00d4ff 1px,transparent 1px)',
          backgroundSize: '48px 48px',
        }}
      />

      {/* Card */}
      <div className="relative z-10 w-full max-w-sm">
        {/* Logo */}
        <div className="flex flex-col items-center mb-8">
          <div className="relative mb-4">
            <div className="w-16 h-16 rounded-2xl bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center">
              <Shield className="w-8 h-8 text-cyan-400" />
            </div>
            <span className="absolute -top-1 -right-1 w-3 h-3 bg-emerald-400 rounded-full border-2 border-navy-950 animate-pulse" />
          </div>
          <h1 className="text-2xl font-bold text-white tracking-tight">GraphShield-Zero</h1>
          <p className="text-sm text-gray-500 mt-1">Zero-Day Network Intrusion Detection</p>
        </div>

        {/* Login form */}
        <div className="gs-card">
          <div className="flex items-center gap-2 mb-6">
            <div className="w-1 h-5 bg-cyan-500 rounded-full" />
            <span className="text-sm font-semibold text-gray-300 uppercase tracking-widest">
              SOC Access
            </span>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-gray-500 mb-1.5 uppercase tracking-wider">
                Analyst ID
              </label>
              <input
                className="gs-input"
                value={username}
                onChange={e => setUsername(e.target.value)}
                placeholder="analyst@graphshield.local"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-gray-500 mb-1.5 uppercase tracking-wider">
                Access Code
              </label>
              <div className="relative">
                <Lock className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-500" />
                <input
                  type="password"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  placeholder="Enter access code …"
                  className="gs-input pl-9"
                  autoFocus
                />
              </div>
            </div>

            {error && (
              <div className="flex items-center gap-2 text-xs text-red-400 bg-red-900/20 border border-red-700/50 rounded-lg px-3 py-2">
                <span className="text-red-500">⚠</span> {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading || !password}
              className="btn-primary w-full"
            >
              {loading ? 'Authenticating …' : 'Enter Dashboard'}
            </button>
          </form>

          <div className="mt-5 pt-4 border-t border-navy-700">
            <div className="flex items-center gap-2 text-xs text-gray-600">
              <Terminal className="w-3.5 h-3.5" />
              <span className="font-mono">Demo password: <span className="text-cyan-600">graphshield</span></span>
            </div>
          </div>
        </div>

        <p className="text-center text-xs text-gray-700 mt-6">
          B.Tech IT Final Year Project — GraphShield-Zero v1.0
        </p>
      </div>
    </div>
  )
}
