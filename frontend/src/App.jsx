import { Routes, Route, Navigate } from 'react-router-dom'
import { useState, useEffect } from 'react'
import { loginAuth, logoutAuth } from './api/client.js'
import LoginPage       from './pages/LoginPage.jsx'
import DashboardLayout from './layouts/DashboardLayout.jsx'
import MainDashboard      from './pages/MainDashboard.jsx'
import GraphTopologyPage  from './pages/GraphTopologyPage.jsx'
import LiveMonitoringPage from './pages/LiveMonitoringPage.jsx'
import DatasetPage        from './pages/DatasetPage.jsx'
import TrainingPage    from './pages/TrainingPage.jsx'
import PredictPage     from './pages/PredictPage.jsx'
import AlertsPage     from './pages/AlertsPage.jsx'
import ExplainPage     from './pages/ExplainPage.jsx'
import ModelPage       from './pages/ModelPage.jsx'

function ProtectedRoute({ isAuth, children }) {
  return isAuth ? children : <Navigate to="/login" replace />
}

export default function App() {
  const [isAuth, setIsAuth] = useState(() => {
    const token = localStorage.getItem('gs_token')
    if (!token && localStorage.getItem('gs_auth')) {
      localStorage.removeItem('gs_auth')
    }
    return !!token
  })

  useEffect(() => {
    const onUnauthorized = () => setIsAuth(false)
    window.addEventListener('gs-unauthorized', onUnauthorized)
    return () => window.removeEventListener('gs-unauthorized', onUnauthorized)
  }, [])

  async function login(password, username = 'analyst@graphshield.local') {
    try {
      const res = await loginAuth({ username, password })
      const token = res?.data?.access_token
      if (!token) {
        return { ok: false, error: 'Backend did not return an access token.' }
      }
      localStorage.setItem('gs_token', token)
      localStorage.setItem('gs_auth', '1')
      setIsAuth(true)
      return { ok: true }
    } catch (err) {
      const msg = err?.response?.data?.detail || 'Invalid analyst ID or access code.'
      return { ok: false, error: msg }
    }
  }

  function logout() {
    logoutAuth().catch(() => {})
    localStorage.removeItem('gs_token')
    localStorage.removeItem('gs_auth')
    setIsAuth(false)
  }

  return (
    <Routes>
      <Route path="/login" element={<LoginPage onLogin={login} isAuth={isAuth} />} />
      <Route
        path="/*"
        element={
          <ProtectedRoute isAuth={isAuth}>
            <DashboardLayout onLogout={logout}>
              <Routes>
                <Route index                element={<Navigate to="/dashboard" replace />} />
                <Route path="dashboard"     element={<MainDashboard />} />
                <Route path="topology"      element={<GraphTopologyPage />} />
                <Route path="monitoring"    element={<LiveMonitoringPage />} />
                <Route path="dataset"       element={<DatasetPage />} />
                <Route path="training"      element={<TrainingPage />} />
                <Route path="predict"       element={<PredictPage />} />
                <Route path="alerts"        element={<AlertsPage />} />
                <Route path="explain"       element={<ExplainPage />} />
                <Route path="model"         element={<ModelPage />} />
              </Routes>
            </DashboardLayout>
          </ProtectedRoute>
        }
      />
    </Routes>
  )
}
