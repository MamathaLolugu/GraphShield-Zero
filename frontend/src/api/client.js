import axios from 'axios'

const api = axios.create({
  baseURL: '/api/v1',
  timeout: 60000,
  headers: { 'Content-Type': 'application/json' },
})

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('gs_token')
  if (token && !config.headers?.Authorization) {
    config.headers = config.headers || {}
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

api.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error?.response?.status
    const url = error?.config?.url || ''
    if (status === 401 && !url.includes('/auth/login')) {
      localStorage.removeItem('gs_token')
      localStorage.removeItem('gs_auth')
      window.dispatchEvent(new Event('gs-unauthorized'))
    }
    return Promise.reject(error)
  }
)

// ── Auth ──────────────────────────────────────────────────────────────────────
export const loginAuth  = (credentials) => api.post('/auth/login', credentials)
export const getMeAuth  = ()            => api.get('/auth/me')
export const logoutAuth = ()            => api.post('/auth/logout')

// ── Health ────────────────────────────────────────────────────────────────────
export const getHealth = () => api.get('/health')

// ── Dataset ───────────────────────────────────────────────────────────────────
export const getDatasetInfo   = (ds) => api.get(`/dataset/info/${ds}`)
export const getDatasetPreview= (ds) => api.get(`/dataset/preview/${ds}`)
export const getDatasetStats  = (ds) => api.get(`/dataset/stats/${ds}`)

// ── Model ─────────────────────────────────────────────────────────────────────
export const getModelStatus   = ()   => api.get('/model/status')
export const getModelResults  = ()   => api.get('/model/results')
export const startTraining    = (cfg)=> api.post('/model/train', cfg)
export const getTrainingStatus= ()   => api.get('/model/training_status')

// ── Predict ───────────────────────────────────────────────────────────────────
export const predictSingle  = (data)      => api.post('/predict/single', data)
export const predictBatch   = (formData)  => api.post('/predict/batch', formData, {
  headers: { 'Content-Type': 'multipart/form-data' }
})
export const predictOpenSet = (data)      => api.post('/predict/openset', data)

// ── Explain ───────────────────────────────────────────────────────────────────
export const explainSample  = (data)      => api.post('/explain', data)

// ── Alerts ────────────────────────────────────────────────────────────────────
export const getAlerts      = (limit=50)  => api.get(`/alerts?limit=${limit}`)
export const getPredHistory = (limit=50)  => api.get(`/predict/history?limit=${limit}`)

// ── Graph Topology (Traffic Intelligence) ─────────────────────────────────────
export const getGraphSequences    = (ds='cic') => api.get(`/graph/sequences?dataset=${ds}`)
export const getGraphSequence     = (ds, split, idx, seqLen=8) => api.get(`/graph/sequence/${ds}/${split}/${idx}?seq_len=${seqLen}`)
export const analyzeGraphSequence = (payload) => api.post('/graph/analyze', payload)
export const uploadGraphCsv       = (formData, ds='cic') => api.post(`/graph/upload?dataset=${ds}`, formData, {
  headers: { 'Content-Type': 'multipart/form-data' }
})

// ── Website & Application Live Monitoring ─────────────────────────────────────
export const getMonitoringSchema     = (ds='cic')           => api.get(`/monitoring/schema/${ds}`)
export const getMonitoringTargets    = ()                   => api.get('/monitoring/targets')
export const registerMonitoringTarget= (payload)            => api.post('/monitoring/targets', payload)
export const setMonitoringState      = (id, action)         => api.post(`/monitoring/targets/${id}/state`, { action })
export const deleteMonitoringTarget  = (id)                 => api.delete(`/monitoring/targets/${id}`)
export const checkMonitoringUrl      = (id)                 => api.post(`/monitoring/targets/${id}/url-check`)
export const ingestTelemetry         = (payload)            => api.post('/monitoring/telemetry', payload)
export const replayMonitoringTest    = (id, scenario)       => api.post(`/monitoring/targets/${id}/test-telemetry`, { scenario })
export const getMonitoringAlerts     = (params={})          => api.get('/monitoring/alerts', { params })

export default api
