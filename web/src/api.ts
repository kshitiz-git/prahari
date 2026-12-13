import type { GraphResponse, HealthResponse, WatchlistSubject } from './types'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

export const endpoints = {
  base: API_BASE,
  stream: (cam = 'cam1') => `${API_BASE}/stream/${cam}`,
  wsEvents: `${API_BASE.replace(/^http/, 'ws')}/ws/events`,
  health: `${API_BASE}/health`,
  graph: `${API_BASE}/graph`,
  watchlist: `${API_BASE}/watchlist`,
  subject: (id: string) => `${API_BASE}/watchlist/${encodeURIComponent(id)}`,
  enroll: `${API_BASE}/enroll`,
  history: (limit = 50) => `${API_BASE}/events/history?limit=${limit}`,
}

export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`)
  return (await res.json()) as T
}

export const getHealth = () => fetchJson<HealthResponse>(endpoints.health)
export const getGraph = () => fetchJson<GraphResponse>(endpoints.graph)
export const getWatchlist = () => fetchJson<WatchlistSubject[]>(endpoints.watchlist)

export interface EnrollResult {
  status: string
  subject_id: string
  has_face_vec: boolean
  has_body_vec: boolean
  known_associates: string[]
  warnings: string[]
}

export async function enrollSubject(form: FormData): Promise<EnrollResult> {
  const res = await fetch(endpoints.enroll, { method: 'POST', body: form })
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body?.detail ?? `Enroll failed (HTTP ${res.status})`)
  return body as EnrollResult
}

export async function deleteSubject(subjectId: string): Promise<void> {
  const res = await fetch(endpoints.subject(subjectId), { method: 'DELETE' })
  if (!res.ok) throw new Error(`Delete failed (HTTP ${res.status})`)
}
