// Mirrors the API contract in TDR.md § 7. If a field is not here, it does not
// exist — ask the backend owner rather than inventing one.

export type ThreatLevel = 'low' | 'medium' | 'high'
export type Modality = 'face' | 'body' | 'none'

export interface DetectionEvent {
  type: 'detection'
  camera_id: string
  track_id: number
  bbox: [number, number, number, number] // x, y, w, h
  identity: string | null
  confidence: number | null
  modality: Modality
  threat_level: ThreatLevel | null
  timestamp: string
}

export interface AlertEvent {
  type: 'alert'
  camera_id: string
  track_id: number
  identity: string
  confidence: number
  threat_level: ThreatLevel
  message: string
  subject_id?: string | null
  modality?: Modality
  timestamp: string
}

export interface StatsEvent {
  type: 'stats'
  camera_id: string
  people_in_frame: number
  watchlist_hits: number
  unknown_count: number
  fps: number
  alerts_today?: number
  timestamp: string
}

export type PrahariEvent = DetectionEvent | AlertEvent | StatsEvent

export interface GraphNode {
  id: string
  label: string
  threat_level: ThreatLevel
}

export interface GraphEdge {
  from: string
  to: string
  relation: 'known_associate' | 'seen_together'
}

export interface GraphResponse {
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export interface WatchlistSubject {
  subject_id: string
  name: string
  threat_level: ThreatLevel
  known_associates: string[]
  has_face_vec: boolean
  has_body_vec: boolean
  enrolled_at?: string | null
}

export interface HealthResponse {
  status: string
  gpu: string
  fps: number
  mode: 'live' | 'demo' | 'starting'
  mode_reason: string
  camera_id: string
  models: {
    detector: boolean
    face: boolean
    body_reid: boolean
    errors: Record<string, string>
  }
  subjects_enrolled: number
  ws_clients: number
  timestamp: string
}

/** A detections-table row: the latest detection per track_id. */
export interface TrackRow extends DetectionEvent {
  lastSeen: number
}

export type ConnectionState = 'connecting' | 'open' | 'closed'
