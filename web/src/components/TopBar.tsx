import type { ConnectionState, HealthResponse, StatsEvent } from '../types'

interface Props {
  connection: ConnectionState
  health: HealthResponse | null
  stats: StatsEvent | null
}

const CONNECTION_LABEL: Record<ConnectionState, string> = {
  open: 'LIVE',
  connecting: 'CONNECTING',
  closed: 'OFFLINE',
}

export function TopBar({ connection, health, stats }: Props) {
  const fps = stats?.fps ?? health?.fps ?? 0
  const demo = health?.mode === 'demo'

  return (
    <header className="topbar">
      <div className="topbar-brand">
        <span className="topbar-mark">PRAHARI</span>
        <span className="topbar-sub">Border Surveillance Command Center</span>
      </div>

      <div className="topbar-status">
        {demo && (
          <span className="pill pill-warn" title={health?.mode_reason}>
            SIMULATED FEED
          </span>
        )}
        {health?.mode === 'live' && <span className="pill pill-ok">LIVE INFERENCE</span>}
        <span className={`pill pill-conn pill-${connection}`}>
          <i className="dot" />
          {CONNECTION_LABEL[connection]}
        </span>
        <span className="pill">CAM {health?.camera_id ?? '—'}</span>
        <span className="pill">FPS {fps.toFixed(1)}</span>
        <span className="pill" title="GPU reported by the backend">
          {health?.gpu ?? '—'}
        </span>
      </div>
    </header>
  )
}
