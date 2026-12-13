import type { AlertEvent } from '../types'

interface Props {
  alerts: AlertEvent[]
  newestAlertId: string | null
}

function clockOf(timestamp: string): string {
  const parsed = new Date(timestamp)
  return Number.isNaN(parsed.getTime()) ? timestamp : parsed.toLocaleTimeString()
}

export function AlertsPanel({ alerts, newestAlertId }: Props) {
  return (
    <section className="panel panel-alerts">
      <div className="panel-head">
        <h2>Watchlist Alerts</h2>
        <span className="panel-note">{alerts.length} in session</span>
      </div>
      <div className="scroll">
        {alerts.length === 0 && <p className="empty">No watchlist subject detected yet.</p>}
        {alerts.map((alert) => {
          const id = `${alert.track_id}-${alert.timestamp}`
          return (
            <article
              key={id}
              className={`alert threat-${alert.threat_level}${id === newestAlertId ? ' alert-new' : ''}`}
            >
              <div className="alert-top">
                <span className="alert-identity">{alert.identity}</span>
                <span className="alert-score">{(alert.confidence * 100).toFixed(0)}%</span>
              </div>
              <div className="alert-meta">
                <span className={`tag tag-${alert.threat_level}`}>{alert.threat_level}</span>
                <span className="tag tag-plain">{alert.modality ?? 'face'}</span>
                <span className="tag tag-plain">track {alert.track_id}</span>
                <span className="tag tag-plain">{alert.camera_id}</span>
                <span className="alert-time">{clockOf(alert.timestamp)}</span>
              </div>
              <p className="alert-message">{alert.message}</p>
            </article>
          )
        })}
      </div>
    </section>
  )
}
