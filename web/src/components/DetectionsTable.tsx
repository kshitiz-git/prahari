import type { TrackRow } from '../types'

interface Props {
  tracks: TrackRow[]
}

/** Rows are keyed by track_id, so a moving person updates in place (FRD.md § 5). */
export function DetectionsTable({ tracks }: Props) {
  return (
    <section className="panel panel-detections">
      <div className="panel-head">
        <h2>Active Detections</h2>
        <span className="panel-note">{tracks.length} tracked</span>
      </div>
      <div className="scroll">
        <table className="table">
          <thead>
            <tr>
              <th>Track</th>
              <th>Identity</th>
              <th>Confidence</th>
              <th>Modality</th>
              <th>Threat</th>
              <th>Box (x, y, w, h)</th>
            </tr>
          </thead>
          <tbody>
            {tracks.length === 0 && (
              <tr>
                <td colSpan={6} className="empty">
                  Nobody in frame.
                </td>
              </tr>
            )}
            {tracks.map((row) => (
              <tr key={row.track_id} className={row.identity ? `row-${row.threat_level ?? 'low'}` : ''}>
                <td className="mono">{row.track_id}</td>
                <td>{row.identity ?? <span className="muted">Unknown</span>}</td>
                <td className="mono">
                  {row.confidence != null ? `${(row.confidence * 100).toFixed(0)}%` : '—'}
                </td>
                <td>
                  {row.modality === 'none' ? (
                    <span className="muted">—</span>
                  ) : (
                    <span className="tag tag-plain">{row.modality}</span>
                  )}
                </td>
                <td>
                  {row.threat_level ? (
                    <span className={`tag tag-${row.threat_level}`}>{row.threat_level}</span>
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
                <td className="mono muted">{row.bbox.map((v) => Math.round(v)).join(', ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
