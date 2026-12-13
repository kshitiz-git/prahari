import { useEffect, useState } from 'react'
import { endpoints } from '../api'

interface Props {
  cameraId: string
}

/**
 * MJPEG in an <img> (FRD.md § 3). Boxes and IDs are drawn server-side, so there
 * is no client-side vision code to go wrong on stage.
 */
export function LiveFeed({ cameraId }: Props) {
  const [attempt, setAttempt] = useState(0)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    setFailed(false)
  }, [cameraId, attempt])

  // A dropped MJPEG connection never recovers on its own — remount the <img>.
  useEffect(() => {
    if (!failed) return
    const retry = setTimeout(() => setAttempt((a) => a + 1), 3000)
    return () => clearTimeout(retry)
  }, [failed])

  return (
    <section className="panel panel-feed">
      <div className="panel-head">
        <h2>Live Feed · {cameraId}</h2>
        <span className="panel-note">annotated server-side</span>
      </div>
      <div className="feed-frame">
        {failed ? (
          <div className="feed-fallback">
            <strong>No video from the backend</strong>
            <span>{endpoints.stream(cameraId)}</span>
            <span className="muted">retrying…</span>
          </div>
        ) : (
          <img
            key={`${cameraId}-${attempt}`}
            src={`${endpoints.stream(cameraId)}?t=${attempt}`}
            alt={`Live annotated feed from ${cameraId}`}
            onError={() => setFailed(true)}
          />
        )}
      </div>
    </section>
  )
}
