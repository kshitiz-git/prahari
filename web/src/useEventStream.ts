import { useEffect, useRef, useState } from 'react'
import type {
  AlertEvent,
  ConnectionState,
  DetectionEvent,
  PrahariEvent,
  StatsEvent,
  TrackRow,
} from './types'

const MAX_ALERTS = 50
const TRACK_TTL_MS = 8000 // a track that stopped updating has left the frame
const FLUSH_MS = 250 // events arrive at frame rate; repaint on a fixed beat instead

export interface EventStreamState {
  connection: ConnectionState
  stats: StatsEvent | null
  alerts: AlertEvent[]
  tracks: TrackRow[]
  newestAlertId: string | null
}

/**
 * One WebSocket drives the whole screen (FRD.md § 5).
 * Reconnects on drop, and buffers events so a 12 FPS feed does not re-render
 * the dashboard sixty times a second.
 */
export function useEventStream(url: string): EventStreamState {
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [stats, setStats] = useState<StatsEvent | null>(null)
  const [alerts, setAlerts] = useState<AlertEvent[]>([])
  const [tracks, setTracks] = useState<TrackRow[]>([])
  const [newestAlertId, setNewestAlertId] = useState<string | null>(null)

  const trackBuffer = useRef<Map<number, TrackRow>>(new Map())
  const alertBuffer = useRef<AlertEvent[]>([])
  const statsBuffer = useRef<StatsEvent | null>(null)
  const dirty = useRef(false)

  useEffect(() => {
    let socket: WebSocket | null = null
    let retry: ReturnType<typeof setTimeout> | null = null
    let attempts = 0
    let disposed = false

    const connect = () => {
      if (disposed) return
      setConnection('connecting')
      socket = new WebSocket(url)

      socket.onopen = () => {
        attempts = 0
        setConnection('open')
      }

      socket.onmessage = (event) => {
        let msg: PrahariEvent
        try {
          msg = JSON.parse(event.data)
        } catch {
          return
        }
        switch (msg.type) {
          case 'detection': {
            const det = msg as DetectionEvent
            trackBuffer.current.set(det.track_id, { ...det, lastSeen: Date.now() })
            dirty.current = true
            break
          }
          case 'alert': {
            alertBuffer.current = [msg as AlertEvent, ...alertBuffer.current].slice(0, MAX_ALERTS)
            dirty.current = true
            break
          }
          case 'stats': {
            statsBuffer.current = msg as StatsEvent
            dirty.current = true
            break
          }
        }
      }

      socket.onclose = () => {
        setConnection('closed')
        if (disposed) return
        attempts += 1
        const delay = Math.min(1000 * attempts, 5000)
        retry = setTimeout(connect, delay)
      }

      socket.onerror = () => socket?.close()
    }

    connect()

    const flush = setInterval(() => {
      const cutoff = Date.now() - TRACK_TTL_MS
      let pruned = false
      trackBuffer.current.forEach((row, id) => {
        if (row.lastSeen < cutoff) {
          trackBuffer.current.delete(id)
          pruned = true
        }
      })
      if (!dirty.current && !pruned) return
      dirty.current = false

      setTracks(
        [...trackBuffer.current.values()].sort((a, b) => {
          if (!!a.identity !== !!b.identity) return a.identity ? -1 : 1
          return b.lastSeen - a.lastSeen
        }),
      )
      setAlerts(alertBuffer.current)
      setNewestAlertId(
        alertBuffer.current[0]
          ? `${alertBuffer.current[0].track_id}-${alertBuffer.current[0].timestamp}`
          : null,
      )
      if (statsBuffer.current) setStats(statsBuffer.current)
    }, FLUSH_MS)

    return () => {
      disposed = true
      if (retry) clearTimeout(retry)
      clearInterval(flush)
      socket?.close()
    }
  }, [url])

  return { connection, stats, alerts, tracks, newestAlertId }
}
