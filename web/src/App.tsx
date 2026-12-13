import { useCallback, useEffect, useState } from 'react'
import { endpoints, getGraph, getHealth, getWatchlist } from './api'
import { AlertsPanel } from './components/AlertsPanel'
import { DetectionsTable } from './components/DetectionsTable'
import { LiveFeed } from './components/LiveFeed'
import { NetworkGraph } from './components/NetworkGraph'
import { StatCards } from './components/StatCards'
import { TopBar } from './components/TopBar'
import { WatchlistPanel } from './components/WatchlistPanel'
import type { GraphResponse, HealthResponse, WatchlistSubject } from './types'
import { useEventStream } from './useEventStream'

const GRAPH_POLL_MS = 4000 // the graph changes slowly (FRD.md § 5)
const HEALTH_POLL_MS = 5000

export default function App() {
  const { connection, stats, alerts, tracks, newestAlertId } = useEventStream(endpoints.wsEvents)
  const [graph, setGraph] = useState<GraphResponse>({ nodes: [], edges: [] })
  const [watchlist, setWatchlist] = useState<WatchlistSubject[]>([])
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [backendError, setBackendError] = useState<string | null>(null)

  const refreshGraph = useCallback(async () => {
    try {
      setGraph(await getGraph())
    } catch (error) {
      setBackendError((error as Error).message)
    }
  }, [])

  const refreshWatchlist = useCallback(async () => {
    try {
      setWatchlist(await getWatchlist())
    } catch (error) {
      setBackendError((error as Error).message)
    }
  }, [])

  useEffect(() => {
    const poll = async () => {
      try {
        setHealth(await getHealth())
        setBackendError(null)
      } catch (error) {
        setBackendError((error as Error).message)
      }
    }
    poll()
    const timer = setInterval(poll, HEALTH_POLL_MS)
    return () => clearInterval(timer)
  }, [])

  useEffect(() => {
    refreshGraph()
    const timer = setInterval(refreshGraph, GRAPH_POLL_MS)
    return () => clearInterval(timer)
  }, [refreshGraph])

  useEffect(() => {
    refreshWatchlist()
  }, [refreshWatchlist])

  const cameraId = health?.camera_id ?? 'cam1'

  return (
    <div className="app">
      <TopBar connection={connection} health={health} stats={stats} />

      {backendError && (
        <div className="banner">
          Backend unreachable at {endpoints.base} — {backendError}
        </div>
      )}
      {health?.mode === 'demo' && (
        <div className="banner banner-warn">
          Simulated feed: {health.mode_reason}. Events follow the scripted rehearsal, not live
          inference.
        </div>
      )}

      <main className="layout">
        <div className="column column-main">
          <LiveFeed cameraId={cameraId} />
          <DetectionsTable tracks={tracks} />
        </div>

        <div className="column column-side">
          <StatCards stats={stats} />
          <AlertsPanel alerts={alerts} newestAlertId={newestAlertId} />
          <NetworkGraph graph={graph} />
        </div>
      </main>

      <WatchlistPanel
        subjects={watchlist}
        onChanged={() => {
          refreshWatchlist()
          refreshGraph()
        }}
      />
    </div>
  )
}
