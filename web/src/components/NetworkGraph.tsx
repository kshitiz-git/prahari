import { useEffect, useRef } from 'react'
import { DataSet, Network } from 'vis-network/standalone'
import type { GraphResponse, ThreatLevel } from '../types'

interface Props {
  graph: GraphResponse
}

const THREAT_COLORS: Record<ThreatLevel, { bg: string; border: string }> = {
  high: { bg: '#7f1d1d', border: '#ef4444' },
  medium: { bg: '#78350f', border: '#f59e0b' },
  low: { bg: '#14532d', border: '#22c55e' },
}

const edgeKey = (from: string, to: string, relation: string) => `${from}|${to}|${relation}`

export function NetworkGraph({ graph }: Props) {
  const container = useRef<HTMLDivElement | null>(null)
  const nodes = useRef(new DataSet<any>([]))
  const edges = useRef(new DataSet<any>([]))
  const network = useRef<Network | null>(null)

  // Build the canvas once — rebuilding it on every poll would reset the layout.
  useEffect(() => {
    if (!container.current) return
    network.current = new Network(
      container.current,
      { nodes: nodes.current, edges: edges.current },
      {
        nodes: {
          shape: 'dot',
          size: 16,
          font: { color: '#e2e8f0', size: 13, face: 'Inter, system-ui, sans-serif' },
          borderWidth: 2,
        },
        edges: {
          color: { color: '#475569', highlight: '#94a3b8' },
          smooth: { enabled: true, type: 'dynamic', roundness: 0.5 },
          width: 2,
        },
        physics: {
          stabilization: { iterations: 120 },
          barnesHut: { gravitationalConstant: -6000, springLength: 130 },
        },
        interaction: { hover: true, tooltipDelay: 120 },
      },
    )
    return () => {
      network.current?.destroy()
      network.current = null
    }
  }, [])

  // Diff the new graph into the existing datasets so the layout stays put.
  useEffect(() => {
    const nextNodes = graph.nodes.map((node) => {
      const palette = THREAT_COLORS[node.threat_level] ?? THREAT_COLORS.low
      return {
        id: node.id,
        label: node.label,
        title: `${node.label} · ${node.threat_level} threat`,
        color: { background: palette.bg, border: palette.border },
        size: node.threat_level === 'high' ? 22 : 16,
      }
    })
    const nextEdges = graph.edges.map((edge) => ({
      id: edgeKey(edge.from, edge.to, edge.relation),
      from: edge.from,
      to: edge.to,
      title: edge.relation.replace('_', ' '),
      dashes: edge.relation === 'seen_together',
      color: { color: edge.relation === 'known_associate' ? '#6366f1' : '#475569' },
    }))

    const liveNodeIds = new Set(nextNodes.map((n) => n.id))
    const liveEdgeIds = new Set(nextEdges.map((e) => e.id))
    nodes.current.getIds().forEach((id) => {
      if (!liveNodeIds.has(id as string)) nodes.current.remove(id)
    })
    edges.current.getIds().forEach((id) => {
      if (!liveEdgeIds.has(id as string)) edges.current.remove(id)
    })
    nodes.current.update(nextNodes)
    edges.current.update(nextEdges)
  }, [graph])

  return (
    <section className="panel panel-graph">
      <div className="panel-head">
        <h2>Criminal Network</h2>
        <span className="panel-note">
          {graph.nodes.length} subjects · {graph.edges.length} links
        </span>
      </div>
      <div className="graph-canvas" ref={container} />
      <div className="graph-legend">
        <span>
          <i className="legend-line solid" /> known associate
        </span>
        <span>
          <i className="legend-line dashed" /> seen together
        </span>
        <span>
          <i className="legend-dot high" /> high
        </span>
        <span>
          <i className="legend-dot medium" /> medium
        </span>
        <span>
          <i className="legend-dot low" /> low
        </span>
      </div>
    </section>
  )
}
