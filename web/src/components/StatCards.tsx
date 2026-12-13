import type { StatsEvent } from '../types'

interface Props {
  stats: StatsEvent | null
}

interface Card {
  label: string
  value: string
  tone?: 'alert' | 'muted'
  hint: string
}

export function StatCards({ stats }: Props) {
  const cards: Card[] = [
    {
      label: 'In frame',
      value: stats ? String(stats.people_in_frame) : '—',
      hint: 'People currently tracked',
    },
    {
      label: 'Watchlist hits',
      value: stats ? String(stats.watchlist_hits) : '—',
      tone: stats && stats.watchlist_hits > 0 ? 'alert' : undefined,
      hint: 'Confirmed matches in frame',
    },
    {
      label: 'Unknown',
      value: stats ? String(stats.unknown_count) : '—',
      tone: 'muted',
      hint: 'Tracked but not identified',
    },
    {
      label: 'Alerts today',
      value: stats?.alerts_today != null ? String(stats.alerts_today) : '—',
      hint: 'Counted from the event log',
    },
  ]

  return (
    <div className="stat-grid">
      {cards.map((card) => (
        <div key={card.label} className={`stat-card${card.tone ? ` stat-${card.tone}` : ''}`} title={card.hint}>
          <span className="stat-label">{card.label}</span>
          <span className="stat-value">{card.value}</span>
        </div>
      ))}
    </div>
  )
}
