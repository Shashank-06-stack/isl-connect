import type { ReactNode } from 'react'

export type Tone = 'neutral' | 'success' | 'warning' | 'danger' | 'info' | 'accent'

export function Pill({ tone = 'neutral', children, dot = true, title }: { tone?: Tone; children: ReactNode; dot?: boolean; title?: string }) {
  return (
    <span className={`pill pill-${tone}`} title={title}>
      {dot && <span className="pill-dot" />}
      {children}
    </span>
  )
}

export function Card({ title, icon, actions, children, className = '', subtitle }: {
  title?: ReactNode; icon?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; subtitle?: ReactNode
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <div className="card-title">
            {icon && <span className="card-icon">{icon}</span>}
            <div>
              <h3>{title}</h3>
              {subtitle && <p className="card-sub">{subtitle}</p>}
            </div>
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

export function Meter({ value, threshold, label }: { value: number; threshold?: number; label?: string }) {
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100)
  const tone = threshold !== undefined ? (value >= threshold ? 'success' : value >= threshold * 0.7 ? 'warning' : 'neutral') : 'accent'
  return (
    <div className="meter" aria-label={label ?? 'confidence'} role="meter" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <div className={`meter-fill meter-${tone}`} style={{ width: `${pct}%` }} />
      {threshold !== undefined && <div className="meter-threshold" style={{ left: `${threshold * 100}%` }} title={`threshold ${Math.round(threshold * 100)}%`} />}
    </div>
  )
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      {icon && <div className="empty-icon">{icon}</div>}
      <p className="empty-title">{title}</p>
      {children && <div className="empty-body">{children}</div>}
    </div>
  )
}

export function Banner({ tone = 'info', icon, children }: { tone?: Tone; icon?: ReactNode; children: ReactNode }) {
  return (
    <div className={`banner banner-${tone}`} role={tone === 'danger' ? 'alert' : 'status'}>
      {icon && <span className="banner-icon">{icon}</span>}
      <div>{children}</div>
    </div>
  )
}
