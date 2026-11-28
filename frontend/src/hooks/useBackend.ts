import { useCallback, useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { SystemStatus } from '../lib/types'

/** Polls /api/status. `online` is false when the backend can't be reached. */
export function useSystemStatus(intervalMs = 5000) {
  const [status, setStatus] = useState<SystemStatus | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const s = await api.status()
      setStatus(s)
      setOnline(true)
      setError(null)
    } catch (e) {
      setOnline(false)
      setError((e as Error).message)
    }
  }, [])

  useEffect(() => {
    refresh()
    const id = window.setInterval(refresh, intervalMs)
    return () => window.clearInterval(id)
  }, [refresh, intervalMs])

  return { status, online, error, refresh }
}
