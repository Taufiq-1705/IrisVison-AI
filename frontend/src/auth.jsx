import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api, setToken, getToken } from './api.js'

const Ctx = createContext(null)
export const useAuth = () => useContext(Ctx)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [faskes, setFaskes] = useState(null)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    const out = () => { setUser(null) }
    window.addEventListener('iris:unauth', out)
    if (getToken()) api('/api/me').then((d) => { setUser(d.user); setFaskes(d.faskes) }).catch(() => setToken(null)).finally(() => setReady(true))
    else setReady(true)
    return () => window.removeEventListener('iris:unauth', out)
  }, [])

  const login = useCallback(async (email, password) => {
    const d = await api('/api/auth/login', { method: 'POST', json: { email, password } })
    setToken(d.access_token); setUser(d.user); setFaskes(d.faskes)
    return d.user
  }, [])
  const logout = useCallback(async () => {
    try { await api('/api/auth/logout', { method: 'POST' }) } catch { /* abaikan */ }
    setToken(null); setUser(null)
  }, [])

  return <Ctx.Provider value={{ user, faskes, ready, login, logout, setUser }}>{children}</Ctx.Provider>
}
