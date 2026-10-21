/** Split out so UserContext.tsx stays a pure component module (fast-refresh safe). */
import { getToken, setToken } from '@/api/client'
import { login } from '@/api/endpoints'

export { login }
export const setTokenSafe = (token: string | null): void => setToken(token)

const ADMIN_EMAIL_KEY = 'eci.adminEmail'

function storage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage : null
  } catch {
    return null
  }
}

/** Reads a JWT's claims without verifying it; the API verifies every request. */
export function readTokenClaims(token: string): { role?: string; exp?: number } | null {
  const payload = token.split('.')[1]
  if (!payload) return null
  try {
    const base64 = payload.replace(/-/g, '+').replace(/_/g, '/')
    return JSON.parse(atob(base64.padEnd(Math.ceil(base64.length / 4) * 4, '='))) as {
      role?: string
      exp?: number
    }
  } catch {
    return null
  }
}

/**
 * The admin session kept in this tab's sessionStorage, so a page reload does not
 * drop an administrator back to the sign-in form while their token is still valid.
 * An expired or non-admin token is discarded.
 */
export function restoreAdminSession(now: number = Date.now()): { email: string | null } | null {
  const token = getToken()
  if (!token) return null
  const claims = readTokenClaims(token)
  if (!claims || claims.role !== 'admin' || (claims.exp !== undefined && claims.exp * 1000 <= now)) {
    if (claims?.role === 'admin') setToken(null)
    return null
  }
  return { email: storage()?.getItem(ADMIN_EMAIL_KEY) ?? null }
}

export function rememberAdminEmail(email: string | null): void {
  const store = storage()
  if (!store) return
  if (email) store.setItem(ADMIN_EMAIL_KEY, email)
  else store.removeItem(ADMIN_EMAIL_KEY)
}
