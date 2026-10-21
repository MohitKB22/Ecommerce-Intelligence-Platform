import { afterEach, describe, expect, it } from 'vitest'
import { getToken, setToken } from '@/api/client'
import { readTokenClaims, rememberAdminEmail, restoreAdminSession } from '@/store/authHelpers'

function fakeJwt(claims: Record<string, unknown>): string {
  const encode = (value: unknown) =>
    btoa(JSON.stringify(value)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
  return `${encode({ alg: 'HS256', typ: 'JWT' })}.${encode(claims)}.signature`
}

const NOW = Date.UTC(2026, 9, 21, 12, 0, 0)
const inOneHour = Math.floor(NOW / 1000) + 3600

afterEach(() => {
  setToken(null)
  rememberAdminEmail(null)
})

describe('admin session restore', () => {
  it('reads claims from a URL-safe base64 JWT payload', () => {
    expect(readTokenClaims(fakeJwt({ role: 'admin', exp: inOneHour, note: '??>>' }))).toMatchObject({
      role: 'admin',
      exp: inOneHour,
    })
    expect(readTokenClaims('not-a-token')).toBeNull()
  })

  it('restores a valid admin token after a reload', () => {
    setToken(fakeJwt({ role: 'admin', exp: inOneHour }))
    rememberAdminEmail('admin@example.com')
    expect(restoreAdminSession(NOW)).toEqual({ email: 'admin@example.com' })
  })

  it('drops an expired admin token', () => {
    setToken(fakeJwt({ role: 'admin', exp: Math.floor(NOW / 1000) - 1 }))
    expect(restoreAdminSession(NOW)).toBeNull()
    expect(getToken()).toBeNull()
  })

  it('does not treat a shopper token as admin', () => {
    setToken(fakeJwt({ role: 'user', exp: inOneHour }))
    expect(restoreAdminSession(NOW)).toBeNull()
  })

  it('returns null when nobody signed in', () => {
    expect(restoreAdminSession(NOW)).toBeNull()
  })
})
