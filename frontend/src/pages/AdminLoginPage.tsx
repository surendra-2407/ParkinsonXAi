import { useState, useEffect } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import { useAuth } from '../contexts/AuthContext'

export default function AdminLoginPage() {
  const { adminLogin, isAuthenticated, isAdmin } = useAuth()
  const navigate = useNavigate()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [showPassword, setShowPassword] = useState(false)
  const [focused, setFocused] = useState<'email' | 'password' | null>(null)

  useEffect(() => {
    if (isAuthenticated && isAdmin) {
      navigate('/admin')
    }
  }, [isAuthenticated, isAdmin, navigate])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')

    if (!email.trim() || !password.trim()) {
      setError('Please provide both administrator email and password.')
      return
    }

    setLoading(true)
    const result = await adminLogin(email, password)
    setLoading(false)

    if (result.success) {
      navigate('/admin')
    } else {
      setError(result.message || 'Access denied. Invalid administrator credentials.')
    }
  }

  return (
    <div style={{
      minHeight: '100vh',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      padding: '40px 16px',
      background: 'var(--bg-primary)',
      transition: 'background 0.3s ease',
    }}>
      {/* Admin Card */}
      <div className="glass-card" style={{
        width: '100%',
        maxWidth: 420,
        padding: '38px 32px',
        borderRadius: 20,
        boxShadow: 'var(--shadow-lg)',
        border: '1px solid rgba(124, 58, 237, 0.3)',
      }}>
        {/* Shield Logo */}
        <div style={{ textAlign: 'center', marginBottom: 28 }}>
          <div style={{
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            width: 52,
            height: 52,
            borderRadius: 14,
            background: 'linear-gradient(135deg, #7c3aed, #a855f7)',
            boxShadow: '0 4px 20px rgba(124, 58, 237, 0.45)',
            marginBottom: 14,
            fontSize: 24,
          }}>
            🛡️
          </div>
          <h1 style={{
            fontSize: '1.5rem',
            fontWeight: 800,
            color: 'var(--text-primary)',
            margin: 0,
            letterSpacing: '-0.02em',
          }}>
            Admin Portal Access
          </h1>
          <p style={{
            color: '#a855f7',
            fontSize: '0.84rem',
            marginTop: 6,
            fontWeight: 600,
          }}>
            Restricted to authorized system administrators
          </p>
        </div>

        {error && (
          <div style={{
            padding: '10px 14px',
            borderRadius: 10,
            background: 'var(--negative-dim)',
            border: '1px solid rgba(239, 68, 68, 0.3)',
            color: 'var(--negative)',
            fontSize: '0.84rem',
            marginBottom: 20,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}>
            <span>🚫</span>
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Admin Email */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Admin Email
            </label>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'email' ? '1px solid #a855f7' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.7 }}>✉️</span>
              <input
                type="email"
                placeholder="administrator@domain.com"
                value={email}
                onChange={e => setEmail(e.target.value)}
                onFocus={() => setFocused('email')}
                onBlur={() => setFocused(null)}
                autoFocus
                style={{
                  flex: 1,
                  padding: '12px 0',
                  background: 'transparent',
                  border: 'none',
                  outline: 'none',
                  fontSize: '0.88rem',
                  color: 'var(--text-primary)',
                  fontFamily: 'inherit',
                }}
              />
            </div>
          </div>

          {/* Admin Password */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Admin Password
            </label>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'password' ? '1px solid #a855f7' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.7 }}>🔒</span>
              <input
                type={showPassword ? 'text' : 'password'}
                placeholder="Enter admin password"
                value={password}
                onChange={e => setPassword(e.target.value)}
                onFocus={() => setFocused('password')}
                onBlur={() => setFocused(null)}
                style={{
                  flex: 1,
                  padding: '12px 0',
                  background: 'transparent',
                  border: 'none',
                  outline: 'none',
                  fontSize: '0.88rem',
                  color: 'var(--text-primary)',
                  fontFamily: 'inherit',
                }}
              />
              <button
                type="button"
                onClick={() => setShowPassword(!showPassword)}
                style={{ background: 'none', border: 'none', padding: 4, cursor: 'pointer', fontSize: 14, opacity: 0.7 }}
              >
                {showPassword ? '🙈' : '👁️'}
              </button>
            </div>
          </div>

          {/* Submit */}
          <button
            type="submit"
            disabled={loading}
            style={{
              marginTop: 10,
              padding: '13px 20px',
              borderRadius: 12,
              border: 'none',
              background: loading
                ? 'rgba(124, 58, 237, 0.4)'
                : 'linear-gradient(135deg, #7c3aed 0%, #9333ea 100%)',
              color: '#ffffff',
              fontSize: '0.94rem',
              fontWeight: 700,
              cursor: loading ? 'not-allowed' : 'pointer',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              gap: 8,
              boxShadow: '0 4px 18px rgba(124, 58, 237, 0.4)',
              transition: 'all 0.2s ease',
            }}
          >
            {loading ? 'Authenticating...' : 'Authorize & Access Admin Portal'}
          </button>
        </form>

        {/* Footer */}
        <div style={{
          marginTop: 24,
          paddingTop: 18,
          borderTop: '1px solid var(--border)',
          textAlign: 'center',
          fontSize: '0.84rem',
        }}>
          <Link to="/login" style={{ color: 'var(--text-secondary)', textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span>👤</span>
            <span>Return to User Sign In</span>
          </Link>
        </div>
      </div>
    </div>
  )
}
