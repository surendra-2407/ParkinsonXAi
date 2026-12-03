import { useState, useEffect } from 'react'
import { useNavigate, Link, useLocation } from 'react-router-dom'
import { useAuth } from '../contexts/AuthContext'

export default function LoginPage() {
  const { login, isAuthenticated } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [showPassword, setShowPassword] = useState(false)
  const [focused, setFocused] = useState<'email' | 'password' | null>(null)

  const redirectMessage = location.state?.message

  useEffect(() => {
    if (isAuthenticated) {
      navigate('/analyze')
    }
  }, [isAuthenticated, navigate])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')
    setLoading(true)

    if (!email.trim() || !password.trim()) {
      setError('Please enter both email and password.')
      setLoading(false)
      return
    }

    const result = await login(email, password)
    setLoading(false)

    if (result.success) {
      navigate('/analyze')
    } else {
      setError(result.message || 'Invalid email or password. Please verify your credentials or register.')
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
      {/* Auth Card */}
      <div className="glass-card" style={{
        width: '100%',
        maxWidth: 420,
        padding: '38px 32px',
        borderRadius: 20,
        boxShadow: 'var(--shadow-lg)',
      }}>
        {/* Brand */}
        <div style={{ textAlign: 'center', marginBottom: 28 }}>
          <div style={{
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            width: 48,
            height: 48,
            borderRadius: 12,
            background: 'linear-gradient(135deg, #2563eb, #38bdf8)',
            boxShadow: '0 4px 16px rgba(37, 99, 235, 0.35)',
            marginBottom: 14,
            fontSize: 22,
          }}>
            🧠
          </div>
          <h1 style={{
            fontSize: '1.5rem',
            fontWeight: 800,
            color: 'var(--text-primary)',
            margin: 0,
            letterSpacing: '-0.02em',
          }}>
            Welcome Back
          </h1>
          <p style={{
            color: 'var(--text-secondary)',
            fontSize: '0.86rem',
            marginTop: 6,
            lineHeight: 1.5,
          }}>
            Sign in to access voice assessment &amp; clinical records
          </p>
        </div>

        {/* Protected route notice */}
        {redirectMessage && (
          <div style={{
            padding: '10px 14px',
            borderRadius: 10,
            background: 'var(--purple-dim)',
            border: '1px solid var(--border)',
            color: 'var(--purple)',
            fontSize: '0.82rem',
            fontWeight: 600,
            marginBottom: 18,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}>
            <span>🔒</span>
            <span>{redirectMessage}</span>
          </div>
        )}

        {/* Error message */}
        {error && (
          <div style={{
            padding: '10px 14px',
            borderRadius: 10,
            background: 'var(--negative-dim)',
            border: '1px solid rgba(239, 68, 68, 0.3)',
            color: 'var(--negative)',
            fontSize: '0.84rem',
            marginBottom: 18,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}>
            <span>⚠️</span>
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Email */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Email Address
            </label>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'email' ? '1px solid var(--text-accent)' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.6 }}>✉️</span>
              <input
                type="email"
                placeholder="name@example.com"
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

          {/* Password */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Password
            </label>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'password' ? '1px solid var(--text-accent)' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.6 }}>🔒</span>
              <input
                type={showPassword ? 'text' : 'password'}
                placeholder="Enter password"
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
                style={{
                  background: 'none',
                  border: 'none',
                  padding: 4,
                  cursor: 'pointer',
                  fontSize: 14,
                  opacity: 0.7,
                }}
              >
                {showPassword ? '🙈' : '👁️'}
              </button>
            </div>
          </div>

          {/* Submit Button */}
          <button
            type="submit"
            disabled={loading}
            className="btn-primary"
            style={{
              marginTop: 10,
              padding: '13px 20px',
              fontSize: '0.94rem',
              fontWeight: 700,
              justifyContent: 'center',
            }}
          >
            {loading ? 'Signing In...' : 'Sign In'}
          </button>
        </form>

        {/* Footer links */}
        <div style={{
          marginTop: 24,
          paddingTop: 18,
          borderTop: '1px solid var(--border)',
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
          textAlign: 'center',
          fontSize: '0.84rem',
          color: 'var(--text-muted)',
        }}>
          <div>
            Don't have an account?{' '}
            <Link to="/signup" style={{ color: 'var(--text-accent)', fontWeight: 600, textDecoration: 'none' }}>
              Create Account
            </Link>
          </div>
          <div>
            <Link to="/admin-login" style={{
              color: 'var(--purple-light)',
              textDecoration: 'none',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              fontSize: '0.82rem',
              fontWeight: 500,
            }}>
              🛡️ Administrator Access
            </Link>
          </div>
        </div>
      </div>
    </div>
  )
}
