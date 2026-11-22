import { useState, useEffect } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import { useAuth } from '../contexts/AuthContext'

export default function SignUpPage() {
  const { register, isAuthenticated } = useAuth()
  const navigate = useNavigate()

  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [userRole, setUserRole] = useState('Neurologist / Clinician')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [focused, setFocused] = useState<string | null>(null)

  useEffect(() => {
    if (isAuthenticated) {
      navigate('/analyze')
    }
  }, [isAuthenticated, navigate])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')

    if (!name.trim()) {
      setError('Please enter your full name.')
      return
    }
    if (!email.trim() || !email.includes('@')) {
      setError('Please provide a valid professional or personal email.')
      return
    }
    if (password.length < 6) {
      setError('Password must contain at least 6 characters.')
      return
    }
    if (password !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }

    setLoading(true)
    const result = await register(name, email, password, userRole)
    setLoading(false)

    if (result.success) {
      navigate('/analyze')
    } else {
      setError(result.message || 'Registration failed. Please check your details.')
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
      {/* Registration Card */}
      <div className="glass-card" style={{
        width: '100%',
        maxWidth: 480,
        padding: '36px 32px',
        borderRadius: 20,
        boxShadow: 'var(--shadow-lg)',
      }}>
        {/* Header */}
        <div style={{ textAlign: 'center', marginBottom: 26 }}>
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
            Create Your Account
          </h1>
          <p style={{
            color: 'var(--text-secondary)',
            fontSize: '0.86rem',
            marginTop: 6,
            lineHeight: 1.5,
          }}>
            Join ParkinsonXAI to access clinical voice analysis &amp; XAI diagnostics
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
          {/* Full Name */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Full Name
            </label>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'name' ? '1px solid var(--text-accent)' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.6 }}>👤</span>
              <input
                type="text"
                placeholder="Dr. Sarah Chen"
                value={name}
                onChange={e => setName(e.target.value)}
                onFocus={() => setFocused('name')}
                onBlur={() => setFocused(null)}
                style={fieldInputStyle}
                autoFocus
              />
            </div>
          </div>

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
                placeholder="sarah.chen@clinic.org"
                value={email}
                onChange={e => setEmail(e.target.value)}
                onFocus={() => setFocused('email')}
                onBlur={() => setFocused(null)}
                style={fieldInputStyle}
              />
            </div>
          </div>

          {/* Role with explanation */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
              <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                Account Role
              </label>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Personalizes diagnosis reports
              </span>
            </div>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'role' ? '1px solid var(--text-accent)' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.6 }}>🩺</span>
              <select
                value={userRole}
                onChange={e => setUserRole(e.target.value)}
                onFocus={() => setFocused('role')}
                onBlur={() => setFocused(null)}
                style={{
                  ...fieldInputStyle,
                  cursor: 'pointer',
                  backgroundColor: 'transparent',
                }}
              >
                <option value="Neurologist / Clinician" style={{ background: 'var(--bg-card)', color: 'var(--text-primary)' }}>Neurologist / Clinician</option>
                <option value="Medical Researcher" style={{ background: 'var(--bg-card)', color: 'var(--text-primary)' }}>Medical Researcher</option>
                <option value="Speech-Language Pathologist" style={{ background: 'var(--bg-card)', color: 'var(--text-primary)' }}>Speech-Language Pathologist</option>
                <option value="Patient / Caregiver" style={{ background: 'var(--bg-card)', color: 'var(--text-primary)' }}>Patient / Caregiver</option>
                <option value="Healthcare Student / Academic" style={{ background: 'var(--bg-card)', color: 'var(--text-primary)' }}>Healthcare Student / Academic</option>
              </select>
            </div>
          </div>

          {/* Password */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Password (min 6 characters)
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
                placeholder="Create a secure password"
                value={password}
                onChange={e => setPassword(e.target.value)}
                onFocus={() => setFocused('password')}
                onBlur={() => setFocused(null)}
                style={fieldInputStyle}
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

          {/* Confirm Password */}
          <div>
            <label style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Confirm Password
            </label>
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '0 14px',
              borderRadius: 10,
              background: 'var(--bg-secondary)',
              border: focused === 'confirm' ? '1px solid var(--text-accent)' : '1px solid var(--border)',
              transition: 'border-color 0.2s',
            }}>
              <span style={{ fontSize: 15, opacity: 0.6 }}>🔑</span>
              <input
                type={showPassword ? 'text' : 'password'}
                placeholder="Re-enter password"
                value={confirmPassword}
                onChange={e => setConfirmPassword(e.target.value)}
                onFocus={() => setFocused('confirm')}
                onBlur={() => setFocused(null)}
                style={fieldInputStyle}
              />
            </div>
          </div>

          {/* Submit */}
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
            {loading ? 'Creating Account...' : 'Create Account'}
          </button>
        </form>

        {/* Footer */}
        <div style={{
          marginTop: 24,
          paddingTop: 18,
          borderTop: '1px solid var(--border)',
          textAlign: 'center',
          fontSize: '0.84rem',
          color: 'var(--text-muted)',
        }}>
          Already have an account?{' '}
          <Link to="/login" style={{ color: 'var(--text-accent)', fontWeight: 600, textDecoration: 'none' }}>
            Sign In
          </Link>
        </div>
      </div>
    </div>
  )
}

const fieldInputStyle: React.CSSProperties = {
  flex: 1,
  padding: '12px 0',
  background: 'transparent',
  border: 'none',
  outline: 'none',
  fontSize: '0.88rem',
  color: 'var(--text-primary)',
  fontFamily: 'inherit',
}
