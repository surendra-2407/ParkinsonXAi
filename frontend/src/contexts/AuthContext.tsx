import { createContext, useContext, useState, useEffect, type ReactNode } from 'react'
import axios from 'axios'
import { parkinsonApi } from '../api/parkinsonApi'

export interface User {
  id: string
  email: string
  name: string
  role: 'user' | 'admin'
  userRole?: string // e.g. Neurologist, Researcher, Patient, Student
  createdAt: string
}

export interface AuthResult {
  success: boolean
  message?: string
}

interface AuthContextType {
  user: User | null
  isAuthenticated: boolean
  isAdmin: boolean
  login: (email: string, password: string) => Promise<AuthResult>
  adminLogin: (email: string, password: string) => Promise<AuthResult>
  register: (name: string, email: string, password: string, userRole?: string) => Promise<AuthResult>
  logout: () => void
}

const AuthContext = createContext<AuthContextType>({
  user: null,
  isAuthenticated: false,
  isAdmin: false,
  login: async () => ({ success: false }),
  adminLogin: async () => ({ success: false }),
  register: async () => ({ success: false }),
  logout: () => {},
})

const STORAGE_KEY = 'parkinsonxai_auth_session'
const ADMIN_EMAIL = 'suripallapothu18@gmail.com'

interface SavedSession {
  user: User
  token: string
}

function loadSavedSession(): SavedSession | null {
  try {
    // Clear legacy demo localStorage keys so pre-fix sessions cannot bypass MongoDB auth
    localStorage.removeItem('parkinsonxai_auth')
    localStorage.removeItem('parkinsonxai_registered_users')

    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<SavedSession>
    if (!parsed?.user?.email || !parsed?.token) {
      localStorage.removeItem(STORAGE_KEY)
      return null
    }
    return { user: parsed.user, token: parsed.token }
  } catch {
    return null
  }
}

function extractErrorMessage(err: unknown, fallback: string): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (!err.response) return 'Cannot reach authentication server. Please ensure the backend is running.'
  }
  return fallback
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<SavedSession | null>(loadSavedSession)

  useEffect(() => {
    if (session) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(session))
    } else {
      localStorage.removeItem(STORAGE_KEY)
    }
  }, [session])

  // Verify any saved session token against MongoDB on app load
  useEffect(() => {
    if (!session?.token) return
    let cancelled = false
    parkinsonApi
      .authVerify(session.token)
      .then(res => {
        if (!cancelled && res.data) {
          setSession(prev => (prev ? { user: res.data, token: prev.token } : null))
        }
      })
      .catch(err => {
        if (cancelled) return
        if (axios.isAxiosError(err) && (err.response?.status === 401 || err.response?.status === 403)) {
          setSession(null)
        }
      })
    return () => {
      cancelled = true
    }
    // Run only once on mount for the initial restored session
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const register = async (
    name: string,
    email: string,
    password: string,
    userRole = 'Clinician'
  ): Promise<AuthResult> => {
    const cleanEmail = email.trim().toLowerCase()
    if (!name.trim()) return { success: false, message: 'Full name is required.' }
    if (!cleanEmail || !cleanEmail.includes('@')) return { success: false, message: 'Valid email is required.' }
    if (!password || password.length < 6) return { success: false, message: 'Password must be at least 6 characters.' }

    try {
      const res = await parkinsonApi.authRegister({
        name: name.trim(),
        email: cleanEmail,
        password,
        user_role: userRole,
      })
      setSession({ user: res.data.user, token: res.data.token })
      return { success: true }
    } catch (err) {
      return {
        success: false,
        message: extractErrorMessage(err, 'Registration failed. Please check your details.'),
      }
    }
  }

  const login = async (email: string, password: string): Promise<AuthResult> => {
    const cleanEmail = email.trim().toLowerCase()
    if (!cleanEmail || !password) {
      return { success: false, message: 'Please enter both email and password.' }
    }

    try {
      const res = await parkinsonApi.authLogin({ email: cleanEmail, password })
      setSession({ user: res.data.user, token: res.data.token })
      return { success: true }
    } catch (err) {
      return {
        success: false,
        message: extractErrorMessage(err, 'Invalid email or password. Please verify your credentials or create an account.'),
      }
    }
  }

  const adminLogin = async (email: string, password: string): Promise<AuthResult> => {
    const cleanEmail = email.trim().toLowerCase()
    if (!cleanEmail || !password) {
      return { success: false, message: 'Please provide both administrator email and password.' }
    }

    try {
      const res = await parkinsonApi.authAdminLogin({ email: cleanEmail, password })
      setSession({ user: res.data.user, token: res.data.token })
      return { success: true }
    } catch (err) {
      return {
        success: false,
        message: extractErrorMessage(err, 'Access denied. Invalid administrator credentials.'),
      }
    }
  }

  const logout = () => setSession(null)

  const user = session?.user ?? null
  const isAdmin =
    user !== null &&
    user.role === 'admin' &&
    user.email.toLowerCase() === ADMIN_EMAIL.toLowerCase()

  return (
    <AuthContext.Provider
      value={{
        user,
        isAuthenticated: user !== null,
        isAdmin,
        login,
        adminLogin,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  return useContext(AuthContext)
}
