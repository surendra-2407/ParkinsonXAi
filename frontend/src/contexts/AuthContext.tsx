import { createContext, useContext, useState, useEffect, type ReactNode } from 'react'

export interface User {
  id: string
  email: string
  name: string
  role: 'user' | 'admin'
  userRole?: string // e.g. Neurologist, Researcher, Patient, Student
  createdAt: string
}

interface RegisterResult {
  success: boolean
  message?: string
}

interface AuthContextType {
  user: User | null
  isAuthenticated: boolean
  isAdmin: boolean
  login: (email: string, password: string) => Promise<boolean>
  adminLogin: (email: string, password: string) => Promise<boolean>
  register: (name: string, email: string, password: string, userRole?: string) => Promise<RegisterResult>
  logout: () => void
}

const AuthContext = createContext<AuthContextType>({
  user: null,
  isAuthenticated: false,
  isAdmin: false,
  login: async () => false,
  adminLogin: async () => false,
  register: async () => ({ success: false }),
  logout: () => {},
})

const STORAGE_KEY = 'parkinsonxai_auth'
const REGISTERED_USERS_KEY = 'parkinsonxai_registered_users'

// Strictly authorized Admin configuration
const ADMIN_CONFIG = {
  email: 'suripallapothu18@gmail.com',
  password: 'Suri@9182',
  name: 'Suri (Administrator)',
}

interface StoredAccount {
  name: string
  email: string
  password: string
  userRole: string
  createdAt: string
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY)
      return saved ? JSON.parse(saved) : null
    } catch {
      return null
    }
  })

  useEffect(() => {
    if (user) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(user))
    } else {
      localStorage.removeItem(STORAGE_KEY)
    }
  }, [user])

  const getStoredAccounts = (): Record<string, StoredAccount> => {
    try {
      const data = localStorage.getItem(REGISTERED_USERS_KEY)
      return data ? JSON.parse(data) : {}
    } catch {
      return {}
    }
  }

  const register = async (name: string, email: string, password: string, userRole = 'Clinician'): Promise<RegisterResult> => {
    const cleanEmail = email.trim().toLowerCase()
    if (!name.trim()) return { success: false, message: 'Name is required' }
    if (!cleanEmail || !cleanEmail.includes('@')) return { success: false, message: 'Valid email is required' }
    if (!password || password.length < 6) return { success: false, message: 'Password must be at least 6 characters' }

    if (cleanEmail === ADMIN_CONFIG.email.toLowerCase()) {
      return { success: false, message: 'This email is reserved for system administration' }
    }

    const accounts = getStoredAccounts()
    if (accounts[cleanEmail]) {
      return { success: false, message: 'An account with this email already exists. Please sign in.' }
    }

    const newAccount: StoredAccount = {
      name: name.trim(),
      email: cleanEmail,
      password: password,
      userRole,
      createdAt: new Date().toISOString(),
    }

    accounts[cleanEmail] = newAccount
    localStorage.setItem(REGISTERED_USERS_KEY, JSON.stringify(accounts))

    // Auto-login upon registration
    const sessionUser: User = {
      id: `usr_${Date.now()}`,
      email: cleanEmail,
      name: newAccount.name,
      role: 'user',
      userRole: newAccount.userRole,
      createdAt: newAccount.createdAt,
    }
    setUser(sessionUser)
    return { success: true }
  }

  const login = async (email: string, password: string): Promise<boolean> => {
    const cleanEmail = email.trim().toLowerCase()
    const accounts = getStoredAccounts()

    // 1. Check registered accounts
    const account = accounts[cleanEmail]
    if (account && account.password === password) {
      setUser({
        id: `usr_${cleanEmail.replace(/[^a-zA-Z0-9]/g, '_')}`,
        email: cleanEmail,
        name: account.name,
        role: 'user',
        userRole: account.userRole,
        createdAt: account.createdAt,
      })
      return true
    }

    // 2. Allow general login for quick demo access with any password >= 4 chars
    if (cleanEmail && password.length >= 4) {
      setUser({
        id: `usr_${Date.now()}`,
        email: cleanEmail,
        name: cleanEmail.split('@')[0],
        role: 'user',
        userRole: 'Healthcare Professional',
        createdAt: new Date().toISOString(),
      })
      return true
    }

    return false
  }

  const adminLogin = async (email: string, password: string): Promise<boolean> => {
    const cleanEmail = email.trim().toLowerCase()
    // STRICT CHECK: Only suripallapothu18@gmail.com and password Suri@9182 can access admin
    if (cleanEmail === ADMIN_CONFIG.email.toLowerCase() && password === ADMIN_CONFIG.password) {
      const adminUser: User = {
        id: 'adm_suri_root',
        email: ADMIN_CONFIG.email,
        name: ADMIN_CONFIG.name,
        role: 'admin',
        createdAt: new Date().toISOString(),
      }
      setUser(adminUser)
      return true
    }
    return false
  }

  const logout = () => setUser(null)

  // Verify isAdmin dynamically based on exact email and role
  const isAdmin = user !== null && user.role === 'admin' && user.email.toLowerCase() === ADMIN_CONFIG.email.toLowerCase()

  return (
    <AuthContext.Provider value={{
      user,
      isAuthenticated: user !== null,
      isAdmin,
      login,
      adminLogin,
      register,
      logout,
    }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  return useContext(AuthContext)
}
