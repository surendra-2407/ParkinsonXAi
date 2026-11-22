/**
 * ParticleUniverse.tsx
 * Global 3D particle background using React Three Fiber.
 * Renders floating neural-network-style particles and connections.
 */
import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Points, PointMaterial } from '@react-three/drei'
import * as THREE from 'three'

/* ── Floating particle cloud ── */
function NeuralParticles({ count = 1800 }: { count?: number }) {
  const ref = useRef<THREE.Points>(null!)

  const { positions, colors } = useMemo(() => {
    const positions = new Float32Array(count * 3)
    const colors = new Float32Array(count * 3)
    const palette = [
      new THREE.Color('#60a5fa'), // blue
      new THREE.Color('#22d3ee'), // cyan
      new THREE.Color('#a78bfa'), // violet
      new THREE.Color('#34d399'), // emerald
      new THREE.Color('#f472b6'), // pink
    ]
    for (let i = 0; i < count; i++) {
      // Spread across a wide field
      positions[i * 3]     = (Math.random() - 0.5) * 60
      positions[i * 3 + 1] = (Math.random() - 0.5) * 40
      positions[i * 3 + 2] = (Math.random() - 0.5) * 30
      const c = palette[Math.floor(Math.random() * palette.length)]
      colors[i * 3]     = c.r
      colors[i * 3 + 1] = c.g
      colors[i * 3 + 2] = c.b
    }
    return { positions, colors }
  }, [count])

  useFrame(({ clock }) => {
    if (!ref.current) return
    const t = clock.getElapsedTime()
    ref.current.rotation.y = t * 0.04
    ref.current.rotation.x = Math.sin(t * 0.02) * 0.08
  })

  return (
    <Points ref={ref} positions={positions} colors={colors} stride={3} frustumCulled={false}>
      <PointMaterial
        transparent
        vertexColors
        size={0.12}
        sizeAttenuation
        depthWrite={false}
        opacity={0.75}
      />
    </Points>
  )
}

/* ── Orbiting ring ── */
function OrbitRing({ radius = 14, color = '#60a5fa', speed = 0.3, tilt = 0 }: {
  radius?: number; color?: string; speed?: number; tilt?: number
}) {
  const ref = useRef<THREE.Mesh>(null!)
  useFrame(({ clock }) => {
    if (!ref.current) return
    ref.current.rotation.z = clock.getElapsedTime() * speed
  })
  return (
    <mesh ref={ref} rotation={[tilt, 0, 0]}>
      <torusGeometry args={[radius, 0.03, 8, 120]} />
      <meshBasicMaterial color={color} transparent opacity={0.18} />
    </mesh>
  )
}

/* ── Pulsing core sphere ── */
function CoreSphere() {
  const ref = useRef<THREE.Mesh>(null!)
  useFrame(({ clock }) => {
    if (!ref.current) return
    const s = 1 + Math.sin(clock.getElapsedTime() * 1.2) * 0.07
    ref.current.scale.setScalar(s)
  })
  return (
    <mesh ref={ref} position={[0, 0, -8]}>
      <sphereGeometry args={[2.2, 32, 32]} />
      <meshBasicMaterial color="#1e3a5f" transparent opacity={0.25} wireframe />
    </mesh>
  )
}

/* ── Exported wrapper ── */
export default function ParticleUniverse({ intensity = 1 }: { intensity?: number }) {
  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 0,
        pointerEvents: 'none',
      }}
    >
      <Canvas
        camera={{ position: [0, 0, 20], fov: 65 }}
        gl={{ antialias: false, alpha: true }}
        style={{ background: 'transparent' }}
      >
        <ambientLight intensity={0.3} />
        <NeuralParticles count={Math.round(1800 * intensity)} />
        <OrbitRing radius={18} color="#60a5fa" speed={0.15} tilt={0.4} />
        <OrbitRing radius={22} color="#a78bfa" speed={-0.1} tilt={-0.6} />
        <OrbitRing radius={12} color="#22d3ee" speed={0.22} tilt={1.1} />
        <CoreSphere />
      </Canvas>
    </div>
  )
}
