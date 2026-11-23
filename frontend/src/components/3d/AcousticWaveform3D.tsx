import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { useTheme } from '../../contexts/ThemeContext'

/* ── Flowing Neural Particle Stream ── */
function NeuralParticles({ isDark }: { isDark: boolean }) {
  const ref = useRef<THREE.Points>(null!)
  const COUNT = 1800

  const { positions, speeds, offsets, colorArr } = useMemo(() => {
    const pos = new Float32Array(COUNT * 3)
    const spd = new Float32Array(COUNT)
    const off = new Float32Array(COUNT)
    const col = new Float32Array(COUNT * 3)

    const palette = isDark
      ? [
          new THREE.Color('#7c3aed'), // violet
          new THREE.Color('#06b6d4'), // cyan
          new THREE.Color('#10b981'), // emerald
          new THREE.Color('#818cf8'), // indigo
          new THREE.Color('#f472b6'), // pink
        ]
      : [
          new THREE.Color('#4f46e5'),
          new THREE.Color('#0284c7'),
          new THREE.Color('#059669'),
          new THREE.Color('#7c3aed'),
          new THREE.Color('#db2777'),
        ]

    for (let i = 0; i < COUNT; i++) {
      // Spread across a wide ellipsoid
      const theta = Math.random() * Math.PI * 2
      const phi = Math.acos(2 * Math.random() - 1)
      const r = 8 + Math.random() * 10

      pos[i * 3]     = r * Math.sin(phi) * Math.cos(theta)
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta) * 0.55
      pos[i * 3 + 2] = r * Math.cos(phi) * 0.7

      spd[i] = 0.1 + Math.random() * 0.4
      off[i] = Math.random() * Math.PI * 2

      const c = palette[Math.floor(Math.random() * palette.length)]
      col[i * 3]     = c.r
      col[i * 3 + 1] = c.g
      col[i * 3 + 2] = c.b
    }
    return { positions: pos, speeds: spd, offsets: off, colorArr: col }
  }, [isDark])

  useFrame(({ clock, pointer }) => {
    if (!ref.current) return
    const t = clock.getElapsedTime()
    const posAttr = ref.current.geometry.attributes.position as THREE.BufferAttribute
    const arr = posAttr.array as Float32Array

    for (let i = 0; i < COUNT; i++) {
      const baseX = positions[i * 3]
      const baseY = positions[i * 3 + 1]
      const baseZ = positions[i * 3 + 2]

      const wave = Math.sin(t * speeds[i] + offsets[i]) * 0.4
      const swirl = Math.cos(t * speeds[i] * 0.5 + offsets[i]) * 0.25

      arr[i * 3]     = baseX + swirl + pointer.x * 0.3
      arr[i * 3 + 1] = baseY + wave  + pointer.y * 0.2
      arr[i * 3 + 2] = baseZ + swirl * 0.5
    }
    posAttr.needsUpdate = true

    // Slow whole-field drift
    ref.current.rotation.y = t * 0.04
    ref.current.rotation.x = Math.sin(t * 0.02) * 0.08
  })

  const posGeom = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(positions.slice(), 3))
    g.setAttribute('color',    new THREE.BufferAttribute(colorArr, 3))
    return g
  }, [positions, colorArr])

  return (
    <points ref={ref} geometry={posGeom}>
      <pointsMaterial
        size={isDark ? 0.065 : 0.055}
        vertexColors
        transparent
        opacity={isDark ? 0.85 : 0.7}
        sizeAttenuation
        depthWrite={false}
      />
    </points>
  )
}

/* ── Glowing Core Orbs (pulsing brain nodes) ── */
function GlowOrbs({ isDark }: { isDark: boolean }) {
  const groupRef = useRef<THREE.Group>(null!)

  const orbs = useMemo(() => [
    { pos: [0, 0, -2] as [number, number, number],      color: isDark ? '#7c3aed' : '#4f46e5', scale: 1.0 },
    { pos: [-4.5, 1.5, -3] as [number, number, number], color: isDark ? '#06b6d4' : '#0284c7', scale: 0.65 },
    { pos: [4.0, -1.2, -2] as [number, number, number], color: isDark ? '#10b981' : '#059669', scale: 0.55 },
    { pos: [-2.5, -2.5, -1] as [number, number, number],color: isDark ? '#818cf8' : '#6366f1', scale: 0.45 },
    { pos: [3.0, 2.5, -4] as [number, number, number],  color: isDark ? '#f472b6' : '#ec4899', scale: 0.40 },
    { pos: [-5.5, -0.5, -5] as [number, number, number],color: isDark ? '#38bdf8' : '#0ea5e9', scale: 0.35 },
  ], [isDark])

  useFrame(({ clock }) => {
    if (!groupRef.current) return
    const t = clock.getElapsedTime()
    groupRef.current.children.forEach((child, i) => {
      const pulse = 1 + Math.sin(t * (0.6 + i * 0.15) + i) * 0.18
      child.scale.setScalar(orbs[i].scale * pulse)
    })
  })

  return (
    <group ref={groupRef}>
      {orbs.map((orb, i) => (
        <mesh key={i} position={orb.pos}>
          <sphereGeometry args={[1, 20, 20]} />
          <meshStandardMaterial
            color={orb.color}
            emissive={orb.color}
            emissiveIntensity={isDark ? 2.2 : 1.4}
            transparent
            opacity={isDark ? 0.22 : 0.15}
            roughness={0}
            metalness={0.1}
          />
        </mesh>
      ))}
    </group>
  )
}

/* ── Neural Connection Lines ── */
function NeuralConnections({ isDark }: { isDark: boolean }) {
  const lineRef = useRef<THREE.LineSegments>(null!)

  const { geometry } = useMemo(() => {
    const nodes: [number, number, number][] = []
    for (let i = 0; i < 40; i++) {
      nodes.push([
        (Math.random() - 0.5) * 18,
        (Math.random() - 0.5) * 10,
        (Math.random() - 0.5) * 6,
      ])
    }

    const positions: number[] = []
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[i][0] - nodes[j][0]
        const dy = nodes[i][1] - nodes[j][1]
        const dz = nodes[i][2] - nodes[j][2]
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz)
        if (dist < 6) {
          positions.push(...nodes[i], ...nodes[j])
        }
      }
    }

    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3))
    return { geometry: geo }
  }, [])

  useFrame(({ clock }) => {
    if (!lineRef.current) return
    const t = clock.getElapsedTime()
    lineRef.current.rotation.y = t * 0.025
    lineRef.current.rotation.x = Math.sin(t * 0.018) * 0.12
    const mat = lineRef.current.material as THREE.LineBasicMaterial
    mat.opacity = isDark
      ? 0.12 + Math.sin(t * 0.8) * 0.06
      : 0.08 + Math.sin(t * 0.8) * 0.04
  })

  return (
    <lineSegments ref={lineRef} geometry={geometry}>
      <lineBasicMaterial
        color={isDark ? '#818cf8' : '#4f46e5'}
        transparent
        opacity={0.14}
        depthWrite={false}
      />
    </lineSegments>
  )
}

/* ── Outer Ring Halo ── */
function RingHalo({ isDark }: { isDark: boolean }) {
  const ringRef = useRef<THREE.Mesh>(null!)

  useFrame(({ clock }) => {
    if (!ringRef.current) return
    const t = clock.getElapsedTime()
    ringRef.current.rotation.x = Math.PI / 2 + Math.sin(t * 0.3) * 0.15
    ringRef.current.rotation.z = t * 0.08
    const mat = ringRef.current.material as THREE.MeshBasicMaterial
    mat.opacity = 0.08 + Math.sin(t * 0.6) * 0.04
  })

  return (
    <mesh ref={ringRef} position={[0, 0, -3]}>
      <torusGeometry args={[7, 0.03, 8, 120]} />
      <meshBasicMaterial
        color={isDark ? '#7c3aed' : '#4f46e5'}
        transparent
        opacity={0.1}
      />
    </mesh>
  )
}

/* ── Main Export ── */
export default function AcousticWaveform3D() {
  const { theme } = useTheme()
  const isDark = theme === 'dark'

  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        width: '100%',
        height: '100%',
        zIndex: 0,
        pointerEvents: 'none',
        overflow: 'hidden',
      }}
    >
      {/* Radial gradient overlay for depth */}
      <div style={{
        position: 'absolute',
        inset: 0,
        zIndex: 1,
        background: isDark
          ? 'radial-gradient(ellipse 70% 60% at 50% 50%, transparent 30%, rgba(7,10,22,0.85) 100%)'
          : 'radial-gradient(ellipse 70% 60% at 50% 50%, transparent 30%, rgba(248,250,252,0.85) 100%)',
        pointerEvents: 'none',
      }} />

      <Canvas
        camera={{ position: [0, 0, 12], fov: 60 }}
        gl={{ antialias: true, alpha: true }}
        style={{ background: 'transparent', width: '100%', height: '100%' }}
      >
        <ambientLight intensity={isDark ? 0.5 : 0.8} />
        <pointLight position={[6, 6, 6]}   intensity={isDark ? 3 : 2}   color={isDark ? '#7c3aed' : '#4f46e5'} />
        <pointLight position={[-6, -4, 4]} intensity={isDark ? 2.5 : 1.8} color={isDark ? '#06b6d4' : '#0284c7'} />
        <pointLight position={[0, 8, -4]}  intensity={isDark ? 2 : 1.5}  color={isDark ? '#10b981' : '#059669'} />

        <NeuralConnections isDark={isDark} />
        <RingHalo isDark={isDark} />
        <GlowOrbs isDark={isDark} />
        <NeuralParticles isDark={isDark} />
      </Canvas>
    </div>
  )
}
