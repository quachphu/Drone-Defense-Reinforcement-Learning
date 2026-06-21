import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { PYBULLET_DEMO_CONFIG } from '../gym/pybulletDemoConfig'
import { getScenarioById } from '../gym/scenarios'
import { sameScenarioId } from '../gym/scenarioIds'
import {
  PYBULLET_WS_URL,
  fetchSimStatus,
  startPyBulletSim,
  stopPyBulletSim,
} from '../gym/trainApi'

interface AgentPose {
  id: number
  x: number
  y: number
  z: number
  yaw: number
  role?: string
  alive: boolean
}

interface SwarmMessage {
  topic: 'swarm'
  t: number
  env_id?: string
  policy?: string
  coverage?: number
  captures?: number
  contact?: boolean
  target_pos?: [number, number] | [number, number, number]
  target_visible?: boolean
  agents: AgentPose[]
}

interface PyBulletFrameMessage {
  topic: 'pybullet_frame'
  t: number
  env_id?: string
  width: number
  height: number
  encoding: 'jpeg' | 'rgba' | 'png'
  camera_mode?: CameraMode
  selected_drone?: number
  data: string
}

interface PyBulletSimPanelProps {
  envId: string
  missionName: string
  wsUrl?: string
  /** Policy used when this panel starts or reclaims the sim. */
  simPolicy?: 'trained' | 'random'
}

type ConnectionState = 'connecting' | 'online' | 'offline'
type CameraMode = 'observer' | 'chase' | 'fpv'


export default function PyBulletSimPanel({
  envId,
  missionName,
  wsUrl = PYBULLET_WS_URL,
  simPolicy = 'trained',
}: PyBulletSimPanelProps) {
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [frameSrc, setFrameSrc] = useState<string | null>(null)
  const [hasCanvasFrame, setHasCanvasFrame] = useState(false)
  const [headlessActive, setHeadlessActive] = useState(false)
  const [frameTime, setFrameTime] = useState(0)
  const [agents, setAgents] = useState<AgentPose[]>([])
  const [displayAgents, setDisplayAgents] = useState<AgentPose[]>([])
  const [policy, setPolicy] = useState('trained')
  const [captures, setCaptures] = useState(0)
  const [contact, setContact] = useState(false)
  const [targetPos, setTargetPos] = useState<[number, number] | [number, number, number] | null>(null)
  const [cameraMode, setCameraMode] = useState<CameraMode>('observer')
  const [selectedDrone, setSelectedDrone] = useState(0)
  const [switchingCamera, setSwitchingCamera] = useState(false)
  const reconnectTimer = useRef<number | null>(null)
  const lastWsUrlRef = useRef(wsUrl)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const liveFrameRef = useRef<HTMLImageElement | null>(null)
  const cameraStreamRef = useRef(false)
  const agentFromRef = useRef<AgentPose[]>([])
  const agentToRef = useRef<AgentPose[]>([])
  const agentBlendRef = useRef(1)
  const agentBlendStartRef = useRef(0)

  useEffect(() => {
    let disposed = false
    let socket: WebSocket | null = null
    let statusTimer: ReturnType<typeof setTimeout> | null = null

    const ensureSimRunning = async () => {
      try {
        const status = await fetchSimStatus()
        if (disposed) return status
        if (status.renderer === 'pybullet') {
          cameraStreamRef.current = true
        }
        const sameEnv = !status.env_id || sameScenarioId(status.env_id, envId)
        const samePolicy = !status.policy || status.policy === simPolicy
        if (!status.running || !sameEnv || !samePolicy) {
          if (status.running && (!sameEnv || !samePolicy)) {
            await stopPyBulletSim()
          }
          const started = await startPyBulletSim(envId, cameraMode, selectedDrone, simPolicy)
          if (started.wsUrl) lastWsUrlRef.current = started.wsUrl
        } else if (status.ws_url) {
          lastWsUrlRef.current = status.ws_url
        }
        return status
      } catch {
        return null
      }
    }

    const connect = () => {
      if (disposed) return
      setConnection('connecting')
      socket = new WebSocket(lastWsUrlRef.current)

      socket.onopen = () => {
        if (!disposed) setConnection('online')
      }

      socket.onmessage = (event) => {
        if (disposed || typeof event.data !== 'string') return
        const message = JSON.parse(event.data) as SwarmMessage | PyBulletFrameMessage
        if (message.env_id && !sameScenarioId(message.env_id, envId)) return

        if (message.topic === 'pybullet_frame') {
          cameraStreamRef.current = true
          setHeadlessActive(false)
          if (message.encoding === 'rgba') {
            const canvas = canvasRef.current
            const ctx = canvas?.getContext('2d')
            if (canvas && ctx) {
              canvas.width = message.width
              canvas.height = message.height
              const raw = window.atob(message.data)
              const pixels = new Uint8ClampedArray(raw.length)
              for (let i = 0; i < raw.length; i += 1) {
                pixels[i] = raw.charCodeAt(i)
              }
              ctx.putImageData(new ImageData(pixels, message.width, message.height), 0, 0)
              setHasCanvasFrame(true)
              setFrameSrc(null)
            }
          } else {
            const mime = message.encoding === 'png' ? 'image/png' : 'image/jpeg'
            const src = `data:${mime};base64,${message.data}`
            if (liveFrameRef.current) {
              liveFrameRef.current.src = src
            }
            setFrameSrc(src)
            setHasCanvasFrame(false)
          }
          if (message.camera_mode) setCameraMode(message.camera_mode)
          if (typeof message.selected_drone === 'number') {
            setSelectedDrone(message.selected_drone)
          }
          setFrameTime(message.t)
          return
        }

        if (message.topic === 'swarm') {
          if (!cameraStreamRef.current) {
            setHeadlessActive(true)
          }
          agentFromRef.current = displayAgents.length ? displayAgents : message.agents
          agentToRef.current = message.agents
          agentBlendRef.current = 0
          agentBlendStartRef.current = performance.now()
          setAgents(message.agents)
          setPolicy(message.policy ?? 'trained')
          if (typeof message.captures === 'number') setCaptures(message.captures)
          if (typeof message.contact === 'boolean') setContact(message.contact)
          if (Array.isArray(message.target_pos) && message.target_pos.length >= 2) {
            setTargetPos(message.target_pos)
          }
        }
      }

      socket.onerror = () => {
        if (!disposed) setConnection('offline')
      }

      socket.onclose = () => {
        if (disposed) return
        setConnection('offline')
        reconnectTimer.current = window.setTimeout(connect, 900)
      }
    }

    const pollStatus = async () => {
      if (disposed) return
      try {
        // Background tabs must not steal the sim from the scenario the user is viewing.
        if (document.visibilityState === 'hidden') {
          return
        }

        const status = await fetchSimStatus()
        const ownsSim =
          status.running &&
          sameScenarioId(status.env_id, envId) &&
          (!status.policy || status.policy === simPolicy)

        if (ownsSim) {
          if (status.ws_url) lastWsUrlRef.current = status.ws_url
          if (!socket || socket.readyState === WebSocket.CLOSED) {
            connect()
          }
          return
        }

        // Only the focused tab should restart the sim for its scenario.
        if (document.hasFocus()) {
          await ensureSimRunning()
        }
        if (!socket || socket.readyState === WebSocket.CLOSED) {
          connect()
        }
      } catch {
        setConnection('offline')
      } finally {
        if (!disposed) statusTimer = window.setTimeout(pollStatus, 1500)
      }
    }

    void (async () => {
      await ensureSimRunning()
      if (!disposed) connect()
    })()
    void pollStatus()

    return () => {
      disposed = true
      if (reconnectTimer.current != null) {
        window.clearTimeout(reconnectTimer.current)
        reconnectTimer.current = null
      }
      if (statusTimer != null) {
        window.clearTimeout(statusTimer)
      }
      socket?.close()
    }
  }, [envId, wsUrl, simPolicy])

  useEffect(() => {
    let frameId = 0
    const blendMs = 120

    const tick = (now: number) => {
      const from = agentFromRef.current
      const to = agentToRef.current
      if (!to.length) {
        frameId = requestAnimationFrame(tick)
        return
      }
      const elapsed = now - agentBlendStartRef.current
      const t = Math.min(1, elapsed / blendMs)
      agentBlendRef.current = t
      const blended = to.map((target) => {
        const source = from.find((agent) => agent.id === target.id) ?? target
        const ease = t * t * (3 - 2 * t)
        return {
          ...target,
          x: source.x + (target.x - source.x) * ease,
          y: source.y + (target.y - source.y) * ease,
          z: source.z + (target.z - source.z) * ease,
          yaw: source.yaw + (target.yaw - source.yaw) * ease,
        }
      })
      setDisplayAgents(blended)
      frameId = requestAnimationFrame(tick)
    }

    frameId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frameId)
  }, [])

  useEffect(() => {
    if (frameSrc || hasCanvasFrame || !headlessActive || displayAgents.length === 0) return

    const canvas = canvasRef.current
    const host = canvas?.parentElement
    if (!canvas || !host) return

    const draw = () => {
      const width = host.clientWidth || 640
      const height = host.clientHeight || 360
      canvas.width = width
      canvas.height = height
      canvas.classList.remove('pybullet-sim__frame--hidden')

      const ctx = canvas.getContext('2d')
      if (!ctx) return

      ctx.fillStyle = '#03070a'
      ctx.fillRect(0, 0, width, height)

      ctx.strokeStyle = 'rgba(113, 215, 255, 0.08)'
      for (let x = 0; x < width; x += 40) {
        ctx.beginPath()
        ctx.moveTo(x, 0)
        ctx.lineTo(x, height)
        ctx.stroke()
      }
      for (let y = 0; y < height; y += 40) {
        ctx.beginPath()
        ctx.moveTo(0, y)
        ctx.lineTo(width, y)
        ctx.stroke()
      }

      const toScreen = (x: number, y: number) => ({
        sx: ((x + 10) / 20) * width,
        sy: height - ((y + 10) / 20) * height,
      })

      if (targetPos) {
        const { sx, sy } = toScreen(targetPos[0], targetPos[1])
        ctx.fillStyle = 'rgba(255, 138, 61, 0.85)'
        ctx.beginPath()
        ctx.arc(sx, sy, 7, 0, Math.PI * 2)
        ctx.fill()
      }

      for (const agent of displayAgents) {
        const { sx, sy } = toScreen(agent.x, agent.y)
        ctx.fillStyle = agent.alive ? '#71d7ff' : 'rgba(113, 215, 255, 0.25)'
        ctx.beginPath()
        ctx.arc(sx, sy, 6, 0, Math.PI * 2)
        ctx.fill()
        ctx.strokeStyle = agent.alive ? '#e8eef2' : 'rgba(232, 238, 242, 0.35)'
        ctx.lineWidth = 2
        ctx.beginPath()
        ctx.moveTo(sx, sy)
        ctx.lineTo(sx + Math.cos(agent.yaw) * 14, sy - Math.sin(agent.yaw) * 14)
        ctx.stroke()
      }

      ctx.fillStyle = 'rgba(159, 176, 191, 0.9)'
      ctx.font = '600 12px Fira Code, monospace'
      ctx.fillText('HEADLESS POSE STREAM (install pybullet for 3D camera)', 16, 24)
    }

    draw()
    const observer = new ResizeObserver(draw)
    observer.observe(host)
    return () => observer.disconnect()
  }, [displayAgents, frameSrc, hasCanvasFrame, headlessActive, targetPos])

  const alive = useMemo(
    () => agents.filter((agent) => agent.alive).length,
    [agents],
  )

  const switchCamera = useCallback(async (nextMode: CameraMode, nextDrone = selectedDrone) => {
    setSwitchingCamera(true)
    setCameraMode(nextMode)
    setSelectedDrone(nextDrone)
    try {
      const result = await startPyBulletSim(envId, nextMode, nextDrone)
      if (result.wsUrl) lastWsUrlRef.current = result.wsUrl
      if (!result.ok) setConnection('offline')
    } finally {
      setSwitchingCamera(false)
    }
  }, [envId, selectedDrone])

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return
      const key = event.key.toLowerCase()
      if (key === 'c') {
        const modes: CameraMode[] = ['observer', 'chase', 'fpv']
        const nextMode = modes[(modes.indexOf(cameraMode) + 1) % modes.length]
        void switchCamera(nextMode)
      }
      if (key === 'b') void switchCamera('observer')
      if (key === 'h') void switchCamera('chase')
      if (key === 'f') void switchCamera('fpv')
      const digit = Number(key)
      if (Number.isInteger(digit) && digit >= 1 && digit <= 9) {
        void switchCamera(cameraMode === 'observer' ? 'chase' : cameraMode, digit - 1)
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [cameraMode, selectedDrone, switchCamera])

  const scenario = getScenarioById(envId)
  const simConfig = PYBULLET_DEMO_CONFIG.simulation
  const selectedAgent = agents.find((agent) => agent.id === selectedDrone)
  const speed = selectedAgent
    ? Math.hypot(Math.cos(selectedAgent.yaw), Math.sin(selectedAgent.yaw)) * 4.2
    : 0
  const modeLabel = cameraMode === 'fpv' ? 'Cockpit' : cameraMode === 'chase' ? 'Follow' : 'Overview'
  const configuredAgents = Array.from(
    { length: simConfig.numDrones },
    (_, id) => ({ id, alive: true }) as AgentPose,
  )
  const visibleAgents = agents.length ? agents : configuredAgents
  const mapPercent = (value: number, axis: 'x' | 'y') => {
    const pct = Math.min(100, Math.max(0, (value + 10) * 5))
    return axis === 'x' ? pct : 100 - pct
  }

  return (
    <section
      className="pybullet-sim"
      data-connection={connection}
      aria-label={`${missionName} PyBullet simulation`}
    >
      <div className="pybullet-sim__viewport">
        <canvas
          ref={canvasRef}
          className={`pybullet-sim__frame ${
            headlessActive && !frameSrc && !hasCanvasFrame ? '' : 'pybullet-sim__frame--hidden'
          }`}
          aria-label={`${missionName} rendered by PyBullet`}
        />
        {frameSrc ? (
          <img
            ref={liveFrameRef}
            className="pybullet-sim__frame pybullet-sim__frame--live"
            src={frameSrc}
            alt={`${missionName} rendered by PyBullet`}
          />
        ) : hasCanvasFrame ? null : headlessActive ? null : (
          <div className="pybullet-sim__empty">
            <span>Loading view</span>
            <strong>
              {connection === 'online'
                ? 'Getting the camera ready…'
                : 'Start the backend to see the 3D view'}
            </strong>
          </div>
        )}
      </div>

      <div className="pybullet-video-treatment" aria-hidden="true" />

      <div className="pybullet-topline">
        <div className="pybullet-title-stack">
          <span>{scenario.label}</span>
          <strong>{scenario.name}</strong>
        </div>
        <div className="pybullet-live-cluster" aria-label="Live simulation status">
          <span>{modeLabel}</span>
          <span>{frameTime.toFixed(1)}s</span>
        </div>
      </div>

      <div className="pybullet-feed-rail" aria-label="Drone feeds">
        {visibleAgents.map((agent) => (
          <button
            key={agent.id}
            type="button"
            className={selectedDrone === agent.id ? 'is-active' : ''}
            disabled={switchingCamera}
            onClick={() => void switchCamera(cameraMode === 'observer' ? 'chase' : cameraMode, agent.id)}
          >
            <span>Drone {String(agent.id + 1).padStart(2, '0')}</span>
            <i data-alive={agent.alive} />
          </button>
        ))}
      </div>

      <div className="pybullet-sidecar" aria-label="Mission telemetry">
        <div className="pybullet-stat-grid">
          <span>{policy === 'trained' ? 'Learned' : 'Explore'}</span>
          <span>{agents.length ? alive : 0}/{simConfig.numDrones} active</span>
          <span>{captures} captured</span>
          <span>{contact ? 'Spotted' : 'Searching'}</span>
        </div>

        <div className="pybullet-map" aria-label="Coordination map">
          {targetPos ? (
            <span
              className={`pybullet-map__target ${contact ? 'is-visible' : ''}`}
              style={{
                left: `${mapPercent(targetPos[0], 'x')}%`,
                top: `${mapPercent(targetPos[1], 'y')}%`,
              }}
            />
          ) : null}
          {displayAgents.map((agent) => (
            <i
              key={agent.id}
              data-alive={agent.alive}
              style={{
                left: `${mapPercent(agent.x, 'x')}%`,
                top: `${mapPercent(agent.y, 'y')}%`,
              }}
            />
          ))}
        </div>
      </div>

      <div className={`pybullet-fpv-overlay ${cameraMode === 'fpv' ? 'is-active' : ''}`} aria-hidden="true">
        <div className="pybullet-reticle">
          <i />
          <i />
          <i />
          <i />
        </div>
        <div className="pybullet-tape pybullet-tape--left">
          <span>ALT</span>
          <strong>{selectedAgent ? selectedAgent.z.toFixed(1) : '0.0'}</strong>
        </div>
        <div className="pybullet-tape pybullet-tape--right">
          <span>SPD</span>
          <strong>{speed.toFixed(1)}</strong>
        </div>
        <div className="pybullet-fpv-footer">
          <span>FEED UAV-{String(selectedDrone + 1).padStart(2, '0')}</span>
          <span>YAW {selectedAgent ? Math.round(selectedAgent.yaw * (180 / Math.PI)) : 0} DEG</span>
          <span>MAPPO ACTIVE</span>
        </div>
      </div>
    </section>
  )
}
