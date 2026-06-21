import { useEffect, useState } from 'react'
import { SwarmHuntView } from './SwarmHuntView'

export function CommandView() {
  const [sec, setSec] = useState(0)

  useEffect(() => {
    const id = setInterval(() => setSec((s) => s + 1), 1000)
    return () => clearInterval(id)
  }, [])

  const clock =
    'T+' +
    String(Math.floor(sec / 60)).padStart(2, '0') +
    ':' +
    String(sec % 60).padStart(2, '0')

  return (
    <div className="cmd">
      <div className="hero">
        <div className="brand">
          <button
            type="button"
            className="cmd-back-link"
            onClick={() => {
              window.location.hash = 'menu'
            }}
          >
            ← All scenarios
          </button>
          <b>Aegis Swarm</b>
          <span>Train your swarm and watch it fly</span>
        </div>
        <div className="hero-status">
          <div className="clk">
            <span className="ck">Session</span>
            <span className="cv">{clock}</span>
          </div>
        </div>
      </div>

      <SwarmHuntView />
    </div>
  )
}
