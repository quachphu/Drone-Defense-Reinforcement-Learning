import { CommandView } from './CommandView'
import './outcast-virus.css'

export function OutcastVirus() {
  return (
    <div className="cos-stage" id="cos-stage-el">
      <div className="cos-canvas">
        <div className="cos-layer cos-layer--cmd">
          <CommandView />
        </div>
      </div>
    </div>
  )
}
