import { Component, type ReactNode } from 'react'
import { Page } from '../PlatformUI'
export { useCstrPresence } from './cstrPresence'
import { DNN_TITLES, DnnMpcPage } from './DnnMpcPage'
import { HEALING_TITLES, HealingPage } from './HealingPage'
import { FDI_TITLE, FdiPage } from './FdiPage'
import { REPLAY_TITLE, ReplayPage } from './ReplayPage'
import { IntegratedPage } from './IntegratedPage'
import './risk-control.css'

export type RiskId =
  | 'risk-overview'
  | 'dnn-training'
  | 'dnn-mpc'
  | 'fdi'
  | 'replay'
  | 'self-healing-scsc'
  | 'self-healing-ccsc'
export const riskEntries: { id: RiskId; name: string }[] = [
  { id: 'risk-overview', name: '综合仿真展示' },
  { id: 'dnn-training', name: DNN_TITLES.training },
  { id: 'dnn-mpc', name: DNN_TITLES.control },
  { id: 'self-healing-scsc', name: HEALING_TITLES.scsc },
  { id: 'self-healing-ccsc', name: HEALING_TITLES.ccsc },
  { id: 'fdi', name: FDI_TITLE },
  { id: 'replay', name: REPLAY_TITLE },
]

class CstrPageBoundary extends Component<{ active: RiskId; children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() { return { failed: true } }

  componentDidUpdate(previous: { active: RiskId }) {
    if (this.state.failed && previous.active !== this.props.active) this.setState({ failed: false })
  }

  render() {
    if (!this.state.failed) return this.props.children
    return <Page title="风险管控优化决策">
      <div role="alert" className="error">
        <strong>当前控制页面加载失败</strong>
        <p>可以重新打开当前页面，也可以通过顶部菜单切换模块。</p>
        <button type="button" className="secondary" onClick={() => this.setState({ failed: false })}>重新打开页面</button>
      </div>
    </Page>
  }
}

export function CstrWorkspace({ active }: { active: RiskId }) {
  return <CstrPageBoundary active={active}>
    <DnnMpcPage mode={active === 'dnn-training' ? 'training' : active === 'dnn-mpc' ? 'control' : null} />
    <HealingPage method="scsc" visible={active === 'self-healing-scsc'} />
    <HealingPage method="ccsc" visible={active === 'self-healing-ccsc'} />
    {active === 'fdi' && <FdiPage />}
    {active === 'replay' && <ReplayPage />}
    {active === 'risk-overview' && <IntegratedPage />}
  </CstrPageBoundary>
}
