import {
  BookOpenText,
  Boxes,
  Clapperboard,
  Gauge,
  LoaderCircle,
  Menu,
  PanelLeftClose,
  PauseCircle,
  PlayCircle,
  PlaySquare,
  Send,
  Settings,
  Users,
  X,
  ChevronDown,
  Images,
  Mic,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { api, GLOBAL_TASK_CONTROL_CHANGED, MODEL_CONNECTIONS_RECHECKED } from "../lib/api";
import type { GlobalTaskControlStatus, ProviderHealth, ProviderMode } from "../lib/types";
import { useToast } from "./ToastProvider";
import { Badge } from "./ui";

const navigation = [
  { to: "/", label: "项目工作台", icon: Gauge, end: true },
  { to: "/screenplay-generation", label: "剧本生成", icon: BookOpenText },
  { to: "/storyboard", label: "脚本与分镜", icon: BookOpenText },
  { to: "/review", label: "成片审核", icon: PlaySquare },
  { to: "/final", label: "合成成片", icon: Clapperboard },
  { to: "/settings", label: "系统设置", icon: Settings },
];
const advancedNavigation = [
  { to: "/dashboard", label: "运行概览", icon: Gauge },
  { to: "/characters", label: "人物素材库", icon: Users },
  { to: "/assets/products", label: "产品图库", icon: Images },
  { to: "/assets/videos", label: "参考视频库", icon: Clapperboard },
  { to: "/assets/voices", label: "配音库", icon: Mic },
  { to: "/publishing", label: "批量发布", icon: Send },
  { to: "/content", label: "内容管理", icon: Boxes },
];
const projectNavigation = new Set(['/', '/storyboard', '/review', '/final']);

function resolveMode(health?: ProviderHealth | null): ProviderMode {
  if (!health) return "unknown";
  if (health.mode === "demo" || health.provider?.toLowerCase().includes("demo")) return "demo";
  if (health.connected === false || (health.ready === false && health.busy !== true)) return "unknown";
  if (health.mode === "real") return "real";
  if (health.connected && health.configured !== false) return "real";
  return "unknown";
}

export function AppShell({ children }: { children: ReactNode }) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [health, setHealth] = useState<ProviderHealth | null>(null);
  const [backend, setBackend] = useState<"checking" | "reachable" | "unreachable">("checking");
  const [taskControl, setTaskControl] = useState<GlobalTaskControlStatus | null>(null);
  const [controlBusy, setControlBusy] = useState<"pause" | "resume" | null>(null);
  const probeSequence = useRef(0);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const location = useLocation();
  const { notify } = useToast();
  const projectId = new URLSearchParams(location.search).get('project')?.trim();
  const navigationTarget = (path: string) => projectId && projectNavigation.has(path)
    ? `${path}?${new URLSearchParams({project: projectId}).toString()}` : path;

  const refreshTaskControl = useCallback(async () => {
    try {
      const next = await api.getGlobalTaskControl(AbortSignal.timeout(8_000));
      setTaskControl(next);
    } catch {
      // Keep last known control state when polling fails transiently.
    }
  }, []);

  const handleGlobalPause = useCallback(async () => {
    setControlBusy("pause");
    try {
      const res = await api.pauseAllTasks();
      setTaskControl(res);
      const count = res.total_affected ?? 0;
      notify(`最高权限一键暂停已生效：已暂停 ${count} 项任务并拦截全站队列`, "info");
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "一键暂停失败", "error");
    } finally {
      setControlBusy(null);
    }
  }, [notify]);

  const handleGlobalResume = useCallback(async () => {
    setControlBusy("resume");
    try {
      const res = await api.resumeAllTasks(false);
      setTaskControl(res);
      const count = res.total_affected ?? 0;
      notify(`最高权限一键启动已生效：已恢复/启动 ${count} 项任务`, "success");
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "一键启动失败", "error");
    } finally {
      setControlBusy(null);
    }
  }, [notify]);

  const refreshHealth = useCallback(async () => {
    const probe = ++probeSequence.current;
    let result: ProviderHealth | null = null;
    let backendState: "reachable" | "unreachable" = "reachable";
    try {
      result = await api.getContextProviderHealth(AbortSignal.timeout(14_000));
    } catch {
      if (probe !== probeSequence.current) return;
      try {
        await api.getHealth(AbortSignal.timeout(5_000));
      } catch {
        backendState = "unreachable";
      }
    }
    if (probe !== probeSequence.current) return;
    setHealth(result);
    setBackend(backendState);
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshTaskControl();
    const timer = window.setInterval(refreshHealth, 30_000);
    const controlTimer = window.setInterval(refreshTaskControl, 15_000);
    const onControlChanged = (event: Event) => {
      const detail = (event as CustomEvent<GlobalTaskControlStatus>).detail;
      if (detail) setTaskControl(detail);
      else void refreshTaskControl();
    };
    window.addEventListener(MODEL_CONNECTIONS_RECHECKED, refreshHealth);
    window.addEventListener(GLOBAL_TASK_CONTROL_CHANGED, onControlChanged);
    return () => {
      ++probeSequence.current;
      window.clearInterval(timer);
      window.clearInterval(controlTimer);
      window.removeEventListener(MODEL_CONNECTIONS_RECHECKED, refreshHealth);
      window.removeEventListener(GLOBAL_TASK_CONTROL_CHANGED, onControlChanged);
    };
  }, [refreshHealth, refreshTaskControl]);

  useEffect(() => setMenuOpen(false), [location.pathname]);
  useEffect(() => {
    if (advancedNavigation.some(item => location.pathname.startsWith(item.to))) setAdvancedOpen(true);
  }, [location.pathname]);

  const mode = resolveMode(health);
  let modeLabel = "正在检测本地 H3";
  if (backend === "unreachable") modeLabel = "后端未连接";
  else if (mode === "demo") modeLabel = "DEMO 模式";
  else if (health?.connected === true && health.busy === true) modeLabel = "本地 H3 队列处理中";
  else if (mode === "real") modeLabel = "ComfyUI 已连接";
  else if (health?.connected === false) modeLabel = "本地 H3 未连接";
  else if (health?.ready === false) modeLabel = "本地模型未就绪";
  else if (backend === "reachable") modeLabel = "本地模型状态待确认";

  return (
    <div className={`app-shell${collapsed ? " sidebar-collapsed" : ""}`}>
      <a className="skip-link" href="#main-content">
        跳到主要内容
      </a>
      <button className="mobile-menu-button" type="button" onClick={() => setMenuOpen(true)} aria-label="打开导航">
        <Menu size={20} />
      </button>
      <aside className={`sidebar${menuOpen ? " sidebar-open" : ""}`}>
        <div className="brand-row">
          <div className="brand-mark" aria-hidden="true">
            <Clapperboard size={21} />
          </div>
          <div className="brand-copy">
            <strong>AI视频生产</strong>
            <span>AI Video Studio</span>
          </div>
          <button className="icon-button mobile-close" type="button" onClick={() => setMenuOpen(false)} aria-label="关闭导航">
            <X size={19} />
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="主导航">
          {navigation.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={navigationTarget(item.to)}
                end={item.end}
                className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}
                title={collapsed ? item.label : undefined}
              >
                <Icon size={19} aria-hidden="true" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <details className="sidebar-advanced" open={advancedOpen} onToggle={e => setAdvancedOpen(e.currentTarget.open)}>
          <summary title={collapsed ? '辅助与高级工具' : undefined}><ChevronDown size={17} aria-hidden="true"/><span>辅助与高级工具</span></summary>
          <nav className="sidebar-nav" aria-label="辅助与高级工具">
            {advancedNavigation.map(item => {
              const Icon = item.icon;
              return <NavLink key={item.to} to={item.to} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`} title={collapsed ? item.label : undefined}><Icon size={17} aria-hidden="true"/><span>{item.label}</span></NavLink>;
            })}
          </nav>
        </details>

        <div className="sidebar-spacer" />
        <button
          className="sidebar-collapse"
          type="button"
          onClick={() => setCollapsed((value) => !value)}
          aria-label={collapsed ? "展开侧边栏" : "收起侧边栏"}
        >
          <PanelLeftClose size={18} />
          <span>{collapsed ? "展开" : "收起导航"}</span>
        </button>
        <div className="local-only-note">
          <Boxes size={16} aria-hidden="true" />
          <div>
            <strong>本地优先</strong>
            <span>数据保存在本机工作区</span>
          </div>
        </div>
      </aside>
      {menuOpen ? <button className="sidebar-scrim" type="button" onClick={() => setMenuOpen(false)} aria-label="关闭导航" /> : null}

      <div className="app-content">
        <header className="topbar">
          <div className="global-control-bar" role="group" aria-label="最高权限全局任务控制">
            <button
              className="button button-danger button-small"
              type="button"
              onClick={handleGlobalPause}
              disabled={controlBusy !== null || backend === "unreachable"}
              title="最高权限：立即暂停所有状态任务、拦截全站调度并中断 ComfyUI 队列"
            >
              {controlBusy === "pause" ? <LoaderCircle className="spin" size={15} /> : <PauseCircle size={15} />}
              <span>{controlBusy === "pause" ? "正在暂停…" : "一键暂停"}</span>
            </button>
            <button
              className="button button-success button-small"
              type="button"
              onClick={handleGlobalResume}
              disabled={controlBusy !== null || backend === "unreachable"}
              title="最高权限：解除全站拦截并恢复启动所有已暂停、排队与异常任务"
            >
              {controlBusy === "resume" ? <LoaderCircle className="spin" size={15} /> : <PlayCircle size={15} />}
              <span>{controlBusy === "resume" ? "正在启动…" : "一键启动"}</span>
            </button>
            {taskControl?.paused ? (
              <Badge tone="danger">全局已暂停</Badge>
            ) : null}
          </div>
          <div className="topbar-spacer" />
          <button className="provider-control" type="button" onClick={refreshHealth} aria-label="刷新本地模型连接状态" title={health?.error || "本地 MiniMax H3 制作状态"}>
            <span className={`live-dot ${mode}${backend === "unreachable" ? " error" : ""}`} aria-hidden="true" />
            <Badge tone={mode === "real" ? "success" : mode === "demo" ? "demo" : "neutral"}>{modeLabel}</Badge>
          </button>
          <div className="local-avatar" aria-label="当前操作人 local-user">
            LU
          </div>
        </header>
        {taskControl?.paused ? (
          <div className="mode-banner mode-banner-paused" role="status">
            <strong>最高权限全局暂停生效中</strong>
            <span>
              所有后台调度器与 ComfyUI GPU 推理已停止（已暂停 {taskControl.counts?.paused ?? 0} 项任务）。点击「一键启动」即可继续全部任务。
            </span>
          </div>
        ) : null}
        {mode === "demo" ? (
          <div className="mode-banner mode-banner-demo" role="status">
            <strong>DEMO 模拟流程</strong>
            <span>生成产物会带 DEMO 标记；当前结果不代表真实 MiniMax H3 输出。</span>
          </div>
        ) : null}
        {backend === "unreachable" ? (
          <div className="mode-banner mode-banner-offline" role="alert">
            <strong>本地后端不可达</strong>
            <span>页面不会伪造数据。启动后端后点击右上角状态重新检测。</span>
          </div>
        ) : null}
        <main id="main-content" className="main-content" tabIndex={-1}>
          {children}
        </main>
      </div>
    </div>
  );
}
