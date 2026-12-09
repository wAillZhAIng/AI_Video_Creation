import {
  ArrowRight,
  BookOpenCheck,
  CirclePlus,
  Clock3,
  FileInput,
  Film,
  FolderKanban,
  LoaderCircle,
  PauseCircle,
  PlayCircle,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, GLOBAL_TASK_CONTROL_CHANGED } from "../lib/api";
import { formatDate, statusLabel } from "../lib/format";
import type { DashboardSummary, GlobalTaskControlStatus } from "../lib/types";
import { useToast } from "../components/ToastProvider";
import { Badge, ErrorState, PageHeader, SkeletonRows } from "../components/ui";
import { LiveSystem } from "../components/LiveSystem";

const emptySummary: DashboardSummary = {
  projectCount: 0,
  pendingShotCount: 0,
  runningJobCount: 0,
  pendingVideoReviewCount: 0,
  recentProjects: [],
};

export function DashboardPage() {
  const [summary, setSummary] = useState<DashboardSummary>(emptySummary);
  const [taskControl, setTaskControl] = useState<GlobalTaskControlStatus | null>(null);
  const [controlBusy, setControlBusy] = useState<"pause" | "resume" | null>(null);
  const [includeFailedOnResume, setIncludeFailedOnResume] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [dialogOpen, setDialogOpen] = useState(false);
  const [name, setName] = useState("我的项目");
  const [creating, setCreating] = useState(false);
  const navigate = useNavigate();
  const { notify } = useToast();

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [dashboard, control] = await Promise.all([
        api.getDashboard(),
        api.getGlobalTaskControl().catch(() => null),
      ]);
      setSummary(dashboard);
      if (control) setTaskControl(control);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "无法读取工作台数据");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => {
      void api.getGlobalTaskControl().then(setTaskControl).catch(() => undefined);
    }, 10_000);
    const onControlChanged = (event: Event) => {
      const detail = (event as CustomEvent<GlobalTaskControlStatus>).detail;
      if (detail) setTaskControl(detail);
      void api.getDashboard().then(setSummary).catch(() => undefined);
    };
    window.addEventListener(GLOBAL_TASK_CONTROL_CHANGED, onControlChanged);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener(GLOBAL_TASK_CONTROL_CHANGED, onControlChanged);
    };
  }, [load]);

  const handlePauseAll = useCallback(async () => {
    setControlBusy("pause");
    try {
      const res = await api.pauseAllTasks();
      setTaskControl(res);
      notify(`最高权限一键暂停已生效：已暂停 ${res.total_affected ?? 0} 项任务并中断 GPU 队列`, "info");
      void api.getDashboard().then(setSummary).catch(() => undefined);
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "一键暂停失败", "error");
    } finally {
      setControlBusy(null);
    }
  }, [notify]);

  const handleResumeAll = useCallback(async () => {
    setControlBusy("resume");
    try {
      const res = await api.resumeAllTasks(includeFailedOnResume);
      setTaskControl(res);
      notify(`最高权限一键启动已生效：已恢复/启动 ${res.total_affected ?? 0} 项任务`, "success");
      void api.getDashboard().then(setSummary).catch(() => undefined);
    } catch (cause) {
      notify(cause instanceof Error ? cause.message : "一键启动失败", "error");
    } finally {
      setControlBusy(null);
    }
  }, [includeFailedOnResume, notify]);

  function createProject(event: React.FormEvent) {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) return;
    notify("已进入任务向导；导入内容后才会持久化项目", "info");
    setDialogOpen(false);
    navigate(`/storyboard?import=1&name=${encodeURIComponent(trimmed)}`);
  }

  const stats = [
    { label: "项目", value: summary.projectCount, icon: FolderKanban, tone: "blue" },
    { label: "待审核分镜", value: summary.pendingShotCount, icon: BookOpenCheck, tone: "amber" },
    { label: "生成任务运行中", value: summary.runningJobCount, icon: Sparkles, tone: "violet" },
    { label: "待成片审核", value: summary.pendingVideoReviewCount, icon: Film, tone: "green" },
  ];

  return (
    <>
      <PageHeader
        eyebrow="制作概览"
        title="让同一个人物，走进下一幕。"
        description="从脚本到候选成片，在一个本地工作流里保持人物与版本清晰可追溯。"
        actions={
          <>
            <button
              className="button button-danger"
              type="button"
              onClick={handlePauseAll}
              disabled={controlBusy !== null}
              title="最高权限：立即暂停所有状态任务、拦截全站调度并中断 ComfyUI 队列"
            >
              {controlBusy === "pause" ? <LoaderCircle className="spin" size={17} /> : <PauseCircle size={17} />}
              {controlBusy === "pause" ? "正在暂停…" : "一键暂停"}
            </button>
            <button
              className="button button-success"
              type="button"
              onClick={handleResumeAll}
              disabled={controlBusy !== null}
              title="最高权限：解除全站拦截并恢复启动所有已暂停、排队与异常任务"
            >
              {controlBusy === "resume" ? <LoaderCircle className="spin" size={17} /> : <PlayCircle size={17} />}
              {controlBusy === "resume" ? "正在启动…" : "一键启动"}
            </button>
            <Link className="button button-secondary" to="/storyboard?import=1">
              <FileInput size={17} />
              导入脚本
            </Link>
            <button className="button button-primary" type="button" onClick={() => setDialogOpen(true)}>
              <CirclePlus size={17} />
              新建制作任务
            </button>
          </>
        }
      />

      {error ? <ErrorState message={error} onRetry={load} /> : null}

      <section className={`card global-control-card${taskControl?.paused ? " is-paused" : ""}`} aria-label="最高权限任务总控">
        <div className="global-control-head">
          <div>
            <p className="eyebrow">最高权限总控 · 覆盖全站所有队列与任务状态</p>
            <h2 className="global-control-title">
              <ShieldAlert size={18} aria-hidden="true" />
              <span>全局任务调度控制</span>
              <Badge tone={taskControl?.paused ? "danger" : "success"}>
                {taskControl?.paused ? "全局已暂停" : "调度运行中"}
              </Badge>
            </h2>
          </div>
          <label className="global-control-option">
            <input
              type="checkbox"
              checked={includeFailedOnResume}
              onChange={(event) => setIncludeFailedOnResume(event.target.checked)}
            />
            <span>启动时同时重试失败任务</span>
          </label>
        </div>
        <div className="global-control-metrics">
          <span>执行中：<strong>{taskControl?.counts?.active ?? "—"}</strong></span>
          <span>排队中：<strong>{taskControl?.counts?.queued ?? "—"}</strong></span>
          <span>已暂停：<strong>{taskControl?.counts?.paused ?? "—"}</strong></span>
          <span>异常待恢复：<strong>{taskControl?.counts?.exceptions ?? "—"}</strong></span>
        </div>
        <p className="global-control-hint">
          {taskControl?.paused
            ? `已于 ${formatDate(taskControl.paused_at || undefined)} 触发最高权限暂停：全站后台调度器与 ComfyUI GPU 推理已全部拦截，重启服务亦保持暂停，直至点击「一键启动」。`
            : "「一键暂停」拥有最高权限，可立即中断当前 ComfyUI GPU 推理并暂停所有执行中、排队中、渲染中、同步中及异常状态任务；「一键启动」将完整恢复全部已暂停与异常任务。"}
        </p>
      </section>

      <LiveSystem />

      <section className="stat-grid" aria-label="项目状态统计">
        {stats.map((stat) => {
          const Icon = stat.icon;
          return (
            <article className="stat-card" key={stat.label}>
              <span className={`stat-icon stat-icon-${stat.tone}`} aria-hidden="true">
                <Icon size={20} />
              </span>
              <div>
                <strong>{loading ? "—" : stat.value.toLocaleString("zh-CN")}</strong>
                <span>{stat.label}</span>
              </div>
            </article>
          );
        })}
      </section>

      <section className="dashboard-grid">
        <article className="card recent-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">最近更新</p>
              <h2>制作项目</h2>
            </div>
            <Link className="text-link" to="/storyboard">
              查看全部 <ArrowRight size={15} />
            </Link>
          </div>
          {loading ? (
            <SkeletonRows count={4} />
          ) : summary.recentProjects.length ? (
            <div className="project-list">
              {summary.recentProjects.map((project) => (
                <Link className="project-row" key={project.id} to={`/storyboard?project=${encodeURIComponent(project.id)}`}>
                  <span className="project-thumb" aria-hidden="true">
                    <Film size={20} />
                  </span>
                  <span className="project-row-main">
                    <strong>{project.name}</strong>
                    <span>
                      {project.shotCount ?? 0} 个分镜 · {project.stage ? statusLabel(project.stage) : statusLabel(project.status)}
                    </span>
                  </span>
                  <span className="project-row-meta">
                    <Badge status={project.status} />
                    <time dateTime={project.updatedAt}>{formatDate(project.updatedAt)}</time>
                  </span>
                  <ArrowRight size={17} aria-hidden="true" />
                </Link>
              ))}
            </div>
          ) : (
            <div className="dashboard-empty">
              <span className="empty-illustration" aria-hidden="true">
                <Film size={30} />
              </span>
              <h3>从第一支短片开始</h3>
              <p>创建任务并导入脚本，工作流会引导你完成分镜审核、人物绑定和生成。</p>
              <button className="button button-primary" type="button" onClick={() => setDialogOpen(true)}>
                新建制作任务
              </button>
            </div>
          )}
        </article>

        <aside className="card workflow-card">
          <div className="section-heading">
            <div>
              <p className="eyebrow">工作流</p>
              <h2>下一步建议</h2>
            </div>
          </div>
          <ol className="workflow-list">
            {[
              ["01", "导入并解析脚本", "保留原文，生成可编辑分镜"],
              ["02", "审核人物与分镜", "锁定同一角色版本与参考图"],
              ["03", "生成与人工复核", "每个版本都可追溯、可驳回"],
              ["04", "发布清单预演", "只做 dry-run，不触发真实发布"],
            ].map(([step, title, copy], index) => (
              <li key={step}>
                <span className="workflow-index">{step}</span>
                <div>
                  <strong>{title}</strong>
                  <p>{copy}</p>
                </div>
                {index === 0 ? <span className="current-step">开始</span> : null}
              </li>
            ))}
          </ol>
          <div className="local-tip">
            <Clock3 size={17} aria-hidden="true" />
            <p>长任务会在后台运行。刷新页面后，任务状态仍从本地数据库恢复。</p>
          </div>
        </aside>
      </section>

      {dialogOpen ? (
        <div className="dialog-backdrop" role="presentation" onMouseDown={() => !creating && setDialogOpen(false)}>
          <form className="dialog-card task-dialog" onSubmit={createProject} onMouseDown={(event) => event.stopPropagation()}>
            <p className="eyebrow">新建制作任务</p>
            <h2>给项目起个名字</h2>
            <p>创建后会直接进入脚本导入向导，不会留下无法继续的空记录。</p>
            <label className="form-field">
              <span className="form-label">项目名称 *</span>
              <input
                autoFocus
                value={name}
                onChange={(event) => setName(event.target.value)}
                required
                maxLength={120}
                aria-describedby="project-name-hint"
              />
              <span id="project-name-hint" className="form-hint">
                建议使用片名或本次制作目标，稍后仍可修改。
              </span>
            </label>
            <div className="dialog-actions">
              <button className="button button-secondary" type="button" onClick={() => setDialogOpen(false)} disabled={creating}>
                取消
              </button>
              <button className="button button-primary" type="submit" disabled={creating || !name.trim()}>
                {creating ? <LoaderCircle className="spin" size={17} /> : <CirclePlus size={17} />}
                {creating ? "正在创建…" : "创建并导入脚本"}
              </button>
            </div>
          </form>
        </div>
      ) : null}
    </>
  );
}
