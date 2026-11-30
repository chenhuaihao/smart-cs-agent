/**
 * frontend/src/components/EvalReportView.tsx
 *
 * 只读「评测报告」工作区：
 *   - 实时从 GET /api/eval/summary 拉取由 eval/run_rag_eval.py 自动生成的 eval_summary.json，
 *     前端零硬编码数字，确保页面指标与评测脚本/报告 100% 一致；
 *   - 展示：4 张核心指标卡片、四种检索配置对比表、典型失败案例与归因分析、评测集构造与复现命令。
 */

import { useCallback, useEffect, useState } from 'react';
import { getEvalSummary } from '../api/client';
import type { EvalFailureCase, EvalKpiCard, EvalSummary } from '../types/chat';

// 在展示层提炼 KPI 单行短文案（原始完整说明保留于 title），杜绝窄列单字折行
function formatKpiShortDetail(kpi: EvalKpiCard): string {
  const detail = (kpi.detail || '').trim();
  if (!detail) return '';
  const fprMatch = detail.match(/^(.*?)（FPR\s*([\d.]+%)[^）]*）$/);
  if (fprMatch) {
    return `${fprMatch[1].trim()} · FPR ${fprMatch[2]}`;
  }
  if (detail.includes('100 题并发通过率') && detail.includes('防幻觉安全率')) {
    return detail
      .replace(/100 题并发通过率/g, '并发通过')
      .replace(/防幻觉安全率/g, '防幻觉')
      .trim();
  }
  if (detail.includes('，')) {
    return detail.split('，')[0].trim();
  }
  return detail;
}

// 根据失败现象与归因动态提炼单行短标签，便于折叠列表快速定位根因
function getFailureRootCauseTag(item: EvalFailureCase): string {
  const text = `${item.reason} ${item.analysis}`;
  if (text.includes('BM25') && (text.includes('误召') || text.includes('错误召回'))) {
    return '单路 BM25 偶发词误召';
  }
  if (text.includes('例外') || text.includes('子条款')) {
    return '相邻例外子条款未联动';
  }
  if (text.includes('先追问') || text.includes('型号')) {
    return '首轮先追问未优先查库';
  }
  if (text.includes('策略差异') || text.includes('无幻觉')) {
    return '域外保守拒答未先查库';
  }
  const firstClause = (item.reason || '').split(/[，。；]/)[0].trim();
  return firstClause.length > 14 ? `${firstClause.slice(0, 14)}…` : firstClause;
}

function renderMetricBar(
  value: number,
  options: { isProduction: boolean; inverse?: boolean; extraLabel?: string },
) {
  const pct = Math.max(0, Math.min(100, value));
  let fillTone = 'eval-databar__fill--neutral';
  if (options.inverse) {
    // 逆向指标（如误召回率 FPR）：高值标红警示，生产默认低误召回高亮主题色
    fillTone =
      pct >= 50
        ? 'eval-databar__fill--danger'
        : options.isProduction
          ? 'eval-databar__fill--brand'
          : 'eval-databar__fill--muted';
  } else if (options.isProduction) {
    fillTone = 'eval-databar__fill--brand';
  }

  return (
    <div className="eval-metric-cell">
      <div className="eval-metric-cell__top">
        <span className={options.isProduction ? 'eval-metric-cell__val--strong' : undefined}>
          {value.toFixed(1)}%
        </span>
        {options.extraLabel && <span className="eval-muted">({options.extraLabel})</span>}
      </div>
      <div className="eval-databar" aria-hidden="true">
        <div
          className={`eval-databar__fill ${fillTone}`}
          style={{ width: `${pct.toFixed(1)}%` }}
        />
      </div>
    </div>
  );
}

export function EvalReportView() {
  const [summary, setSummary] = useState<EvalSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getEvalSummary();
      setSummary(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载评测汇总失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSummary();
  }, [loadSummary]);

  const failureKeys = summary?.failure_cases.map((c) => `${c.source_eval}-${c.id}`) ?? [];
  const allExpanded =
    failureKeys.length > 0 && failureKeys.every((key) => Boolean(expandedIds[key]));

  const toggleCase = (key: string) => {
    setExpandedIds((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const toggleAllFailures = () => {
    if (allExpanded) {
      setExpandedIds({});
      return;
    }
    const next: Record<string, boolean> = {};
    for (const key of failureKeys) {
      next[key] = true;
    }
    setExpandedIds(next);
  };

  return (
    <section className="workspace-panel eval-report">
      <header className="workspace-header">
        <div>
          <h2 className="workspace-title">系统量化评测报告</h2>
          <p className="workspace-subtitle">
            Hybrid RAG 检索基准与端到端质量评测
          </p>
        </div>
        <div className="ticket-board__toolbar">
          {summary && (
            <span className="meta-pill">
              模型：<code>{summary.embedding_model}</code> · 更新于 {summary.generated_at}
            </span>
          )}
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => void loadSummary()}
            disabled={loading}
          >
            {loading ? '加载中...' : '刷新数据'}
          </button>
        </div>
      </header>

      {error && <div className="alert-banner alert-banner--error">{error}</div>}

      <div className="eval-scroll-area">
        {loading && !summary ? (
          <div className="empty-inline">正在加载评测报告数据...</div>
        ) : !summary ? (
          <div className="empty-inline">暂无评测汇总数据，请先运行 <code>python eval/run_rag_eval.py</code>。</div>
        ) : (
          <div className="eval-content">
            {/* 1. 核心指标卡片（4 卡等高，单行短说明） */}
            <div className="eval-kpi-grid">
              {summary.kpis.map((kpi) => {
                const shortDetail = formatKpiShortDetail(kpi);
                return (
                  <article key={kpi.key} className={`eval-kpi-card eval-kpi-card--${kpi.tone}`}>
                    <div className="eval-kpi-card__top">
                      <div className="eval-kpi-card__label">{kpi.label}</div>
                      <div className="eval-kpi-card__value">{kpi.value}</div>
                    </div>
                    <div className="eval-kpi-card__detail" title={kpi.detail}>
                      {shortDetail}
                    </div>
                  </article>
                );
              })}
            </div>

            {/* 2. 四种检索配置对比表（附微进度条突出生产默认配置提升幅度） */}
            <div className="eval-section">
              <div className="eval-section__header">
                <h3>四种检索配置对比（{summary.dataset.rag_total} 题真实模型冷查询）</h3>
                <span className="eval-section__note">
                  关闭 Query 缓存以保证耗时口径一致；生产开启 LRU 缓存后高频查询约 4.6 ms
                </span>
              </div>
              <div className="eval-table-wrap">
                <table className="eval-table">
                  <thead>
                    <tr>
                      <th>检索配置</th>
                      <th>Hit@3（30题）</th>
                      <th>书面 Hit@3</th>
                      <th>口语 Hit@3</th>
                      <th>MRR</th>
                      <th>Precision@3</th>
                      <th>域外误召回 FPR</th>
                      <th>平均 / P95 耗时</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.rag_configs.map((cfg) => (
                      <tr
                        key={cfg.name}
                        className={cfg.is_production ? 'eval-table__row--highlight' : undefined}
                      >
                        <td>
                          <strong>{cfg.name}</strong>
                          {cfg.is_production && <span className="badge badge--hybrid eval-prod-tag">生产默认</span>}
                        </td>
                        <td>{renderMetricBar(cfg.hit_at_3, { isProduction: cfg.is_production })}</td>
                        <td>{renderMetricBar(cfg.formal_hit_at_3, { isProduction: cfg.is_production })}</td>
                        <td>{renderMetricBar(cfg.colloquial_hit_at_3, { isProduction: cfg.is_production })}</td>
                        <td><code>{cfg.mrr.toFixed(4)}</code></td>
                        <td>{renderMetricBar(cfg.precision_at_3, { isProduction: cfg.is_production })}</td>
                        <td>
                          {renderMetricBar(cfg.ood_fpr, {
                            isProduction: cfg.is_production,
                            inverse: true,
                            extraLabel: cfg.ood_fp_label,
                          })}
                        </td>
                        <td>
                          {cfg.avg_ms.toFixed(1)} / {cfg.p95_ms.toFixed(1)} ms
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* 3. 典型失败案例与归因分析（默认折叠单行手风琴） */}
            <div className="eval-section">
              <div className="eval-section__header">
                <div className="eval-section__title-group">
                  <h3>典型失败案例与根因分析（{summary.failure_cases.length} 例）</h3>
                  <span className="eval-section__note">
                    自动提取自最新 RAG 与端到端评测报告，点击单行展开详情
                  </span>
                </div>
                {summary.failure_cases.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-xs"
                    onClick={toggleAllFailures}
                  >
                    {allExpanded ? '全部收起' : '全部展开'}
                  </button>
                )}
              </div>
              <div className="eval-accordion-list">
                {summary.failure_cases.map((item) => {
                  const caseKey = `${item.source_eval}-${item.id}`;
                  const isOpen = Boolean(expandedIds[caseKey]);
                  const rootCauseTag = getFailureRootCauseTag(item);

                  return (
                    <article
                      key={caseKey}
                      className={`eval-accordion-item ${isOpen ? 'eval-accordion-item--open' : ''}`}
                    >
                      <button
                        type="button"
                        className="eval-accordion__trigger"
                        aria-expanded={isOpen}
                        onClick={() => toggleCase(caseKey)}
                      >
                        <svg
                          className="eval-accordion__chevron"
                          viewBox="0 0 16 16"
                          width="14"
                          height="14"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          aria-hidden="true"
                        >
                          <path d="m6 4 4 4-4 4" />
                        </svg>
                        <code className="eval-accordion__id">{item.id}</code>
                        <span className="eval-accordion__scene">{item.category}</span>
                        <span className="eval-accordion__query" title={item.query}>
                          「{item.query}」
                        </span>
                        <span className="eval-accordion__tag">{rootCauseTag}</span>
                      </button>

                      {isOpen && (
                        <div className="eval-accordion__body">
                          <div className="eval-accordion__body-meta">
                            <span className="badge badge--bm25">{item.source_eval}</span>
                            <span className="eval-accordion__actual">
                              实际命中/路径：<code>{item.actual}</code>
                            </span>
                          </div>
                          <div className="eval-failure-card__query">原问：「{item.query}」</div>
                          <div className="eval-failure-card__row">
                            <span className="eval-failure-card__key">失败现象：</span>
                            <span>{item.reason}</span>
                          </div>
                          <div className="eval-failure-card__row eval-failure-card__row--analysis">
                            <span className="eval-failure-card__key">归因分析：</span>
                            <span>{item.analysis}</span>
                          </div>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            </div>

            {/* 4. 评测集规模、构造方式与复现命令 */}
            <div className="eval-section eval-meta-box">
              <h3>评测集规模、构造方式与复现命令</h3>
              <dl className="eval-meta-grid">
                <div>
                  <dt>RAG 评测集</dt>
                  <dd>
                    共 <strong>{summary.dataset.rag_total}</strong> 题：{summary.dataset.rag_breakdown}
                  </dd>
                </div>
                <div>
                  <dt>端到端评测集</dt>
                  <dd>
                    共 <strong>{summary.dataset.e2e_total}</strong> 题：{summary.dataset.e2e_breakdown}
                  </dd>
                </div>
                <div>
                  <dt>Pre-RRF 参数</dt>
                  <dd className="eval-param-chips">
                    {Object.entries(summary.gate_params).map(([k, v]) => (
                      <code key={k} className="stat-tag">
                        {k}={String(v)}
                      </code>
                    ))}
                  </dd>
                </div>
                <div>
                  <dt>构造与口径</dt>
                  <dd>{summary.dataset.construction_note}</dd>
                </div>
              </dl>

              <div className="eval-commands">
                <div className="eval-commands__label">一键本地复现命令（数据与本页严格同源）：</div>
                <pre className="eval-commands__pre">
                  {summary.dataset.reproduce_commands.join('\n')}
                </pre>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
