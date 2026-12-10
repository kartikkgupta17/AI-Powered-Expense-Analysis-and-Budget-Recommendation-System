import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  BarChart3,
  BrainCircuit,
  Download,
  FileSpreadsheet,
  LayoutDashboard,
  ListFilter,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RotateCcw,
  SlidersHorizontal,
  Sun,
  Upload,
  Wallet,
} from "lucide-react";

function formatINR(value, decimals = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "₹0.00";
  }
  const num = Number(value);
  const neg = num < 0;
  const formatted = Math.abs(num).toLocaleString("en-IN", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${neg ? "-₹" : "₹"}${formatted}`;
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data.detail) msg = data.detail;
    } catch {
      // keep generic error
    }
    throw new Error(msg);
  }
  return res.json();
}

function ToggleSwitch({ checked, onChange, label }) {
  return (
    <div
      className="toggle-item"
      role="switch"
      aria-checked={checked}
      tabIndex={0}
      onClick={() => onChange(!checked)}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onChange(!checked);
        }
      }}
    >
      <span className={`switch-track ${checked ? "on" : ""}`}>
        <span className="switch-thumb" />
      </span>
      <span>{label}</span>
    </div>
  );
}

export default function App() {
  const [darkMode, setDarkMode] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [activeTab, setActiveTab] = useState("overview");
  const [toggleBarOpen, setToggleBarOpen] = useState(false);

  // Display toggles inside Toggle Bar
  const [showMovingAvg, setShowMovingAvg] = useState(true);
  const [showFileAdvisor, setShowFileAdvisor] = useState(true);
  const [showAlerts, setShowAlerts] = useState(true);
  const [compactKpis, setCompactKpis] = useState(false);
  const [customRange, setCustomRange] = useState(false);
  const [startMonth, setStartMonth] = useState("");
  const [endMonth, setEndMonth] = useState("");

  // Workspace & sidebar state
  const [workspace, setWorkspace] = useState(null);
  const [incomeInput, setIncomeInput] = useState(50000);
  const [goalInput, setGoalInput] = useState(20);
  const [useAi, setUseAi] = useState(true);
  const [confThreshold, setConfThreshold] = useState(0.55);
  const [errorMsg, setErrorMsg] = useState("");
  const [loading, setLoading] = useState(false);

  // Tab payloads
  const [overviewData, setOverviewData] = useState(null);
  const [txData, setTxData] = useState(null);
  const [edaData, setEdaData] = useState(null);
  const [budgetData, setBudgetData] = useState(null);
  const [mlData, setMlData] = useState(null);

  // Transactions filters
  const [txSearch, setTxSearch] = useState("");
  const [txCategory, setTxCategory] = useState("ALL");
  const [txReviewFilter, setTxReviewFilter] = useState("all");
  const [txSortBy, setTxSortBy] = useState("date");
  const [txAsc, setTxAsc] = useState(false);

  // Budget editor & simulator state
  const [budgetDraft, setBudgetDraft] = useState({});
  const [essentialDraft, setEssentialDraft] = useState([]);
  const [discTrimPct, setDiscTrimPct] = useState(20);
  const [essTrimPct, setEssTrimPct] = useState(10);
  const [questionKey, setQuestionKey] = useState("Where is most of my money going?");
  const [questionAnswer, setQuestionAnswer] = useState("");

  // ML sandbox
  const [sandboxText, setSandboxText] = useState(
    "UPI/412398712345/SWIGGY INSTAMART GROCERIES@okicici"
  );
  const [sandboxResult, setSandboxResult] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute(
      "data-theme",
      darkMode ? "dark" : "light"
    );
  }, [darkMode]);

  const rangeParams = useMemo(() => {
    const params = new URLSearchParams();
    if (customRange && startMonth) params.set("start_month", startMonth);
    if (customRange && endMonth) params.set("end_month", endMonth);
    params.set("dark", String(darkMode));
    return params;
  }, [customRange, startMonth, endMonth, darkMode]);

  const refreshWorkspace = useCallback(async () => {
    const ws = await apiFetch("/api/workspace");
    setWorkspace(ws);
    setIncomeInput(ws.monthly_income);
    setGoalInput(ws.savings_goal_pct);
    setUseAi(ws.use_ai);
    setConfThreshold(ws.confidence_threshold);
    setBudgetDraft(ws.category_budgets || {});
    setEssentialDraft(ws.essential_categories || []);
    if (ws.all_months?.length) {
      setStartMonth((prev) =>
        prev && ws.all_months.includes(prev) ? prev : ws.all_months[0]
      );
      setEndMonth((prev) =>
        prev && ws.all_months.includes(prev)
          ? prev
          : ws.all_months[ws.all_months.length - 1]
      );
    }
    return ws;
  }, []);

  const loadActiveTab = useCallback(async () => {
    if (!workspace) return;
    setLoading(true);
    setErrorMsg("");
    try {
      if (activeTab === "overview") {
        const p = new URLSearchParams(rangeParams);
        p.set("show_moving_avg", String(showMovingAvg));
        setOverviewData(await apiFetch(`/api/overview?${p.toString()}`));
      } else if (activeTab === "transactions") {
        const p = new URLSearchParams();
        if (txSearch.trim()) p.set("search", txSearch.trim());
        if (txCategory !== "ALL") p.append("categories", txCategory);
        p.set("review_filter", txReviewFilter);
        p.set("sort_by", txSortBy);
        p.set("asc", String(txAsc));
        if (customRange && startMonth) p.set("start_month", startMonth);
        if (customRange && endMonth) p.set("end_month", endMonth);
        setTxData(await apiFetch(`/api/transactions?${p.toString()}`));
      } else if (activeTab === "eda") {
        setEdaData(await apiFetch(`/api/eda?${rangeParams.toString()}`));
      } else if (activeTab === "budget") {
        const bData = await apiFetch(`/api/budget?${rangeParams.toString()}`);
        setBudgetData(bData);
      } else if (activeTab === "ml") {
        setMlData(await apiFetch(`/api/ml?dark=${darkMode}`));
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }, [
    workspace,
    activeTab,
    rangeParams,
    showMovingAvg,
    txSearch,
    txCategory,
    txReviewFilter,
    txSortBy,
    txAsc,
    customRange,
    startMonth,
    endMonth,
    darkMode,
  ]);

  useEffect(() => {
    refreshWorkspace().catch((err) => setErrorMsg(err.message));
  }, [refreshWorkspace]);

  useEffect(() => {
    loadActiveTab();
  }, [loadActiveTab]);

  useEffect(() => {
    if (activeTab === "budget" && workspace) {
      apiFetch("/api/budget/question", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: questionKey,
          start_month: customRange ? startMonth : null,
          end_month: customRange ? endMonth : null,
        }),
      })
        .then((res) => setQuestionAnswer(res.answer))
        .catch(() => {});
    }
  }, [activeTab, questionKey, workspace, customRange, startMonth, endMonth]);

  useEffect(() => {
    if (activeTab === "ml" && sandboxText.trim()) {
      apiFetch("/api/ml/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ description: sandboxText }),
      })
        .then(setSandboxResult)
        .catch(() => {});
    }
  }, [activeTab, sandboxText, confThreshold]);

  async function applySettings(overrides = {}) {
    setErrorMsg("");
    try {
      const ws = await apiFetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          monthly_income: incomeInput,
          savings_goal_pct: goalInput,
          use_ai: useAi,
          confidence_threshold: confThreshold,
          ...overrides,
        }),
      });
      setWorkspace(ws);
      await loadActiveTab();
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handleDatasetSelect(source) {
    setErrorMsg("");
    setLoading(true);
    try {
      const ws = await apiFetch("/api/dataset/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
      });
      setWorkspace(ws);
      setStartMonth(ws.all_months?.[0] || "");
      setEndMonth(ws.all_months?.[ws.all_months.length - 1] || "");
      setTxCategory("ALL");
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg("");
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/dataset/upload", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const d = await res.json();
        throw new Error(d.detail || "Upload failed");
      }
      const ws = await res.json();
      setWorkspace(ws);
      setStartMonth(ws.all_months?.[0] || "");
      setEndMonth(ws.all_months?.[ws.all_months.length - 1] || "");
      setTxCategory("ALL");
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
      e.target.value = "";
    }
  }

  async function handleCategoryOverride(rowId, category) {
    try {
      await apiFetch("/api/transactions/override", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ row_id: rowId, category }),
      });
      await refreshWorkspace();
      await loadActiveTab();
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  async function handleResetOverrides() {
    try {
      await apiFetch("/api/transactions/reset-overrides", { method: "POST" });
      await refreshWorkspace();
      await loadActiveTab();
    } catch (err) {
      setErrorMsg(err.message);
    }
  }

  const exportUrl = useMemo(() => {
    const p = new URLSearchParams();
    if (txSearch.trim()) p.set("search", txSearch.trim());
    if (txCategory !== "ALL") p.append("categories", txCategory);
    p.set("review_filter", txReviewFilter);
    p.set("sort_by", txSortBy);
    p.set("asc", String(txAsc));
    return `/api/transactions/export?${p.toString()}`;
  }, [txSearch, txCategory, txReviewFilter, txSortBy, txAsc]);

  const reportUrl = useMemo(() => {
    const p = new URLSearchParams();
    if (customRange && startMonth) p.set("start_month", startMonth);
    if (customRange && endMonth) p.set("end_month", endMonth);
    const qs = p.toString();
    return qs ? `/api/report/download?${qs}` : "/api/report/download";
  }, [customRange, startMonth, endMonth]);

  const qr = workspace?.quality_report;
  const allMonths = workspace?.all_months || [];
  const allCategories = workspace?.all_categories || [];

  return (
    <div className="app-shell">
      {/* Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`}>
        <div className="sidebar-brand">
          <span className="brand-label">Workspace Controls</span>
          <button
            className="btn"
            style={{ padding: "4px 8px", fontSize: "0.78rem" }}
            onClick={() => setSidebarOpen(false)}
            title="Collapse sidebar"
          >
            <PanelLeftClose size={14} />
          </button>
        </div>

        <div className="sidebar-section">
          <h3 className="sidebar-heading">Transaction Dataset</h3>
          <div className="field-group">
            <label className="field-label">Built-in Source</label>
            <select
              className="select-control"
              value={
                workspace?.source_key === "benchmark"
                  ? "benchmark"
                  : workspace?.source_key === "sample"
                  ? "sample"
                  : "uploaded"
              }
              onChange={(e) => {
                if (e.target.value !== "uploaded") {
                  handleDatasetSelect(e.target.value);
                }
              }}
            >
              <option value="sample">Sample Dataset (500 txns)</option>
              <option value="benchmark">Synthetic Benchmark (1,800 txns)</option>
              {workspace?.source_key?.startsWith("upload:") && (
                <option value="uploaded">{workspace.source_label}</option>
              )}
            </select>
          </div>

          <label className="upload-box">
            <Upload size={16} />
            <span>Upload Transaction CSV</span>
            <input
              type="file"
              accept=".csv"
              style={{ display: "none" }}
              onChange={handleFileUpload}
            />
          </label>

          <a className="btn" href="/api/dataset/template" download="expense_template.csv">
            <Download size={15} />
            <span>Download CSV Template</span>
          </a>
        </div>

        <div className="sidebar-section">
          <h3 className="sidebar-heading">Financial Parameters</h3>
          <div className="field-group">
            <label className="field-label">Monthly Income (INR)</label>
            <input
              type="number"
              min="0"
              step="1000"
              className="input-control"
              value={incomeInput}
              onChange={(e) => setIncomeInput(Number(e.target.value))}
            />
          </div>

          <div className="field-group">
            <label className="field-label">
              Target Savings Rate: <strong>{goalInput}%</strong>
            </label>
            <input
              type="range"
              min="0"
              max="60"
              step="2.5"
              className="range-slider"
              value={goalInput}
              onChange={(e) => setGoalInput(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="sidebar-section">
          <h3 className="sidebar-heading">ML Categorization</h3>
          <ToggleSwitch
            checked={useAi}
            onChange={(val) => setUseAi(val)}
            label="Auto-classify with ML"
          />
          <div className="field-group">
            <label className="field-label">
              Confidence Threshold: <strong>{confThreshold.toFixed(2)}</strong>
            </label>
            <input
              type="range"
              min="0.30"
              max="0.90"
              step="0.05"
              className="range-slider"
              disabled={!useAi}
              value={confThreshold}
              onChange={(e) => setConfThreshold(Number(e.target.value))}
            />
          </div>
          <button
            className="btn btn-primary"
            onClick={() => applySettings()}
            disabled={loading}
          >
            Apply Parameters
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        <header className="top-header">
          <div className="header-left">
            {!sidebarOpen && (
              <button
                className="btn"
                onClick={() => setSidebarOpen(true)}
                title="Open Workspace Controls"
              >
                <PanelLeftOpen size={17} />
                <span>Controls</span>
              </button>
            )}
            <h1 className="main-title">AI-Powered Expense Analyzer</h1>
          </div>
          <div className="header-actions">
            <a
              className="btn"
              href={reportUrl}
              download="financial_summary_report.md"
              title="Download full Markdown financial summary report"
            >
              <Download size={16} />
              <span>Export Report</span>
            </a>
            <button
              className={`btn ${toggleBarOpen ? "btn-teal" : ""}`}
              onClick={() => setToggleBarOpen((v) => !v)}
            >
              <SlidersHorizontal size={16} />
              <span>View Controls</span>
            </button>
            <button
              className="btn"
              onClick={() => setDarkMode((d) => !d)}
              title="Switch Light / Dark theme"
            >
              {darkMode ? <Sun size={16} /> : <Moon size={16} />}
              <span>{darkMode ? "Light Mode" : "Dark Mode"}</span>
            </button>
          </div>
        </header>

        {/* Collapsible Toggle Bar Drawer holding all 5 feature switches */}
        {toggleBarOpen && (
          <section className="toggle-drawer" aria-label="Dashboard Display Controls">
            <div className="toggle-grid">
              <ToggleSwitch
                checked={showMovingAvg}
                onChange={setShowMovingAvg}
                label="3M Trend & Income"
              />
              <ToggleSwitch
                checked={showFileAdvisor}
                onChange={setShowFileAdvisor}
                label="File Control Advisor"
              />
              <ToggleSwitch
                checked={showAlerts}
                onChange={setShowAlerts}
                label="Alerts & Outliers"
              />
              <ToggleSwitch
                checked={compactKpis}
                onChange={setCompactKpis}
                label="Compact KPIs"
              />
              <ToggleSwitch
                checked={customRange}
                onChange={setCustomRange}
                label="Custom Month Range"
              />
            </div>
            {customRange && allMonths.length > 1 && (
              <div className="month-range-row">
                <label className="field-label">From:</label>
                <select
                  className="select-control"
                  style={{ width: "auto" }}
                  value={startMonth}
                  onChange={(e) => setStartMonth(e.target.value)}
                >
                  {allMonths.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
                <label className="field-label">To:</label>
                <select
                  className="select-control"
                  style={{ width: "auto" }}
                  value={endMonth}
                  onChange={(e) => setEndMonth(e.target.value)}
                >
                  {allMonths
                    .filter((m) => m >= startMonth)
                    .map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                </select>
              </div>
            )}
          </section>
        )}

        {/* Data Quality Strip */}
        {qr && (
          <div className="status-strip">
            <span className="status-pill">{workspace.source_label}</span>
            <span>Accepted: <strong>{qr.accepted_rows}</strong></span>
            <span>Rejected: <strong>{qr.rejected_rows}</strong></span>
            <span>Duplicates Flagged: <strong>{qr.duplicate_rows_flagged}</strong></span>
            <span>Expenses: <strong>{qr.expense_rows}</strong></span>
            <span>Refunds: <strong>{qr.refund_rows}</strong></span>
            {workspace.override_count > 0 && (
              <span className="badge badge-teal">
                {workspace.override_count} Manual Override(s)
              </span>
            )}
          </div>
        )}

        {errorMsg && <div className="error-banner">{errorMsg}</div>}

        {/* Primary Tabs */}
        <nav className="nav-tabs" aria-label="Main Sections">
          <button
            className={`nav-tab ${activeTab === "overview" ? "active" : ""}`}
            onClick={() => setActiveTab("overview")}
          >
            <LayoutDashboard size={17} />
            <span>Overview</span>
          </button>
          <button
            className={`nav-tab ${activeTab === "transactions" ? "active" : ""}`}
            onClick={() => setActiveTab("transactions")}
          >
            <ListFilter size={17} />
            <span>Transactions</span>
          </button>
          <button
            className={`nav-tab ${activeTab === "eda" ? "active" : ""}`}
            onClick={() => setActiveTab("eda")}
          >
            <BarChart3 size={17} />
            <span>Exploratory Data Analysis</span>
          </button>
          <button
            className={`nav-tab ${activeTab === "budget" ? "active" : ""}`}
            onClick={() => setActiveTab("budget")}
          >
            <Wallet size={17} />
            <span>Budget &amp; Recommendations</span>
          </button>
          <button
            className={`nav-tab ${activeTab === "ml" ? "active" : ""}`}
            onClick={() => setActiveTab("ml")}
          >
            <BrainCircuit size={17} />
            <span>ML &amp; Model Insights</span>
          </button>
        </nav>

        {/* TAB 1: OVERVIEW */}
        {activeTab === "overview" && overviewData && (
          <div>
            {/* Row 1: 3 full-width Cash Flow cards */}
            <div className="kpi-row-3">
              <div className="kpi-card">
                <div className="kpi-top">
                  <span className="kpi-label">Monthly Income</span>
                  <span className="badge badge-neutral">Configured</span>
                </div>
                <div className="kpi-value">
                  {formatINR(overviewData.summary.monthly_income)}
                </div>
                <div className="kpi-sub">
                  Period Total ({overviewData.summary.total_months} mo):{" "}
                  {formatINR(overviewData.summary.total_income_period)}
                </div>
              </div>

              <div className="kpi-card accent-teal">
                <div className="kpi-top">
                  <span className="kpi-label">Total Period Expenses</span>
                  <span className="badge badge-teal">
                    {overviewData.summary.total_transactions} Txns
                  </span>
                </div>
                <div className="kpi-value">
                  {formatINR(overviewData.summary.total_spent)}
                </div>
                <div className="kpi-sub">
                  Net spend after {formatINR(overviewData.summary.refunds_total)} refunds
                </div>
              </div>

              <div className="kpi-card">
                <div className="kpi-top">
                  <span className="kpi-label">Avg Monthly Expenses</span>
                  <span className="badge badge-neutral">Per Month</span>
                </div>
                <div className="kpi-value">
                  {formatINR(overviewData.summary.avg_monthly)}
                </div>
                <div className="kpi-sub">
                  Essential:{" "}
                  {formatINR(
                    overviewData.summary.essential_total /
                      Math.max(1, overviewData.summary.total_months)
                  )}{" "}
                  / mo
                </div>
              </div>
            </div>

            {/* Row 2: 3 full-width Balance & Efficiency cards */}
            <div className="kpi-row-3">
              <div
                className={`kpi-card ${
                  overviewData.summary.monthly_surplus >= 0
                    ? "accent-green"
                    : "accent-red"
                }`}
              >
                <div className="kpi-top">
                  <span className="kpi-label">Monthly Surplus / Deficit</span>
                  <span
                    className={`badge ${
                      overviewData.summary.monthly_surplus >= 0
                        ? "badge-green"
                        : "badge-red"
                    }`}
                  >
                    {overviewData.summary.monthly_surplus >= 0 ? "Surplus" : "Deficit"}
                  </span>
                </div>
                <div className="kpi-value">
                  {formatINR(overviewData.summary.monthly_surplus)}
                </div>
                <div className="kpi-sub">
                  Period Net: {formatINR(overviewData.summary.period_surplus)}
                </div>
              </div>

              <div
                className={`kpi-card ${
                  (overviewData.summary["savings_rate_%"] ?? 0) >= goalInput
                    ? "accent-green"
                    : "accent-amber"
                }`}
              >
                <div className="kpi-top">
                  <span className="kpi-label">Savings Rate</span>
                  <span
                    className={`badge ${
                      (overviewData.summary["savings_rate_%"] ?? 0) >= goalInput
                        ? "badge-green"
                        : "badge-amber"
                    }`}
                  >
                    Goal {goalInput}%
                  </span>
                </div>
                <div className="kpi-value">
                  {overviewData.summary["savings_rate_%"] !== null
                    ? `${overviewData.summary["savings_rate_%"].toFixed(1)}%`
                    : "N/A"}
                </div>
                <div className="kpi-sub">
                  Target Savings:{" "}
                  {formatINR(overviewData.summary.savings_goal_amount)} / mo
                </div>
              </div>

              <div
                className={`kpi-card ${
                  (overviewData.summary["income_utilization_%"] ?? 0) > 100
                    ? "accent-red"
                    : "accent-teal"
                }`}
              >
                <div className="kpi-top">
                  <span className="kpi-label">Income Utilization</span>
                  <span
                    className={`badge ${
                      (overviewData.summary["income_utilization_%"] ?? 0) > 100
                        ? "badge-red"
                        : "badge-teal"
                    }`}
                  >
                    {(overviewData.summary["income_utilization_%"] ?? 0) > 100
                      ? "Over Income"
                      : "Within Income"}
                  </span>
                </div>
                <div className="kpi-value">
                  {overviewData.summary["income_utilization_%"] !== null
                    ? `${overviewData.summary["income_utilization_%"].toFixed(1)}%`
                    : "N/A"}
                </div>
                <div className="kpi-sub">
                  Share of monthly income consumed by expenses
                </div>
              </div>
            </div>

            {/* Row 3: 4 cards filling full row cleanly */}
            {!compactKpis && (
              <div className="kpi-row-4">
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Remaining Monthly Budget</span>
                  </div>
                  <div className="kpi-value">
                    {formatINR(overviewData.summary.remaining_monthly_budget)}
                  </div>
                  <div className="kpi-sub">Income minus avg monthly spend</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Highest Spending Category</span>
                    <span className="badge badge-teal">
                      {overviewData.summary.top_category_pct}%
                    </span>
                  </div>
                  <div className="kpi-value">{overviewData.summary.top_category}</div>
                  <div className="kpi-sub">
                    Total: {formatINR(overviewData.summary.top_category_amount)}
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">MoM Spending Change</span>
                    {overviewData.summary.mom_change_pct !== null && (
                      <span
                        className={`badge ${
                          overviewData.summary.mom_change_amount > 0
                            ? "badge-red"
                            : "badge-green"
                        }`}
                      >
                        {overviewData.summary.mom_change_pct > 0 ? "+" : ""}
                        {overviewData.summary.mom_change_pct}%
                      </span>
                    )}
                  </div>
                  <div className="kpi-value">
                    {formatINR(overviewData.summary.mom_change_amount)}
                  </div>
                  <div className="kpi-sub">Latest month vs prior month</div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Total Transactions</span>
                    <span className="badge badge-neutral">
                      {overviewData.summary.total_months} Months
                    </span>
                  </div>
                  <div className="kpi-value">
                    {overviewData.summary.total_transactions.toLocaleString("en-IN")}
                  </div>
                  <div className="kpi-sub">
                    Discretionary:{" "}
                    {formatINR(overviewData.summary.discretionary_total)}
                  </div>
                </div>
              </div>
            )}

            {/* File-Based Spending Advisor */}
            {showFileAdvisor && overviewData.advisory && (
              <div className="advisory-banner">
                <h3 className="advisory-title">
                  File-Based Spending Advisor — {overviewData.advisory.headline}
                </h3>
                <p className="advisory-text">{overviewData.advisory.diagnosis}</p>
              </div>
            )}

            {/* Charts */}
            <div className="grid-2">
              <div className="panel">
                <img
                  className="chart-img"
                  src={overviewData.charts.monthly_trend}
                  alt="Monthly Expenditure Trend"
                />
              </div>
              <div className="panel">
                <img
                  className="chart-img"
                  src={overviewData.charts.income_vs_expense}
                  alt="Monthly Income vs Expenses"
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="panel">
                <img
                  className="chart-img"
                  src={overviewData.charts.category_bar}
                  alt="Category-Wise Expenditure"
                />
              </div>
              <div className="panel">
                <img
                  className="chart-img"
                  src={overviewData.charts.actual_vs_planned}
                  alt="Actual vs Planned Monthly Budget"
                />
              </div>
            </div>

            {showAlerts && (
              <div className="grid-2">
                <div className="panel">
                  <h3 className="panel-title">Priority Financial Alerts</h3>
                  {overviewData.recommendations.slice(0, 3).map((rec, idx) => (
                    <div key={idx} className={`rec-card rec-${rec.severity}`}>
                      <div className="rec-header">
                        <span
                          className={`badge ${
                            rec.severity === "Critical"
                              ? "badge-red"
                              : rec.severity === "High"
                              ? "badge-amber"
                              : "badge-teal"
                          }`}
                        >
                          {rec.severity}
                        </span>
                        <span className="rec-title">{rec.title}</span>
                      </div>
                      <p className="rec-body">{rec.explanation}</p>
                    </div>
                  ))}
                </div>

                <div className="panel">
                  <h3 className="panel-title">Recent Transactions</h3>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Date</th>
                          <th>Description</th>
                          <th>Category</th>
                          <th>Amount</th>
                          <th>Conf.</th>
                        </tr>
                      </thead>
                      <tbody>
                        {overviewData.recent_transactions.map((row) => (
                          <tr key={row._row_id}>
                            <td>{row.date}</td>
                            <td>{row.raw_description}</td>
                            <td>
                              <span className="badge badge-neutral">
                                {row.category}
                              </span>
                            </td>
                            <td className="num">{formatINR(row.amount)}</td>
                            <td className="num">
                              {row.confidence !== null
                                ? `${Math.round(row.confidence * 100)}%`
                                : "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: TRANSACTIONS */}
        {activeTab === "transactions" && (
          <div>
            <div className="panel" style={{ marginBottom: 18 }}>
              <h3 className="panel-title">Filter &amp; Review Transactions</h3>
              <div className="kpi-row-4" style={{ marginBottom: 12 }}>
                <div className="field-group">
                  <label className="field-label">Search Description</label>
                  <input
                    className="input-control"
                    placeholder="e.g. swiggy, uber, electricity"
                    value={txSearch}
                    onChange={(e) => setTxSearch(e.target.value)}
                  />
                </div>
                <div className="field-group">
                  <label className="field-label">Category</label>
                  <select
                    className="select-control"
                    value={txCategory}
                    onChange={(e) => setTxCategory(e.target.value)}
                  >
                    <option value="ALL">All Categories</option>
                    {allCategories.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field-group">
                  <label className="field-label">Review Filter</label>
                  <select
                    className="select-control"
                    value={txReviewFilter}
                    onChange={(e) => setTxReviewFilter(e.target.value)}
                  >
                    <option value="all">All Records</option>
                    <option value="low_confidence">Low Confidence Only</option>
                    <option value="duplicates">Potential Duplicates</option>
                    <option value="overrides">Manual Overrides</option>
                  </select>
                </div>
                <div className="field-group">
                  <label className="field-label">Sort By</label>
                  <div style={{ display: "flex", gap: 8 }}>
                    <select
                      className="select-control"
                      value={txSortBy}
                      onChange={(e) => setTxSortBy(e.target.value)}
                    >
                      <option value="date">Date</option>
                      <option value="amount">Amount</option>
                      <option value="confidence">Confidence</option>
                      <option value="category">Category</option>
                    </select>
                    <button
                      className="btn"
                      onClick={() => setTxAsc((v) => !v)}
                      title="Toggle sort direction"
                    >
                      {txAsc ? "ASC" : "DESC"}
                    </button>
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <a
                  className="btn btn-primary"
                  href={exportUrl}
                  download="filtered_transactions.csv"
                >
                  <FileSpreadsheet size={16} />
                  <span>Export Filtered CSV</span>
                </a>
                {workspace?.override_count > 0 && (
                  <button className="btn" onClick={handleResetOverrides}>
                    <RotateCcw size={15} />
                    <span>Reset Manual Overrides</span>
                  </button>
                )}
              </div>
            </div>

            {txData && (
              <>
                <div className="kpi-row-4">
                  <div className="kpi-card">
                    <span className="kpi-label">Matching Transactions</span>
                    <div className="kpi-value">{txData.total_matching}</div>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Filtered Total</span>
                    <div className="kpi-value">
                      {formatINR(txData.filtered_total_amount)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Low-Confidence Flagged</span>
                    <div className="kpi-value">{txData.low_confidence_count}</div>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Manual Overrides</span>
                    <div className="kpi-value">{txData.manual_override_count}</div>
                  </div>
                </div>

                <div className="panel">
                  <h3 className="panel-title">
                    Transactions Table (Change any Category dropdown to apply a session override)
                  </h3>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Date</th>
                          <th>Description</th>
                          <th>Amount</th>
                          <th>Type</th>
                          <th>Category (Editable)</th>
                          <th>Confidence</th>
                          <th>Source / Flags</th>
                        </tr>
                      </thead>
                      <tbody>
                        {txData.rows.map((row) => (
                          <tr key={row._row_id}>
                            <td>{row.date}</td>
                            <td>{row.raw_description}</td>
                            <td className="num">{formatINR(row.amount)}</td>
                            <td>{row.record_type}</td>
                            <td>
                              <select
                                className="select-control"
                                style={{ padding: "5px 8px", minWidth: 140 }}
                                value={row.category}
                                onChange={(e) =>
                                  handleCategoryOverride(row._row_id, e.target.value)
                                }
                              >
                                {allCategories.map((c) => (
                                  <option key={c} value={c}>
                                    {c}
                                  </option>
                                ))}
                              </select>
                            </td>
                            <td className="num">
                              {row.confidence !== null
                                ? `${Math.round(row.confidence * 100)}%`
                                : "—"}
                            </td>
                            <td>
                              <span className="badge badge-neutral">
                                {row.category_source}
                              </span>{" "}
                              {row.needs_review && (
                                <span className="badge badge-amber">Review</span>
                              )}{" "}
                              {row.is_potential_duplicate && (
                                <span className="badge badge-red">Duplicate?</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {/* TAB 3: EDA */}
        {activeTab === "eda" && edaData && (
          <div>
            <div className="kpi-row-4">
              <div className="kpi-card">
                <span className="kpi-label">Valid Records</span>
                <div className="kpi-value">{edaData.total_records}</div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Expense Records</span>
                <div className="kpi-value">{edaData.expense_records}</div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Mean / Median</span>
                <div className="kpi-value" style={{ fontSize: "1.35rem" }}>
                  {edaData.descriptive_stats?.mean
                    ? `${formatINR(edaData.descriptive_stats.mean, 0)} / ${formatINR(
                        edaData.descriptive_stats.median,
                        0
                      )}`
                    : "N/A"}
                </div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">IQR / Skewness</span>
                <div className="kpi-value" style={{ fontSize: "1.35rem" }}>
                  {edaData.descriptive_stats?.iqr !== undefined
                    ? `${formatINR(edaData.descriptive_stats.iqr, 0)} / ${
                        edaData.descriptive_stats.skewness
                      }`
                    : "N/A"}
                </div>
              </div>
            </div>

            <div className="grid-2">
              <div className="panel">
                <img
                  className="chart-img"
                  src={edaData.charts.histogram}
                  alt="Amount Distribution Histogram"
                />
              </div>
              <div className="panel">
                <img
                  className="chart-img"
                  src={edaData.charts.boxplot}
                  alt="Category Boxplot"
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="panel">
                <img
                  className="chart-img"
                  src={edaData.charts.daywise}
                  alt="Day-of-Week Spending"
                />
              </div>
              <div className="panel">
                <img
                  className="chart-img"
                  src={edaData.charts.heatmap}
                  alt="Monthly Category Heatmap"
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="panel">
                <h3 className="panel-title">Category-Wise Aggregation</h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Category</th>
                        <th>Type</th>
                        <th>Total</th>
                        <th>Share</th>
                        <th>Count</th>
                        <th>Mean</th>
                      </tr>
                    </thead>
                    <tbody>
                      {edaData.category_split.map((row) => (
                        <tr key={row.category}>
                          <td><strong>{row.category}</strong></td>
                          <td>{row.spending_type}</td>
                          <td className="num">{formatINR(row.amount)}</td>
                          <td className="num">{row.pct_of_spend}%</td>
                          <td className="num">{row.tx_count}</td>
                          <td className="num">{formatINR(row.avg_amount)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="panel">
                <h3 className="panel-title">IQR Statistical Outliers</h3>
                {edaData.outliers.length === 0 ? (
                  <p className="advisory-text">
                    No transactions exceeded category-level 1.5×IQR upper fences.
                  </p>
                ) : (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Date</th>
                          <th>Description</th>
                          <th>Category</th>
                          <th>Amount</th>
                          <th>Fence</th>
                        </tr>
                      </thead>
                      <tbody>
                        {edaData.outliers.map((o, i) => (
                          <tr key={i}>
                            <td>{o.date}</td>
                            <td>{o.description}</td>
                            <td>{o.category}</td>
                            <td className="num">{formatINR(o.amount)}</td>
                            <td className="num">{formatINR(o.iqr_upper_fence)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: BUDGET & RECOMMENDATIONS */}
        {activeTab === "budget" && budgetData && (
          <div>
            <div className="grid-split">
              <div className="panel">
                <h3 className="panel-title">Configure Category Budgets &amp; Essentials</h3>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 14 }}>
                  {allCategories
                    .filter((c) => c !== "Uncategorized")
                    .map((cat) => {
                      const isEss = essentialDraft.includes(cat);
                      return (
                        <button
                          key={cat}
                          className={`btn ${isEss ? "btn-teal" : ""}`}
                          style={{ padding: "5px 10px", fontSize: "0.84rem" }}
                          onClick={() =>
                            setEssentialDraft((prev) =>
                              prev.includes(cat)
                                ? prev.filter((x) => x !== cat)
                                : [...prev, cat]
                            )
                          }
                        >
                          {cat}: {isEss ? "Essential" : "Discretionary"}
                        </button>
                      );
                    })}
                </div>

                {Object.keys(budgetDraft).map((cat) => (
                  <div className="field-group" key={cat} style={{ marginBottom: 10 }}>
                    <label className="field-label">{cat} Monthly Limit (INR)</label>
                    <input
                      type="number"
                      min="0"
                      step="500"
                      className="input-control"
                      value={budgetDraft[cat]}
                      onChange={(e) =>
                        setBudgetDraft((prev) => ({
                          ...prev,
                          [cat]: Number(e.target.value),
                        }))
                      }
                    />
                  </div>
                ))}

                <button
                  className="btn btn-primary"
                  style={{ width: "100%", marginTop: 6 }}
                  onClick={() =>
                    applySettings({
                      category_budgets: budgetDraft,
                      essential_categories: essentialDraft,
                    })
                  }
                >
                  Save &amp; Apply Budget Limits
                </button>
              </div>

              <div>
                <div className="kpi-row-3">
                  <div className="kpi-card">
                    <span className="kpi-label">Planned Budget / Mo</span>
                    <div className="kpi-value">
                      {formatINR(budgetData.summary.planned_monthly_budget)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Actual Spend / Mo</span>
                    <div className="kpi-value">
                      {formatINR(budgetData.summary.avg_monthly)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Surplus / Deficit</span>
                    <div className="kpi-value">
                      {formatINR(budgetData.summary.monthly_surplus)}
                    </div>
                  </div>
                </div>

                <div className="panel" style={{ marginBottom: 16 }}>
                  <div className="field-label">
                    Savings Goal Progress (Target:{" "}
                    {formatINR(budgetData.summary.savings_goal_amount)} / mo)
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(
                            0,
                            budgetData.summary.savings_goal_amount > 0
                              ? (Math.max(0, budgetData.summary.monthly_surplus) /
                                  budgetData.summary.savings_goal_amount) *
                                  100
                              : 0
                          )
                        )}%`,
                      }}
                    />
                  </div>
                  <img
                    className="chart-img"
                    src={budgetData.charts.actual_vs_planned}
                    alt="Actual vs Planned Budget"
                  />
                </div>
              </div>
            </div>

            {/* File-Aware Spending Control Plan & Simulator */}
            <div className="advisory-banner">
              <h3 className="advisory-title">
                File-Aware Spending Control Plan — {budgetData.advisory.headline}
              </h3>
              <p className="advisory-text">{budgetData.advisory.diagnosis}</p>
            </div>

            {budgetData.advisory.control_targets?.length > 0 && (
              <div className="panel" style={{ marginBottom: 20 }}>
                <h3 className="panel-title">
                  Category Control Targets Derived from Your Active File
                </h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Category</th>
                        <th>Type</th>
                        <th>Actual / Mo</th>
                        <th>Suggested Cut</th>
                        <th>Target Cap / Mo</th>
                        <th>Savings / Mo</th>
                        <th>Top File Drivers</th>
                        <th>Rationale</th>
                      </tr>
                    </thead>
                    <tbody>
                      {budgetData.advisory.control_targets.map((ct) => (
                        <tr key={ct.category}>
                          <td><strong>{ct.category}</strong></td>
                          <td>{ct.spending_type}</td>
                          <td className="num">{formatINR(ct.actual_monthly)}</td>
                          <td className="num">{ct.suggested_cut_pct}%</td>
                          <td className="num">{formatINR(ct.suggested_monthly_cap)}</td>
                          <td className="num">{formatINR(ct.monthly_savings)}</td>
                          <td>{ct.top_merchants}</td>
                          <td>{ct.rationale}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <div className="grid-2">
              <div className="panel">
                <h3 className="panel-title">What-If Spending Control Simulator</h3>
                <div className="field-group" style={{ marginBottom: 12 }}>
                  <label className="field-label">
                    Reduce Discretionary Categories by <strong>{discTrimPct}%</strong>
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="50"
                    step="5"
                    className="range-slider"
                    value={discTrimPct}
                    onChange={(e) => setDiscTrimPct(Number(e.target.value))}
                  />
                </div>
                <div className="field-group" style={{ marginBottom: 16 }}>
                  <label className="field-label">
                    Optimize Essential Categories by <strong>{essTrimPct}%</strong>
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="30"
                    step="5"
                    className="range-slider"
                    value={essTrimPct}
                    onChange={(e) => setEssTrimPct(Number(e.target.value))}
                  />
                </div>
                {(() => {
                  const m = Math.max(1, budgetData.summary.total_months);
                  const discMo = budgetData.summary.discretionary_total / m;
                  const essMo = budgetData.summary.essential_total / m;
                  const otherMo = Math.max(
                    0,
                    budgetData.summary.avg_monthly - discMo - essMo
                  );
                  const simSpend =
                    discMo * (1 - discTrimPct / 100) +
                    essMo * (1 - essTrimPct / 100) +
                    otherMo;
                  const simSurplus = budgetData.summary.monthly_income - simSpend;
                  return (
                    <div className="grid-2" style={{ marginBottom: 0 }}>
                      <div className="kpi-card">
                        <span className="kpi-label">Simulated Spend / Mo</span>
                        <div className="kpi-value">{formatINR(simSpend)}</div>
                      </div>
                      <div className="kpi-card">
                        <span className="kpi-label">Simulated Surplus</span>
                        <div className="kpi-value">{formatINR(simSurplus)}</div>
                      </div>
                    </div>
                  );
                })()}
              </div>

              <div className="panel">
                <h3 className="panel-title">Ask Your Transaction File</h3>
                <div className="field-group" style={{ marginBottom: 12 }}>
                  <label className="field-label">Select Analysis Prompt</label>
                  <select
                    className="select-control"
                    value={questionKey}
                    onChange={(e) => setQuestionKey(e.target.value)}
                  >
                    <option value="Where is most of my money going?">
                      Where is most of my money going?
                    </option>
                    <option value="Which merchants cost me the most?">
                      Which merchants cost me the most?
                    </option>
                    <option value="How much do I need to cut to hit my savings goal?">
                      How much do I need to cut to hit my savings goal?
                    </option>
                    <option value="Which recurring or unusual expenses should I inspect?">
                      Which recurring or unusual expenses should I inspect?
                    </option>
                  </select>
                </div>
                <div className="advisory-banner" style={{ marginBottom: 0 }}>
                  <p className="advisory-text" style={{ color: "var(--text)" }}>
                    {questionAnswer}
                  </p>
                </div>
              </div>
            </div>

            <div className="panel" style={{ marginBottom: 20 }}>
              <h3 className="panel-title">Prioritized Rule-Based Recommendations</h3>
              <div className="alert-note">{budgetData.disclaimer}</div>
              {budgetData.recommendations.map((rec, i) => (
                <div key={i} className={`rec-card rec-${rec.severity}`}>
                  <div className="rec-header">
                    <span
                      className={`badge ${
                        rec.severity === "Critical"
                          ? "badge-red"
                          : rec.severity === "High"
                          ? "badge-amber"
                          : "badge-teal"
                      }`}
                    >
                      {rec.severity}
                    </span>
                    <span className="badge badge-neutral">{rec.scope}</span>
                    <span className="rec-title">{rec.title}</span>
                  </div>
                  <div className="rec-figures">
                    {Object.entries(rec.supporting_figures || {})
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(" | ")}
                  </div>
                  <p className="rec-body">{rec.explanation}</p>
                  <p className="rec-body">
                    <strong>Suggested Action:</strong> {rec.suggested_action}
                  </p>
                  {rec.estimated_impact && (
                    <div className="rec-figures">
                      <strong>Estimated Impact:</strong> {rec.estimated_impact}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div className="panel">
              <h3 className="panel-title">
                Statistical Expense Forecasting (Time-Aware Rolling-Origin Estimate)
              </h3>
              {!budgetData.forecast.available ? (
                <div className="alert-note">{budgetData.forecast.reason}</div>
              ) : (
                <>
                  <div className="kpi-row-4">
                    <div className="kpi-card">
                      <span className="kpi-label">
                        Estimate ({budgetData.forecast.next_month_label})
                      </span>
                      <div className="kpi-value">
                        {formatINR(budgetData.forecast.point_estimate)}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Selected Estimator</span>
                      <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                        {budgetData.forecast.selected_model}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Rolling CV MAE</span>
                      <div className="kpi-value">
                        {formatINR(budgetData.forecast.mae)}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Rolling CV RMSE</span>
                      <div className="kpi-value">
                        {formatINR(budgetData.forecast.rmse)}
                      </div>
                    </div>
                  </div>
                  <div className="grid-2" style={{ marginBottom: 0 }}>
                    {budgetData.charts.forecast && (
                      <img
                        className="chart-img"
                        src={budgetData.charts.forecast}
                        alt="Expense Forecast"
                      />
                    )}
                    <div>
                      <div className="table-wrap" style={{ marginBottom: 10 }}>
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Estimator</th>
                              <th>Rolling MAE</th>
                              <th>Rolling RMSE</th>
                              <th>Next Est.</th>
                            </tr>
                          </thead>
                          <tbody>
                            {budgetData.forecast.model_comparisons.map((m) => (
                              <tr key={m.model_name}>
                                <td><strong>{m.model_name}</strong></td>
                                <td className="num">{formatINR(m.mae)}</td>
                                <td className="num">{formatINR(m.rmse)}</td>
                                <td className="num">
                                  {formatINR(m.next_month_estimate)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {budgetData.forecast.limitations.map((lim, i) => (
                        <p key={i} className="rec-figures">
                          • {lim}
                        </p>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {/* TAB 5: ML & MODEL INSIGHTS */}
        {activeTab === "ml" && mlData?.metadata && (
          <div>
            <div className="kpi-row-4">
              <div className="kpi-card">
                <span className="kpi-label">Selected ML Model</span>
                <div className="kpi-value" style={{ fontSize: "1.3rem" }}>
                  {mlData.metadata.selected_model}
                </div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Untouched Test Accuracy</span>
                <div className="kpi-value">
                  {(mlData.metadata.test_metrics.accuracy * 100).toFixed(2)}%
                </div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Untouched Test Macro-F1</span>
                <div className="kpi-value">
                  {(mlData.metadata.test_metrics.macro_f1 * 100).toFixed(2)}%
                </div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Inner CV Macro-F1</span>
                <div className="kpi-value" style={{ fontSize: "1.3rem" }}>
                  {(mlData.metadata.cv_metrics.macro_f1_mean * 100).toFixed(2)}% ±{" "}
                  {(mlData.metadata.cv_metrics.macro_f1_std * 100).toFixed(2)}%
                </div>
              </div>
            </div>

            <div className="alert-note">
              <strong>Methodology:</strong> {mlData.metadata.evaluation_methodology} |{" "}
              Train: {mlData.metadata.dataset.train_rows} rows | Test:{" "}
              {mlData.metadata.dataset.test_rows} rows | Categories:{" "}
              {mlData.metadata.dataset.num_categories}
            </div>

            <div className="grid-2">
              <div className="panel">
                {mlData.charts.confusion_matrix && (
                  <img
                    className="chart-img"
                    src={mlData.charts.confusion_matrix}
                    alt="Confusion Matrix"
                  />
                )}
              </div>
              <div className="panel">
                {mlData.charts.model_comparison && (
                  <img
                    className="chart-img"
                    src={mlData.charts.model_comparison}
                    alt="Model Comparison"
                  />
                )}
              </div>
            </div>

            <div className="panel" style={{ marginBottom: 20 }}>
              <h3 className="panel-title">Candidate Model Comparison</h3>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>CV Macro-F1</th>
                      <th>CV Std</th>
                      <th>Test Accuracy</th>
                      <th>Test Macro-F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mlData.metadata.model_comparison.map((row) => (
                      <tr key={row.model}>
                        <td><strong>{row.model}</strong></td>
                        <td className="num">{row.cv_macro_f1_mean}</td>
                        <td className="num">±{row.cv_macro_f1_std}</td>
                        <td className="num">{row.test_accuracy}</td>
                        <td className="num">{row.test_macro_f1}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {mlData.metadata.legacy_model_comparison_on_same_test_set?.test_accuracy && (
                <p className="rec-figures" style={{ marginTop: 10 }}>
                  Legacy Baseline (
                  {mlData.metadata.legacy_model_comparison_on_same_test_set.model_name}
                  ) on same test set: Accuracy ={" "}
                  {(
                    mlData.metadata.legacy_model_comparison_on_same_test_set
                      .test_accuracy * 100
                  ).toFixed(2)}
                  %, Macro-F1 ={" "}
                  {(
                    mlData.metadata.legacy_model_comparison_on_same_test_set
                      .test_macro_f1 * 100
                  ).toFixed(2)}
                  %.
                </p>
              )}
            </div>

            <div className="panel">
              <h3 className="panel-title">Interactive Classification &amp; Confidence Sandbox</h3>
              <div className="field-group" style={{ marginBottom: 14 }}>
                <label className="field-label">Test Raw Transaction Description</label>
                <input
                  className="input-control"
                  value={sandboxText}
                  onChange={(e) => setSandboxText(e.target.value)}
                />
              </div>
              {sandboxResult && (
                <>
                  <div className="kpi-row-3">
                    <div className="kpi-card">
                      <span className="kpi-label">Predicted Category</span>
                      <div className="kpi-value">
                        {sandboxResult.predicted_category}
                      </div>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Confidence</span>
                      <div className="kpi-value">
                        {(sandboxResult.confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="kpi-card">
                      <span className="kpi-label">Review Status</span>
                      <div className="kpi-value" style={{ fontSize: "1.25rem" }}>
                        {sandboxResult.needs_review
                          ? "Flagged for Review"
                          : "Auto-Accepted"}
                      </div>
                    </div>
                  </div>
                  <p className="rec-figures">
                    Normalized tokens passed to TF-IDF: <code>{sandboxResult.normalized_tokens}</code>
                  </p>
                </>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
