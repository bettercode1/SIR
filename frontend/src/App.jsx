import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useTranslation } from "react-i18next";

const RAW_API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";
const API_BASE = String(RAW_API_BASE).replace(/\/+$/, "");

async function fetchJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const text = await res.text();
  if (!res.ok) {
    let message = res.statusText;
    if (text) {
      try {
        const body = JSON.parse(text);
        if (body.detail) {
          message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        } else {
          message = text;
        }
      } catch {
        message = text;
      }
    }
    throw new Error(message);
  }
  return text ? JSON.parse(text) : {};
}

function sanitizeStatusText(input) {
  return String(input ?? "")
    .replace(/[<>&"'`]/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 300);
}

function buildSerialIndex(records) {
  const map = new Map();
  for (const row of records) {
    const key = row.serial_no;
    if (key !== null && key !== undefined && key !== "") {
      map.set(Number(key), row);
    }
  }
  return map;
}

function isActionableRow(row) {
  return Boolean(row?.duplicate_flag || row?.anomaly_flag || Number(row?.booth_risk_score || 0) > 50);
}

function riskBand(score) {
  if (score > 60) return "high";
  if (score >= 30) return "medium";
  return "low";
}

function boothRiskClass(score) {
  const band = riskBand(score);
  if (band === "high") return "risk-high";
  if (band === "medium") return "risk-medium";
  return "risk-low";
}

function boothPriorityReason(row, t) {
  const duplicates = Number(row?.duplicate_count || 0);
  const anomalies = Number(row?.anomaly_count || 0);
  const score = Number(row?.risk_score || 0);
  const level = riskBand(score);
  const colorReason =
    level === "high"
      ? t("booth.priorityHigh")
      : level === "medium"
        ? t("booth.priorityMedium")
        : t("booth.priorityLow");

  if (anomalies > 0 && duplicates > 0) {
    return t("booth.reasonBoth", { colorReason });
  }
  if (anomalies > 0) {
    return t("booth.reasonAnomaly", { colorReason });
  }
  if (duplicates > 0) {
    return t("booth.reasonDuplicate", { colorReason });
  }
  return t("booth.reasonNone", { colorReason });
}

function confidenceScoreClass(score) {
  if (score > 80) return "risk-high";
  if (score >= 50) return "risk-medium";
  return "risk-low";
}

function objectionBadgeClass(category) {
  const normalizedCategory = String(category || "").trim().toLowerCase();
  if (normalizedCategory === "wrongful deletion") return "objection-badge-danger";
  if (normalizedCategory === "data error") return "objection-badge-warning";
  if (normalizedCategory === "missing voter") return "objection-badge-info";
  return "objection-badge-default";
}

function objectionCategoryLabel(category, t) {
  const normalizedCategory = String(category || "").trim().toLowerCase();
  if (!normalizedCategory) return t("common.unknown", { defaultValue: "Unknown" });
  return t(`objectionCategory.${normalizedCategory}`, { defaultValue: category });
}

function normalizeSerial(serial) {
  if (serial === null || serial === undefined || serial === "") return "";
  return String(serial).trim();
}

function extractSerialFromObjectionText(text) {
  const safeText = String(text || "");
  const match = safeText.match(/Serial:\s*([^|]+)/i);
  return match ? normalizeSerial(match[1]) : "";
}

function statusBadge(row, t) {
  if (Boolean(row?.anomaly_flag)) {
    return <span className="badge badge-anomaly">{t("status.anomaly")}</span>;
  }
  if (Boolean(row?.duplicate_flag)) {
    return <span className="badge badge-duplicate">{t("status.duplicate")}</span>;
  }
  return <span className="badge badge-clean">{t("status.clean")}</span>;
}

const boothCandidates = [
  "booth_id",
  "booth",
  "booth_no",
  "booth number",
  "polling_booth",
  "polling booth",
  "polling station",
  "ps_no",
  "ps no",
  "part_no",
  "part no",
  "area",
  "ward",
  "constituency",
  "ac",
  "बूथ",
  "भाग क्रमांक",
];
const normalizedBoothCandidates = new Set(boothCandidates.map((item) => normalizeHeader(item)));

function normalizeHeader(name) {
  return String(name || "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "_");
}

function resolveBoothId(row) {
  const original = row?.original_row_data;
  if (!original || typeof original !== "object") return "";
  const entries = Object.entries(original);
  const match = entries.find(([key]) => normalizedBoothCandidates.has(normalizeHeader(key)));
  if (!match) return "";
  return String(match[1] || "");
}

function parseBoothNumber(value) {
  const label = String(value ?? "");
  const match = label.match(/\d+/);
  if (!match) return Number.POSITIVE_INFINITY;
  return Number(match[0]);
}

function todayIsoDate() {
  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function surveyStatusClass(status) {
  return String(status || "").toLowerCase() === "completed" ? "badge-clean" : "badge-duplicate";
}

export default function App() {
  const { t, i18n } = useTranslation();
  const [records, setRecords] = useState([]);
  const [meta, setMeta] = useState({
    total_records: 0,
    total_duplicates_found: 0,
    total_duplicate_groups: 0,
    total_objections: 0,
    total_anomalies: 0,
  });
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const [objectionText, setObjectionText] = useState("");
  const [classificationResult, setClassificationResult] = useState(null);
  const [objections, setObjections] = useState([]);
  const [recentQueries, setRecentQueries] = useState([]);
  const [anomalies, setAnomalies] = useState([]);
  const [boothInsights, setBoothInsights] = useState([]);
  const [rowFilter, setRowFilter] = useState("all");
  const [refreshing, setRefreshing] = useState(false);
  const [isClassifying, setIsClassifying] = useState(false);
  const [selectedBoothRoute, setSelectedBoothRoute] = useState("");
  const [routeData, setRouteData] = useState([]);
  const [routeTotalPoints, setRouteTotalPoints] = useState(0);
  const [rowObjectionBusy, setRowObjectionBusy] = useState({});
  const [rowObjectionDrafts, setRowObjectionDrafts] = useState({});
  const [activeObjectionSerial, setActiveObjectionSerial] = useState("");
  const [isSchedulerOpen, setIsSchedulerOpen] = useState(false);
  const [schedulerBusy, setSchedulerBusy] = useState(false);
  const [scheduledSurveys, setScheduledSurveys] = useState([]);
  const [scheduleForm, setScheduleForm] = useState({
    booth_id: "",
    date: todayIsoDate(),
    time: "",
  });
  const mapContainerRef = useRef(null);
  const leafletMapRef = useRef(null);

  const actionableRecords = useMemo(() => records.filter(isActionableRow), [records]);
  const highRiskBooths = useMemo(
    () => boothInsights.filter((item) => Number(item.risk_score || 0) > 60).length,
    [boothInsights],
  );
  const maxBoothVoters = useMemo(
    () => Math.max(1, ...boothInsights.map((item) => Number(item.total_voters || 0))),
    [boothInsights],
  );
  const rankedBoothInsights = useMemo(() => {
    return [...boothInsights]
      .sort((a, b) => {
        const riskDiff = Number(b.risk_score || 0) - Number(a.risk_score || 0);
        if (riskDiff !== 0) return riskDiff;
        const anomalyDiff = Number(b.anomaly_count || 0) - Number(a.anomaly_count || 0);
        if (anomalyDiff !== 0) return anomalyDiff;
        const duplicateDiff = Number(b.duplicate_count || 0) - Number(a.duplicate_count || 0);
        if (duplicateDiff !== 0) return duplicateDiff;
        const boothNumberDiff = parseBoothNumber(a.booth_id) - parseBoothNumber(b.booth_id);
        if (boothNumberDiff !== 0) return boothNumberDiff;
        return String(a.booth_id || "").localeCompare(String(b.booth_id || ""));
      })
      .map((item, index) => ({ ...item, rank: index + 1 }));
  }, [boothInsights]);
  const routeBooths = useMemo(() => {
    const source = boothInsights.length > 0 ? boothInsights.map((item) => String(item.booth_id || "")) : records.map(resolveBoothId);
    return [...new Set(source.filter(Boolean))].sort((a, b) => {
      const boothNumberDiff = parseBoothNumber(a) - parseBoothNumber(b);
      if (boothNumberDiff !== 0) return boothNumberDiff;
      return a.localeCompare(b);
    });
  }, [boothInsights, records]);
  const schedulerStats = useMemo(() => {
    const total = scheduledSurveys.length;
    const completed = scheduledSurveys.filter((item) => String(item.status || "").toLowerCase() === "completed").length;
    return {
      total,
      completed,
      remaining: Math.max(total - completed, 0),
    };
  }, [scheduledSurveys]);
  const todayScheduleBooths = useMemo(() => {
    const today = todayIsoDate();
    const set = new Set();
    for (const item of scheduledSurveys) {
      if (String(item.date || "") === today) {
        set.add(String(item.booth_id || ""));
      }
    }
    return set;
  }, [scheduledSurveys]);
  const filteredRows = useMemo(() => {
    if (rowFilter === "duplicates") return actionableRecords.filter((row) => Boolean(row.duplicate_flag));
    if (rowFilter === "anomalies") return actionableRecords.filter((row) => row.anomaly_flag === true);
    if (rowFilter === "highRisk")
      return actionableRecords.filter((row) => Number(row.booth_risk_score || 0) > 50);
    return actionableRecords;
  }, [actionableRecords, rowFilter]);
  const objectionCategoryBySerial = useMemo(() => {
    const serialToCategory = new Map();
    for (const item of objections) {
      const serial = extractSerialFromObjectionText(item.input_text);
      if (!serial) continue;
      serialToCategory.set(serial, item.category || "Unknown");
    }
    return serialToCategory;
  }, [objections]);
  const loadProcessed = useCallback(async () => {
    const data = await fetchJson("/processed-data");
    setRecords(data.records || []);
    setMeta(
      data.meta || {
        total_records: (data.records || []).length,
        total_duplicates_found: 0,
        total_duplicate_groups: 0,
        total_objections: 0,
        total_anomalies: 0,
      },
    );
  }, []);

  const loadBoothInsights = useCallback(async () => {
    const data = await fetchJson("/booth-insights");
    setBoothInsights(data.booth_insights || []);
  }, []);

  const loadObjections = useCallback(async () => {
    const data = await fetchJson("/objections");
    setObjections(data.objections || []);
  }, []);

  const loadScheduledSurveys = useCallback(async () => {
    const data = await fetchJson("/schedule-survey");
    setScheduledSurveys(Array.isArray(data.schedules) ? data.schedules : []);
  }, []);

  const refreshAll = useCallback(async () => {
    setRefreshing(true);
    try {
      await Promise.all([loadProcessed(), loadObjections(), loadBoothInsights(), loadScheduledSurveys()]);
    } finally {
      setRefreshing(false);
    }
  }, [loadProcessed, loadObjections, loadBoothInsights, loadScheduledSurveys]);

  useEffect(() => {
    const boot = async () => {
      try {
        await Promise.all([loadProcessed(), loadBoothInsights(), loadScheduledSurveys()]);
      } catch {
        /* cold start without processed file is fine */
      }
      try {
        await loadObjections();
      } catch {
        /* optional */
      }
    };
    boot();
  }, [loadProcessed, loadObjections, loadBoothInsights, loadScheduledSurveys]);

  const onUpload = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setBusy(true);
    setMessage(null);

    const form = new FormData();
    form.append("file", file);
    form.append("name_threshold", "85");

    try {
      await fetchJson("/upload", { method: "POST", body: form });
      await Promise.all([loadProcessed(), loadObjections(), loadBoothInsights()]);
      setAnomalies([]);
      setMessage({ type: "success", text: t("alerts.uploadSuccess") });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("alerts.uploadFailed")) });
    } finally {
      setBusy(false);
    }
  };

  const runAnalysis = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const res = await fetchJson("/run-analysis", { method: "POST" });
      const refreshed = await fetchJson("/processed-data");
      const refreshedRecords = Array.isArray(refreshed.records) ? [...refreshed.records] : [];
      setRecords(refreshedRecords);
      setMeta(
        refreshed.meta || {
          total_records: refreshedRecords.length,
          total_duplicates_found: 0,
          total_duplicate_groups: 0,
          total_objections: 0,
          total_anomalies: 0,
        },
      );
      setAnomalies(res.anomalies || []);
      setBoothInsights(res.booth_insights || []);
      setMessage({ type: "success", text: t("alerts.analysisSuccess") });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("alerts.analysisFailed")) });
    } finally {
      setBusy(false);
    }
  };

  const onClassify = async () => {
    const text = objectionText.trim();
    if (!text) {
      setMessage({ type: "error", text: t("alerts.enterObjection") });
      return;
    }
    setBusy(true);
    setIsClassifying(true);
    setMessage(null);
    try {
      const res = await fetchJson("/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      setClassificationResult(res.category || "");
      setRecentQueries((prev) => [
        { input_text: text, category: res.category || "Unknown" },
        ...prev,
      ].slice(0, 5));
      setObjectionText("");
      await Promise.all([loadObjections(), loadProcessed()]);
      setMessage({ type: "success", text: t("alerts.classifySaved") });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("alerts.classificationFailed")) });
    } finally {
      setIsClassifying(false);
      setBusy(false);
    }
  };

  const classifyRowObjection = async (row, objectionInput) => {
    const serial = normalizeSerial(row?.serial_no);
    if (!serial) {
      setMessage({ type: "error", text: t("alerts.rowMissingSerial") });
      return;
    }
    const text = String(objectionInput || "").trim();
    if (!text) {
      setMessage({ type: "error", text: t("alerts.rowEnterObjection") });
      return;
    }
    const payloadText = `Row Objection | Serial: ${serial} | Text: ${text}`;
    setRowObjectionBusy((prev) => ({ ...prev, [serial]: true }));
    setMessage(null);
    try {
      const res = await fetchJson("/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: payloadText }),
      });
      const category = res.category || "Unknown";
      setClassificationResult(category);
      setRecentQueries((prev) => [{ input_text: payloadText, category }, ...prev].slice(0, 5));
      await Promise.all([loadObjections(), loadProcessed()]);
      setMessage({ type: "success", text: t("alerts.rowSaved", { serial }) });
      setRowObjectionDrafts((prev) => ({ ...prev, [serial]: "" }));
      setActiveObjectionSerial("");
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("alerts.rowFailed")) });
    } finally {
      setRowObjectionBusy((prev) => {
        const next = { ...prev };
        delete next[serial];
        return next;
      });
    }
  };

  const downloadOutputPdf = async () => {
    setBusy(true);
    setMessage(null);
    try {
      const link = document.createElement("a");
      link.href = `${API_BASE}/download-output-pdf`;
      link.download = "action_report.pdf";
      link.rel = "noopener";
      document.body.appendChild(link);
      link.click();
      link.remove();
      setMessage({ type: "success", text: t("alerts.pdfDownloaded") });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("alerts.pdfFailed")) });
    } finally {
      setBusy(false);
    }
  };

  const generateRoute = async (boothId) => {
    const safeBooth = String(boothId || "").trim();
    if (!safeBooth) {
      setMessage({ type: "error", text: t("route.selectBeforeGenerate") });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const res = await fetchJson("/optimize-route", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ booth_id: safeBooth }),
      });
      setSelectedBoothRoute(safeBooth);
      setRouteData(res.route || []);
      setRouteTotalPoints(Number(res.total_points || 0));
      setMessage({ type: "success", text: t("route.generated", { booth: safeBooth }) });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("route.generationFailed")) });
    } finally {
      setBusy(false);
    }
  };

  const onViewRoute = async (boothId) => {
    await generateRoute(boothId);
  };

  const openScheduler = () => {
    setIsSchedulerOpen(true);
    setScheduleForm((prev) => ({
      ...prev,
      booth_id: selectedBoothRoute || prev.booth_id || routeBooths[0] || "",
    }));
  };

  const closeScheduler = () => {
    setIsSchedulerOpen(false);
  };

  const submitScheduleSurvey = async () => {
    const boothId = String(scheduleForm.booth_id || "").trim();
    const date = String(scheduleForm.date || "").trim();
    const time = String(scheduleForm.time || "").trim();

    if (!boothId || !date) {
      setMessage({ type: "error", text: t("scheduler.required") });
      return;
    }

    setSchedulerBusy(true);
    setMessage(null);
    try {
      await fetchJson("/schedule-survey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          booth_id: boothId,
          date,
          time: time || null,
        }),
      });
      await loadScheduledSurveys();
      setScheduleForm((prev) => ({ ...prev, time: "" }));
      setMessage({ type: "success", text: t("scheduler.saved") });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("scheduler.failed")) });
    } finally {
      setSchedulerBusy(false);
    }
  };

  const markScheduleCompleted = async (scheduleId) => {
    setSchedulerBusy(true);
    setMessage(null);
    try {
      await fetchJson("/complete-survey", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ schedule_id: scheduleId }),
      });
      await loadScheduledSurveys();
      setMessage({ type: "success", text: t("scheduler.marked") });
    } catch (err) {
      setMessage({ type: "error", text: sanitizeStatusText(err.message || t("scheduler.markFailed")) });
    } finally {
      setSchedulerBusy(false);
    }
  };

  useEffect(() => {
    if (!mapContainerRef.current) return;
    if (leafletMapRef.current) {
      leafletMapRef.current.remove();
      leafletMapRef.current = null;
    }
    if (routeData.length === 0) return;

    const firstPoint = routeData[0];
    const map = L.map(mapContainerRef.current, { scrollWheelZoom: true }).setView(
      [Number(firstPoint.lat), Number(firstPoint.lng)],
      15,
    );
    leafletMapRef.current = map;

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);

    const polylinePoints = routeData.map((point) => [Number(point.lat), Number(point.lng)]);
    L.polyline(polylinePoints, { color: "#2563eb", weight: 4 }).addTo(map);

    const startIcon = L.divIcon({
      className: "route-marker route-start",
      html: "S",
      iconSize: [26, 26],
      iconAnchor: [13, 13],
    });
    const endIcon = L.divIcon({
      className: "route-marker route-end",
      html: "E",
      iconSize: [26, 26],
      iconAnchor: [13, 13],
    });

    L.marker(polylinePoints[0], { icon: startIcon }).addTo(map).bindPopup(t("route.start"));
    L.marker(polylinePoints[polylinePoints.length - 1], { icon: endIcon }).addTo(map).bindPopup(t("route.end"));
    routeData.forEach((point) => {
      L.circleMarker([Number(point.lat), Number(point.lng)], {
        radius: 4,
        color: "#1d4ed8",
        fillColor: "#60a5fa",
        fillOpacity: 0.9,
      })
        .addTo(map)
        .bindTooltip(
          t("route.mapStepTooltip", {
            step: point.step,
            serial: point.serial_no ?? t("common.na"),
          }),
        );
    });

    map.fitBounds(polylinePoints, { padding: [30, 30] });

    return () => {
      map.remove();
      leafletMapRef.current = null;
    };
  }, [routeData, t]);

  useEffect(() => {
    if (!selectedBoothRoute) return;
    setScheduleForm((prev) => ({ ...prev, booth_id: selectedBoothRoute }));
  }, [selectedBoothRoute]);

  return (
    <div className="app">
      <div className="app-head">
        <div>
          <h1>{t("header.title")}</h1>
          <p className="subtitle">{t("header.subtitle")}</p>
        </div>
        <div className="language-switcher">
          <label htmlFor="languageSelect">{t("language.switchLabel")}</label>
          <select
            id="languageSelect"
            value={i18n.language}
            onChange={(event) => i18n.changeLanguage(event.target.value)}
          >
            <option value="en">{t("language.english")}</option>
            <option value="mr">{t("language.marathi")}</option>
          </select>
        </div>
      </div>

      <div className="toolbar">
        <label className="upload-btn primary">
          <input
            type="file"
            accept=".csv,.xlsx,.pdf,application/pdf,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            disabled={busy}
            onChange={onUpload}
          />
          <span className={busy ? "btn-spinner" : ""} aria-hidden={busy ? "true" : "false"} />
          {busy ? t("common.processing") : t("toolbar.upload")}
        </label>
        <button type="button" className="primary" onClick={runAnalysis} disabled={busy || refreshing || records.length === 0}>
          <span className={busy ? "btn-spinner" : ""} aria-hidden={busy ? "true" : "false"} />
          {busy ? t("common.running") : t("toolbar.runAnalysis")}
        </button>
        <button type="button" onClick={refreshAll} disabled={busy || refreshing}>
          <span className={refreshing ? "btn-spinner" : ""} aria-hidden={refreshing ? "true" : "false"} />
          {refreshing ? t("common.refreshing") : t("toolbar.refreshData")}
        </button>
        <button type="button" onClick={downloadOutputPdf} disabled={busy || actionableRecords.length === 0}>
          {t("toolbar.downloadPdf")}
        </button>
        <a
          href="https://sir-2.vercel.app/"
          className={`toolbar-link ${busy ? "disabled" : ""}`}
          aria-disabled={busy ? "true" : "false"}
          onClick={(event) => {
            if (busy) event.preventDefault();
          }}
          title="Open Smart Voter Dashboard"
        >
          Smart Voter Dashboard
        </a>
      </div>

      {message && (
        <div className={`banner ${message.type === "error" ? "error" : "success"}`}>{message.text}</div>
      )}

      <div className="metrics">
        <div className="metric-card">
          <div className="metric-icon" aria-hidden="true">
            📊
          </div>
          <div className="metric-label">{t("metrics.totalRecords", { defaultValue: "Total records" })}</div>
          <div className="metric-value">{meta.total_records ?? records.length}</div>
        </div>
        <div className="metric-card">
          <div className="metric-icon" aria-hidden="true">
            👥
          </div>
          <div className="metric-label">{t("metrics.duplicateCount", { defaultValue: "Duplicate count" })}</div>
          <div className="metric-value">{meta.total_duplicates_found ?? 0}</div>
        </div>
        <div className="metric-card">
          <div className="metric-icon" aria-hidden="true">
            📣
          </div>
          <div className="metric-label">{t("metrics.totalObjections", { defaultValue: "Total objections" })}</div>
          <div className="metric-value">{meta.total_objections ?? objections.length}</div>
        </div>
        <div className="metric-card">
          <div className="metric-icon" aria-hidden="true">
            🚨
          </div>
          <div className="metric-label">{t("metrics.totalAnomalies", { defaultValue: "Total anomalies" })}</div>
          <div className="metric-value">{meta.total_anomalies ?? 0}</div>
        </div>
        <div className="metric-card risk">
          <div className="metric-icon" aria-hidden="true">
            ⚠️
          </div>
          <div className="metric-label">{t("metrics.highRiskBooths", { defaultValue: "High risk booths" })}</div>
          <div className="metric-value">{highRiskBooths}</div>
        </div>
      </div>

      <div className="grid-panels">
        <section className="panel anomaly-panel">
          <div className="section-head">
            <h2>{t("anomaly.title", { defaultValue: "Booth anomaly summary" })}</h2>
          </div>
          <div className="table-wrap nested">
            <table>
              <thead>
                <tr>
                  <th>{t("anomaly.boothArea", { defaultValue: "Booth / area" })}</th>
                  <th>{t("anomaly.voters", { defaultValue: "Voters" })}</th>
                  <th>{t("anomaly.anomaly", { defaultValue: "Anomaly" })}</th>
                </tr>
              </thead>
              <tbody>
                {anomalies.length === 0 && (
                  <tr>
                    <td colSpan={3} className="muted">
                      {t("anomaly.empty", { defaultValue: "No anomaly results yet. Upload data and run analysis." })}
                    </td>
                  </tr>
                )}
                {anomalies.map((row) => {
                  const flagged = Boolean(row.anomaly_flag);
                  return (
                    <tr key={row.booth_id} className={flagged ? "anomaly-row" : ""}>
                      <td className="mono">{row.booth_id}</td>
                      <td>{row.voter_count}</td>
                      <td>
                        {flagged
                          ? t("common.trueLabel", { defaultValue: "True" })
                          : t("common.falseLabel", { defaultValue: "False" })}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="panel booth-intelligence">
        <div className="section-head">
          <h2>{t("booth.title", { defaultValue: "Booth-level intelligence" })}</h2>
        </div>
        <div className="charts-grid">
          <div className="chart-card">
            <h3>{t("booth.votersPerBooth", { defaultValue: "Voters per booth" })}</h3>
            <div className="mini-chart">
              {boothInsights.length === 0 && (
                <div className="muted">{t("booth.emptyInsights", { defaultValue: "No booth insights yet. Run analysis." })}</div>
              )}
              {boothInsights.map((item) => {
                const voters = Number(item.total_voters || 0);
                const width = Math.max(4, Math.round((voters / maxBoothVoters) * 100));
                return (
                  <div key={`voters-${item.booth_id}`} className="bar-row">
                    <span className="bar-label mono">{item.booth_id}</span>
                    <div className="bar-track">
                      <div className="bar-fill voters" style={{ width: `${width}%` }} />
                    </div>
                    <span className="bar-value">{voters}</span>
                  </div>
                );
              })}
            </div>
          </div>
          <div className="chart-card">
            <h3>{t("booth.ranking", { defaultValue: "Booth ranking (priority)" })}</h3>
            <div className="mini-chart">
              {boothInsights.length === 0 && (
                <div className="muted">{t("booth.emptyInsights", { defaultValue: "No booth insights yet. Run analysis." })}</div>
              )}
              {rankedBoothInsights.map((item) => {
                const score = Number(item.risk_score || 0);
                const duplicates = Number(item.duplicate_count || 0);
                const anomaliesCount = Number(item.anomaly_count || 0);
                const reason = boothPriorityReason(item, t);
                const riskClass = boothRiskClass(score);
                return (
                  <div
                    key={`risk-${item.booth_id}`}
                    className="bar-row rank-row has-tooltip"
                  >
                    <span className="bar-label bar-label-rank mono">
                      #{item.rank} {item.booth_id}
                    </span>
                    <div className="bar-track">
                      <div className={`bar-fill ${riskClass}`} style={{ width: `${score}%` }} />
                    </div>
                    <span className="bar-value mono">{duplicates + anomaliesCount}</span>
                    <div className="booth-tooltip" role="tooltip">
                      <div className="tooltip-title mono">
                        {t("booth.tooltipTitle", {
                          defaultValue: "Booth {{boothId}} - Rank #{{rank}}",
                          boothId: item.booth_id,
                          rank: item.rank,
                        })}
                      </div>
                      <div className="tooltip-body">
                        <div>
                          <strong>{t("booth.tooltipDuplicate", { defaultValue: "Duplicate count:" })}</strong> {duplicates}
                        </div>
                        <div>
                          <strong>{t("booth.tooltipAnomaly", { defaultValue: "Anomaly count:" })}</strong> {anomaliesCount}
                        </div>
                        <div>
                          <strong>{t("booth.tooltipColorReason", { defaultValue: "Color reason:" })}</strong> {reason}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <div className="table-wrap nested">
          <table>
            <thead>
              <tr>
                <th>{t("booth.tableBooth", { defaultValue: "Booth" })}</th>
                <th>{t("booth.tableTotalVoters", { defaultValue: "Total voters" })}</th>
                <th>{t("booth.tableDuplicateCount", { defaultValue: "Duplicate count" })}</th>
                <th>{t("booth.tableAnomalyCount", { defaultValue: "Anomaly count" })}</th>
                <th>{t("booth.tablePriorityRank", { defaultValue: "Priority rank" })}</th>
                <th>{t("booth.tableRoute", { defaultValue: "Route" })}</th>
              </tr>
            </thead>
            <tbody>
              {boothInsights.length === 0 && (
                <tr>
                  <td colSpan={6} className="muted">
                    {t("booth.empty", { defaultValue: "No booth insights available." })}
                  </td>
                </tr>
              )}
              {rankedBoothInsights.map((row) => (
                <tr key={`booth-table-${row.booth_id}`} title={boothPriorityReason(row, t)}>
                  <td className="mono">
                    {row.booth_id}
                    {todayScheduleBooths.has(String(row.booth_id || "")) ? (
                      <span
                        className="today-tag"
                        title={t("booth.scheduledToday", { defaultValue: "Scheduled for today" })}
                      >
                        {t("common.today", { defaultValue: "Today" })}
                      </span>
                    ) : null}
                  </td>
                  <td>{row.total_voters}</td>
                  <td>{row.duplicate_count}</td>
                  <td>{row.anomaly_count}</td>
                  <td className={boothRiskClass(Number(row.risk_score || 0))}>#{row.rank}</td>
                  <td>
                    <button
                      type="button"
                      className="table-btn"
                      onClick={() => onViewRoute(row.booth_id)}
                      disabled={busy || refreshing}
                    >
                      {t("booth.viewRoute", { defaultValue: "View Route" })}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel route-panel">
        <div className="section-head route-head">
          <h2>{t("route.title", { defaultValue: "Route Visualization" })}</h2>
          <button
            type="button"
            className="scheduler-icon-btn"
            onClick={openScheduler}
            disabled={busy || refreshing}
            title={t("route.openScheduler", { defaultValue: "Open Survey Scheduler" })}
            aria-label={t("route.openScheduler", { defaultValue: "Open Survey Scheduler" })}
          >
            <span className="scheduler-icon" aria-hidden="true">
              📅
            </span>
          </button>
        </div>
        <p className="muted">
          {t("route.description", {
            defaultValue: "Simulate BLO household movement with nearest-neighbor route optimization.",
          })}
        </p>
        <div className="route-controls">
          <select
            value={selectedBoothRoute}
            onChange={(event) => setSelectedBoothRoute(event.target.value)}
            disabled={busy || refreshing || routeBooths.length === 0}
          >
            <option value="">{t("route.selectBooth", { defaultValue: "Select booth" })}</option>
            {routeBooths.map((boothId) => (
              <option key={`route-booth-${boothId}`} value={boothId}>
                {boothId}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="primary"
            onClick={() => generateRoute(selectedBoothRoute)}
            disabled={busy || refreshing || !selectedBoothRoute}
          >
            {t("route.generateRoute", { defaultValue: "Generate Route" })}
          </button>
          <span className="muted">
            {t("route.totalPoints", { defaultValue: "Total points: {{count}}", count: routeTotalPoints })}
          </span>
        </div>
        <div ref={mapContainerRef} className="route-map">
          {routeData.length === 0 && (
            <div className="route-placeholder muted">
              {t("route.placeholder", { defaultValue: "Generate a route to view the map." })}
            </div>
          )}
        </div>
        <div className="route-steps">
          <h3 className="section-title">{t("route.stepsTitle", { defaultValue: "Route steps" })}</h3>
          <ul>
            {routeData.length === 0 && <li className="muted">{t("route.noRoute", { defaultValue: "No route generated yet." })}</li>}
            {routeData.map((step) => (
              <li key={`route-step-${step.step}`}>
                {t("route.stepLine", {
                  defaultValue: "Step {{step}}: Serial {{serial}} ({{lat}}, {{lng}})",
                  step: step.step,
                  serial: step.serial_no ?? t("common.na", { defaultValue: "N/A" }),
                  lat: Number(step.lat).toFixed(5),
                  lng: Number(step.lng).toFixed(5),
                })}
              </li>
            ))}
          </ul>
        </div>
      </section>

      {isSchedulerOpen ? (
        <div
          className="scheduler-overlay"
          role="dialog"
          aria-modal="true"
          aria-label={t("scheduler.dialogLabel", { defaultValue: "Survey Scheduler Panel" })}
        >
          <div className="scheduler-panel">
            <div className="scheduler-head">
              <h3>{t("scheduler.title", { defaultValue: "Schedule Survey" })}</h3>
              <button type="button" className="table-btn" onClick={closeScheduler} disabled={schedulerBusy}>
                {t("scheduler.close", { defaultValue: "Close" })}
              </button>
            </div>

            <div className="scheduler-form">
              <label>
                {t("scheduler.booth", { defaultValue: "Booth" })}
                <select
                  value={scheduleForm.booth_id}
                  onChange={(event) =>
                    setScheduleForm((prev) => ({
                      ...prev,
                      booth_id: event.target.value,
                    }))
                  }
                  disabled={schedulerBusy || routeBooths.length === 0}
                >
                  <option value="">{t("route.selectBooth", { defaultValue: "Select booth" })}</option>
                  {routeBooths.map((boothId) => (
                    <option key={`schedule-booth-${boothId}`} value={boothId}>
                      {boothId}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                {t("scheduler.date", { defaultValue: "Date" })}
                <input
                  type="date"
                  value={scheduleForm.date}
                  onChange={(event) =>
                    setScheduleForm((prev) => ({
                      ...prev,
                      date: event.target.value,
                    }))
                  }
                  disabled={schedulerBusy}
                />
              </label>
              <label>
                {t("scheduler.timeSlot", { defaultValue: "Time slot (optional)" })}
                <input
                  type="time"
                  value={scheduleForm.time}
                  onChange={(event) =>
                    setScheduleForm((prev) => ({
                      ...prev,
                      time: event.target.value,
                    }))
                  }
                  disabled={schedulerBusy}
                />
              </label>
              <button
                type="button"
                className="primary"
                onClick={submitScheduleSurvey}
                disabled={schedulerBusy || !scheduleForm.booth_id || !scheduleForm.date}
              >
                {schedulerBusy
                  ? t("common.saving", { defaultValue: "Saving..." })
                  : t("scheduler.scheduleSurvey", { defaultValue: "Schedule Survey" })}
              </button>
            </div>

            <div className="scheduler-stats">
              <div className="scheduler-stat-card">
                <div className="muted small">{t("scheduler.totalAssigned", { defaultValue: "Total booths assigned" })}</div>
                <div className="metric-value">{schedulerStats.total}</div>
              </div>
              <div className="scheduler-stat-card">
                <div className="muted small">{t("scheduler.completedSurveys", { defaultValue: "Completed surveys" })}</div>
                <div className="metric-value">{schedulerStats.completed}</div>
              </div>
              <div className="scheduler-stat-card">
                <div className="muted small">{t("scheduler.remainingSurveys", { defaultValue: "Remaining surveys" })}</div>
                <div className="metric-value">{schedulerStats.remaining}</div>
              </div>
            </div>

            <div className="table-wrap nested">
              <table>
                <thead>
                  <tr>
                    <th>{t("scheduler.boothId", { defaultValue: "Booth ID" })}</th>
                    <th>{t("scheduler.date", { defaultValue: "Date" })}</th>
                    <th>{t("scheduler.status", { defaultValue: "Status" })}</th>
                    <th>{t("scheduler.action", { defaultValue: "Action" })}</th>
                  </tr>
                </thead>
                <tbody>
                  {scheduledSurveys.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="muted">
                        {t("scheduler.empty", { defaultValue: "No surveys scheduled yet." })}
                      </td>
                    </tr>
                  ) : (
                    scheduledSurveys.map((item) => {
                      const isCompleted = String(item.status || "").toLowerCase() === "completed";
                      const isToday = String(item.date || "") === todayIsoDate();
                      return (
                        <tr key={item.schedule_id} className={isToday ? "today-row" : ""}>
                          <td className="mono">{item.booth_id}</td>
                          <td className="mono">
                            {item.date}
                            {item.time ? ` ${item.time}` : ""}
                          </td>
                          <td>
                            <span className={`badge ${surveyStatusClass(item.status)}`}>
                              {isCompleted
                                ? t("scheduler.completed", { defaultValue: "Completed" })
                                : t("scheduler.pending", { defaultValue: "Pending" })}
                            </span>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="table-btn"
                              onClick={() => markScheduleCompleted(item.schedule_id)}
                              disabled={schedulerBusy || isCompleted}
                            >
                              {t("scheduler.markCompleted", { defaultValue: "Mark as Completed" })}
                            </button>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      ) : null}

      <div className="table-wrap main-table">
        <div className="table-tools">
          <label htmlFor="rowFilter" className="muted">
            {t("rows.filterRows", { defaultValue: "Filter rows" })}
          </label>
          <select
            id="rowFilter"
            value={rowFilter}
            onChange={(event) => setRowFilter(event.target.value)}
            disabled={busy || refreshing}
          >
            <option value="all">{t("rows.allActionable", { defaultValue: "All actionable rows" })}</option>
            <option value="duplicates">{t("rows.onlyDuplicates", { defaultValue: "Only duplicates" })}</option>
            <option value="anomalies">{t("rows.onlyAnomalies", { defaultValue: "Only anomalies" })}</option>
            <option value="highRisk">{t("rows.highRiskOnly", { defaultValue: "High-risk booths only" })}</option>
          </select>
        </div>
        <table>
          <thead>
            <tr>
              <th>{t("rows.serial", { defaultValue: "Serial" })}</th>
              <th>{t("rows.name", { defaultValue: "Name" })}</th>
              <th>{t("rows.house", { defaultValue: "House" })}</th>
              <th>{t("rows.age", { defaultValue: "Age" })}</th>
              <th>{t("rows.duplicate", { defaultValue: "Duplicate" })}</th>
              <th>{t("rows.anomaly", { defaultValue: "Anomaly" })}</th>
              <th>{t("rows.remarks", { defaultValue: "Remarks" })}</th>
              <th>{t("rows.reason", { defaultValue: "Reason" })}</th>
              <th>{t("rows.objection", { defaultValue: "Objection" })}</th>
            </tr>
          </thead>
          <tbody>
            {filteredRows.length === 0 && (
              <tr>
                <td colSpan={9} className="muted">
                  {t("rows.empty", {
                    defaultValue: "No actionable rows yet. Only duplicates/anomalies/action rows are shown.",
                  })}
                </td>
              </tr>
            )}
            {filteredRows.map((row, idx) => {
              const isDup = Boolean(row.duplicate_flag);
              const isAnomaly = Boolean(row.anomaly_flag);
              const serial = normalizeSerial(row.serial_no);
              const isSubmitting = Boolean(serial && rowObjectionBusy[serial]);
              const rowCategory = serial ? objectionCategoryBySerial.get(serial) : "";
              const rowDraft = serial ? rowObjectionDrafts[serial] || "" : "";
              const isRowEditorOpen = Boolean(serial && activeObjectionSerial === serial);
              return (
                <tr
                  key={`${row.serial_no ?? "row"}-${idx}`}
                  className={`${isDup ? "duplicate" : ""} ${isAnomaly ? "row-anomaly" : ""}`}
                >
                  <td className="mono">{row.serial_no ?? t("common.dash", { defaultValue: "—" })}</td>
                  <td>{row.name}</td>
                  <td className="mono">{row.house_no}</td>
                  <td>{row.age ?? t("common.dash", { defaultValue: "—" })}</td>
                  <td>
                    {isDup ? (
                      <span className="badge badge-duplicate">{t("status.duplicate", { defaultValue: "Duplicate" })}</span>
                    ) : (
                      <span className="badge badge-clean">{t("status.clean", { defaultValue: "Clean" })}</span>
                    )}
                  </td>
                  <td>{statusBadge(row, t)}</td>
                  <td className="remarks-cell">{row.remarks || t("common.dash", { defaultValue: "—" })}</td>
                  <td className="remarks-cell">{row.reason || t("common.dash", { defaultValue: "—" })}</td>
                  <td>
                    {rowCategory ? (
                      <div className="row-objection-cell">
                        <span className={`objection-badge ${objectionBadgeClass(rowCategory)}`}>
                          {objectionCategoryLabel(rowCategory, t)}
                        </span>
                        {isRowEditorOpen ? (
                          <div className="row-objection-editor">
                            <textarea
                              className="row-objection-input"
                              rows={2}
                              placeholder={t("rows.placeholder", { defaultValue: "Enter row objection..." })}
                              value={rowDraft}
                              onChange={(event) =>
                                setRowObjectionDrafts((prev) => ({ ...prev, [serial]: event.target.value }))
                              }
                              onKeyDown={(event) => {
                                if (event.key === "Enter" && !event.shiftKey) {
                                  event.preventDefault();
                                  classifyRowObjection(row, rowDraft);
                                }
                              }}
                              disabled={isSubmitting}
                            />
                            <div className="row-objection-actions">
                              <button
                                type="button"
                                className="table-btn"
                                onClick={() => classifyRowObjection(row, rowDraft)}
                                disabled={isSubmitting}
                              >
                                {isSubmitting
                                  ? t("rows.detecting", { defaultValue: "Detecting..." })
                                  : t("rows.detect", { defaultValue: "Detect" })}
                              </button>
                              <button
                                type="button"
                                className="table-btn"
                                onClick={() => setActiveObjectionSerial("")}
                                disabled={isSubmitting}
                              >
                                {t("rows.cancel", { defaultValue: "Cancel" })}
                              </button>
                            </div>
                          </div>
                        ) : null}
                        <button
                          type="button"
                          className="table-btn"
                          onClick={() => setActiveObjectionSerial(serial)}
                          disabled={isSubmitting}
                        >
                          {isSubmitting
                            ? t("rows.submitting", { defaultValue: "Submitting..." })
                            : t("rows.addObjection", { defaultValue: "Add Objection" })}
                        </button>
                      </div>
                    ) : (
                      <div className="row-objection-cell">
                        {isRowEditorOpen ? (
                          <div className="row-objection-editor">
                            <textarea
                              className="row-objection-input"
                              rows={2}
                              placeholder={t("rows.placeholder", { defaultValue: "Enter row objection..." })}
                              value={rowDraft}
                              onChange={(event) =>
                                setRowObjectionDrafts((prev) => ({ ...prev, [serial]: event.target.value }))
                              }
                              onKeyDown={(event) => {
                                if (event.key === "Enter" && !event.shiftKey) {
                                  event.preventDefault();
                                  classifyRowObjection(row, rowDraft);
                                }
                              }}
                              disabled={isSubmitting}
                            />
                            <div className="row-objection-actions">
                              <button
                                type="button"
                                className="table-btn"
                                onClick={() => classifyRowObjection(row, rowDraft)}
                                disabled={isSubmitting}
                              >
                                {isSubmitting
                                  ? t("rows.detecting", { defaultValue: "Detecting..." })
                                  : t("rows.detect", { defaultValue: "Detect" })}
                              </button>
                              <button
                                type="button"
                                className="table-btn"
                                onClick={() => setActiveObjectionSerial("")}
                                disabled={isSubmitting}
                              >
                                {t("rows.cancel", { defaultValue: "Cancel" })}
                              </button>
                            </div>
                          </div>
                        ) : null}
                        <button
                          type="button"
                          className="table-btn"
                          onClick={() => setActiveObjectionSerial(serial)}
                          disabled={isSubmitting}
                        >
                          {isSubmitting
                            ? t("rows.submitting", { defaultValue: "Submitting..." })
                            : t("rows.objection", { defaultValue: "Objection" })}
                        </button>
                      </div>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <a
        className="chatbot-fab"
        href="https://sir-ai-voice-chat.netlify.app/"
        aria-label="Open chatbot assistant"
        title="Open chatbot assistant"
      >
        🤖
      </a>
    </div>
  );
}
