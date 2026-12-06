import { useEffect, useMemo, useState } from "react";

import {
  Activity,
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Clock3,
  FileVideo,
  Gauge,
  LoaderCircle,
  ShieldCheck,
  UploadCloud,
  Users,
  Zap,
  RefreshCw,
  ExternalLink,
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

import "./App.css";
import PaperAlignment from "./PaperAlignment";

const HF_VARIABLES = window.huggingface?.variables ?? {};

const API = (
  HF_VARIABLES.RALLYAI_API_URL ||
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const number = (value, digits = 0) =>
  value == null || !Number.isFinite(Number(value))
    ? "—"
    : Number(value).toLocaleString("en-IN", {
        maximumFractionDigits: digits,
        minimumFractionDigits: digits,
      });

const speed = (value) =>
  value == null ? "—" : `${number(value, 2)} m/s`;

const bytes = (value) => {
  if (!value) return "—";
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
};

async function apiRequest(url, options = {}) {
  const response = await fetch(`${API}${url}`, options);
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }

  return data;
}

function uploadVideoWithProgress(file, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file);

    const request = new XMLHttpRequest();
    request.open("POST", `${API}/upload`);
    request.responseType = "json";

    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && typeof onProgress === "function") {
        const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));
        onProgress(percent);
      }
    });

    request.addEventListener("load", () => {
      const data = request.response || {};
      if (request.status >= 200 && request.status < 300) {
        resolve(data);
      } else {
        reject(new Error(data.detail || `Upload failed (${request.status})`));
      }
    });

    request.addEventListener("error", () => {
      reject(new Error("Network error while uploading the video. Check that the backend is running."));
    });

    request.addEventListener("abort", () => {
      reject(new Error("Video upload was cancelled."));
    });

    request.send(form);
  });
}

function MetricCard({ icon: Icon, label, value, detail }) {
  return (
    <article className="metric-card">
      <div className="metric-top">
        <span className="metric-icon"><Icon size={19} /></span>
        <span className="metric-detail">{detail}</span>
      </div>
      <p className="metric-label">{label}</p>
      <h2>{value}</h2>
    </article>
  );
}

function SectionHeading({ eyebrow, title, description }) {
  return (
    <div className="section-heading">
      <div>
        <span className="eyebrow">{eyebrow}</span>
        <h2>{title}</h2>
      </div>
      {description && <p>{description}</p>}
    </div>
  );
}

export default function App() {
  const [apiOnline, setApiOnline] = useState(false);
  const [file, setFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState("idle");
  const [message, setMessage] = useState("");
  const [jobId, setJobId] = useState("");
  const [results, setResults] = useState(null);
  const [error, setError] = useState("");
  const [uploadProgress, setUploadProgress] = useState(0);

  // A changing version query forces the browser to fetch a replaced H.264 file
  // instead of reusing a previously cached FMP4 response for the same job URL.
  const [videoRevision, setVideoRevision] = useState(0);
  const [videoStatus, setVideoStatus] = useState("idle");
  const [videoError, setVideoError] = useState("");

  useEffect(() => {
    apiRequest("/health")
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));

    const savedJob = localStorage.getItem("badminton-ai-last-job");
    if (savedJob) restoreJob(savedJob);

    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
    // Initial connection and recovery only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function restoreJob(id) {
    try {
      const metadata = await apiRequest(`/uploads/${id}`);
      setJobId(id);

      if (metadata.movement_status === "completed") {
        const data = await apiRequest(`/results/${id}`);
        setResults(data);
        setPhase("complete");
        setMessage("Previous analysis restored successfully.");
        setVideoRevision((value) => value + 1);
      } else {
        setResults(null);
        setMessage("Previous upload found, but its analysis is not complete.");
      }
    } catch (err) {
      setError(`Could not restore the previous job: ${err.message}`);
      localStorage.removeItem("badminton-ai-last-job");
    }
  }

  function selectFile(event) {
    const selected = event.target.files?.[0];
    if (!selected) return;

    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setFile(selected);
    setVideoUrl(URL.createObjectURL(selected));
    setResults(null);
    setError("");
    setJobId("");
    setPhase("idle");
    setMessage("");
    setVideoStatus("idle");
    setVideoError("");
    setUploadProgress(0);
  }

  async function startAnalysis() {
    if (!file || busy) return;

    setBusy(true);
    setError("");
    setResults(null);
    setJobId("");

    try {
      setPhase("uploading");
      setUploadProgress(0);
      setMessage("Uploading your badminton video... 0%");

      const upload = await uploadVideoWithProgress(file, (percent) => {
        setUploadProgress(percent);
        setMessage(
          percent >= 100
            ? "Upload complete. Finalizing the video..."
            : `Uploading your badminton video... ${percent}%`
        );
      });
      const id = upload.job_id;

      setJobId(id);
      localStorage.setItem("badminton-ai-last-job", id);
      setPhase("detecting");
      setMessage("Video uploaded. Starting Roboflow player detection...");

      await apiRequest(`/analyze/${id}`, { method: "POST" });
      let movementStarted = false;

      for (let attempt = 0; attempt < 1200; attempt++) {
        const metadata = await apiRequest(`/uploads/${id}`);

        if (metadata.analysis_status === "failed") {
          throw new Error(metadata.analysis_error || "Roboflow processing failed.");
        }

        if (metadata.analysis_status === "no_detections") {
          throw new Error(metadata.analysis_message || "No player coordinates were detected.");
        }

        if (metadata.analysis_status === "coordinates_ready" && !movementStarted) {
          setPhase("movement");
          setMessage("Player coordinates ready. Calculating movement and footwork statistics...");
          await apiRequest(`/movement/${id}`, { method: "POST" });
          movementStarted = true;
        }

        if (metadata.movement_status === "failed") {
          throw new Error(metadata.movement_error || "Movement analysis failed.");
        }

        if (metadata.movement_status === "completed") {
          setMessage("Analysis completed. Loading dashboard results...");
          const data = await apiRequest(`/results/${id}`);
          setResults(data);
          setPhase("complete");
          setMessage("Your badminton performance analysis is ready.");
          setVideoRevision((value) => value + 1);
          return;
        }

        await sleep(1000);
      }

      throw new Error("Analysis is taking longer than expected. Check the backend status.");
    } catch (err) {
      setPhase("error");
      setError(err.message);
      setMessage("Analysis could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  const movement = results?.movement;
  const near = movement?.near_player;
  const far = movement?.far_player;
  const segments = movement?.segments || [];
  const footwork = results?.footwork;
  const footworkPlayers = footwork?.player_summaries || {};
  const footworkClasses = footwork?.class_frame_counts || {};
  const footworkVisits = footwork?.zone_visits || {};
  const uncertainReasons = footwork?.uncertain_by_reason || {};

  const annotatedVideoBase = results?.annotated_video_url
    ? `${API}${results.annotated_video_url}`
    : jobId
      ? `${API}/video/${jobId}`
      : "";

  const annotatedVideoUrl = useMemo(() => {
    if (!annotatedVideoBase) return "";
    const separator = annotatedVideoBase.includes("?") ? "&" : "?";
    return `${annotatedVideoBase}${separator}v=${encodeURIComponent(`${jobId || "job"}-${videoRevision}`)}`;
  }, [annotatedVideoBase, jobId, videoRevision]);

  useEffect(() => {
    if (annotatedVideoUrl) {
      setVideoStatus("loading");
      setVideoError("");
    } else {
      setVideoStatus("idle");
      setVideoError("");
    }
  }, [annotatedVideoUrl]);

  function retryAnnotatedVideo() {
    setVideoStatus("loading");
    setVideoError("");
    setVideoRevision((value) => value + 1);
  }

  const speedData = results
    ? [
        { player: "Near Player", average: near?.average_speed_mps ?? 0, maximum: near?.maximum_speed_mps ?? 0 },
        { player: "Far Player", average: far?.average_speed_mps ?? 0, maximum: far?.maximum_speed_mps ?? 0 },
      ]
    : [];

  const sequenceData = results
    ? Object.entries(results.sequences?.by_segment || {}).map(([segment, count]) => ({
        segment: `Segment ${segment}`,
        sequences: count,
      }))
    : [];

  const activeStep =
    phase === "uploading" ? 1 :
    phase === "detecting" ? 2 :
    phase === "movement" ? 3 :
    phase === "complete" ? 4 : 0;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Activity size={25} /></div>
          <div><h2>RALLY<span>AI</span></h2><p>BADMINTON INTELLIGENCE</p></div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav className="sidebar-nav">
          <a className="nav-item active" href="#analysis"><FileVideo size={18} />Video Analysis</a>
          <a className="nav-item" href="#footwork"><Activity size={18} />Footwork Classification</a>
          <a className="nav-item" href="#players"><Users size={18} />Player Performance</a>
          <a className="nav-item" href="#segments"><Gauge size={18} />Movement Insights</a>
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-icon"><ShieldCheck size={19} /></div>
            <div><strong>Analysis Engine</strong><p>{apiOnline ? "Backend connected" : "Backend offline"}</p></div>
            <span className={`online-dot ${apiOnline ? "online" : ""}`} />
          </div>
          <div className="sidebar-footer">BADMINTON AI PROJECT<br />PERFORMANCE ANALYTICS</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">RALLYAI <span>/</span> VIDEO ANALYSIS</div>
          <div className="topbar-right">
            <div className={`connection-pill ${apiOnline ? "" : "offline"}`}><span />{apiOnline ? "API Connected" : "API Offline"}</div>
            <div className="avatar">AI</div>
          </div>
        </header>

        <div className="page-content">
          <section id="analysis" className="upload-section">
            <div className="upload-heading">
              <div><span className="eyebrow">01 / VIDEO PROCESSING</span><h2>Analyze a Match</h2><p>Upload your badminton footage to start the AI pipeline.</p></div>
              <span className="workflow-badge"><Zap size={14} /> RALLYAI VIDEO ANALYSIS</span>
            </div>

            <div className="upload-layout">
              <label className="dropzone" htmlFor="video-upload">
                <input id="video-upload" type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm" onChange={selectFile} disabled={busy} />
                <div className="upload-icon"><UploadCloud size={29} /></div>
                <h3>{file ? file.name : "Drop your match video here"}</h3>
                <p>{file ? `${bytes(file.size)} · Ready for analysis` : "Choose a video from your device to get started"}</p>
                <span className="browse-button">{file ? "Change video" : "Browse video"}</span>
                <small>MP4, MOV, AVI, MKV or WEBM · Maximum 500 MB</small>
              </label>

              <div className="upload-side">
                <div className="preview-panel">
                  {videoUrl ? <video src={videoUrl} controls /> : <div className="empty-preview"><FileVideo size={34} /><span>VIDEO PREVIEW</span><small>Your selected footage appears here.</small></div>}
                </div>
                <button className="analyze-button" onClick={startAnalysis} disabled={!file || busy || !apiOnline}>
                  {busy ? <><LoaderCircle className="spin" size={19} />Processing Match...</> : <>Start AI Analysis<ArrowUpRight size={19} /></>}
                </button>
                {phase === "uploading" && (
                  <div className="upload-progress" aria-live="polite">
                    <div className="upload-progress-track">
                      <span style={{ width: `${uploadProgress}%` }} />
                    </div>
                    <span>{uploadProgress}% uploaded</span>
                  </div>
                )}
                {busy && (
                  <div className="progress-steps">
                    {["Upload", "Detection", "Movement", "Results"].map((step, index) => (
                      <div key={step} className={`progress-step ${activeStep >= index + 1 ? "done" : ""}`}>
                        <span>{activeStep > index + 1 ? <CheckCircle2 size={15} /> : index + 1}</span>{step}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {(message || error) && (
              <div className={`status-message ${error ? "error" : ""}`}>
                {error ? <AlertCircle size={18} /> : phase === "complete" ? <CheckCircle2 size={18} /> : <LoaderCircle size={18} className={busy ? "spin" : ""} />}
                <span>{error || message}</span>
              </div>
            )}

            {jobId && <div className="job-reference"><span>ANALYSIS JOB ID</span><code>{jobId}</code></div>}
          </section>

          {results && (
            <section id="footwork" className="footwork-results-section">
              <SectionHeading
                eyebrow="06 / FOOTWORK INTELLIGENCE"
                title="Footwork Classification"
                description="Player bounding boxes, court-zone labels and uncertain-state annotations."
              />

              <article className="footwork-video-card">
                <div className="footwork-video-heading">
                  <div><h3>Annotated Match Video</h3><p>Footwork labels are attached directly to the detected players.</p></div>
                  <span className="workflow-badge"><CheckCircle2 size={14} /> {videoStatus === "ready" ? "READY TO PLAY" : videoStatus === "error" ? "VIDEO ERROR" : "LOADING VIDEO"}</span>
                </div>

                {annotatedVideoUrl ? (
                  <>
                    <video
                      key={annotatedVideoUrl}
                      className="footwork-video-player"
                      src={annotatedVideoUrl}
                      controls
                      playsInline
                      preload="metadata"
                      onLoadedMetadata={() => {
                        setVideoStatus("ready");
                        setVideoError("");
                      }}
                      onCanPlay={() => {
                        setVideoStatus("ready");
                        setVideoError("");
                      }}
                      onError={(event) => {
                        const mediaError = event.currentTarget.error;
                        setVideoStatus("error");
                        setVideoError(
                          mediaError
                            ? `The browser could not load this video (media error ${mediaError.code}).`
                            : "The browser could not load the annotated video."
                        );
                      }}
                    >
                      Your browser does not support HTML video.
                    </video>
                    <div className="footwork-video-actions">
                      <button type="button" className="browse-button" onClick={retryAnnotatedVideo}>
                        <RefreshCw size={15} /> Retry video
                      </button>
                      <a className="browse-button" href={annotatedVideoUrl} target="_blank" rel="noreferrer">
                        <ExternalLink size={15} /> Open video separately
                      </a>
                    </div>
                    {videoStatus === "loading" && <p className="footwork-video-note">Loading the annotated video from the backend...</p>}
                    {videoStatus === "error" && <p className="footwork-video-error">{videoError} Use Retry video, or open the video separately to help isolate the issue.</p>}
                  </>
                ) : (
                  <div className="chart-empty">Annotated video is not available.</div>
                )}

              </article>

              <div className="footwork-player-grid">
                {["Near", "Far"].map((side) => {
                  const stats = footworkPlayers[side] || {};
                  const classes = footworkClasses[side] || {};
                  const visits = footworkVisits[side] || {};
                  return (
                    <article className="footwork-player-card" key={side}>
                      <div className="footwork-player-heading">
                        <div><span>{side.toUpperCase()}-SIDE PLAYER</span><h3>Footwork Summary</h3></div>
                        <Users size={20} />
                      </div>
                      <div className="footwork-stat-grid">
                        <div><span>Annotated Boxes</span><strong>{number(stats.annotated_boxes)}</strong></div>
                        <div><span>Classified Frames</span><strong>{number(stats.classified_frames)}</strong></div>
                        <div><span>Uncertain Boxes</span><strong>{number(stats.uncertain_boxes)}</strong></div>
                        <div><span>Corner / Zone Visits</span><strong>{number(stats.zone_visits)}</strong></div>
                      </div>
                      <div className="footwork-class-list">
                        <h4>CLASS DISTRIBUTION</h4>
                        {Object.entries(classes).length ? Object.entries(classes).map(([name, count]) => (
                          <div className="footwork-class-row" key={name}><span>{name}</span><strong>{number(count)}</strong></div>
                        )) : <p>No classified frames available.</p>}
                      </div>
                      <div className="footwork-class-list">
                        <h4>ZONE VISITS</h4>
                        {Object.entries(visits).length ? Object.entries(visits).map(([name, count]) => (
                          <div className="footwork-class-row" key={name}><span>{name}</span><strong>{number(count)}</strong></div>
                        )) : <p>No zone visits available.</p>}
                      </div>
                    </article>
                  );
                })}
              </div>

              <article className="footwork-uncertain-card">
                <div><h3>Uncertain Classification Summary</h3><p>Frames where the system could not confidently assign a valid court-position classification.</p></div>
                {Object.entries(uncertainReasons).length ? (
                  <div className="footwork-class-list">
                    {Object.entries(uncertainReasons).map(([reason, count]) => (
                      <div className="footwork-class-row" key={reason}><span>{reason}</span><strong>{number(count)}</strong></div>
                    ))}
                  </div>
                ) : <p>No uncertain annotations recorded.</p>}
              </article>
            </section>
          )}

          <section className="metrics-section">
            <SectionHeading eyebrow="02 / ANALYSIS SUMMARY" title="Match Statistics" description="Measurements returned by your Python analysis pipeline." />
            <div className="metrics-grid">
              <MetricCard icon={FileVideo} label="Frames Processed" value={number(results?.roboflow?.frames_processed)} detail="ROBOFLOW" />
              <MetricCard icon={Users} label="Coordinate Records" value={number(results?.roboflow?.coordinate_rows)} detail="DETECTIONS" />
              <MetricCard icon={Activity} label="Movement Records" value={number(movement?.total_rows)} detail="MOVEMENT DATA" />
              <MetricCard icon={Zap} label="Generated Sequences" value={number(results?.sequences?.total)} detail="60 FRAMES EACH" />
            </div>
          </section>

          <section id="players" className="players-section">
            <SectionHeading eyebrow="03 / PLAYER COMPARISON" title="Player Performance" description="Near-side and far-side metrics calculated from detected court coordinates." />
            <div className="players-grid">
              {[{ label: "NEAR-SIDE PLAYER", data: near, accent: "blue" }, { label: "FAR-SIDE PLAYER", data: far, accent: "purple" }].map((player) => (
                <article className="player-card" key={player.label}>
                  <div className="player-card-heading">
                    <div className={`player-symbol ${player.accent}`}><Users size={21} /></div>
                    <div><span>{player.label}</span><h3>Movement Profile</h3></div>
                    {results && <CheckCircle2 className="verified" size={19} />}
                  </div>
                  <div className="player-stat-grid">
                    <div><span>Average Speed</span><strong>{speed(player.data?.average_speed_mps)}</strong></div>
                    <div><span>Maximum Speed</span><strong>{speed(player.data?.maximum_speed_mps)}</strong></div>
                    <div><span>Detected Frames</span><strong>{number(player.data?.detected_frames)}</strong></div>
                    <div><span>Speed Observations</span><strong>{number(player.data?.speed_observations)}</strong></div>
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section id="segments" className="charts-section">
            <SectionHeading eyebrow="04 / MOVEMENT INSIGHTS" title="Movement Analytics" description="Compare player speed and detection consistency across segments." />
            <div className="charts-grid">
              <article className="chart-card">
                <div className="chart-heading"><div><h3>Player Speed Comparison</h3><p>Average and maximum observed speed (m/s)</p></div><Gauge size={20} /></div>
                <div className="chart-body">
                  {results ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={speedData} margin={{ top: 12, right: 10, left: -18, bottom: 5 }}>
                        <CartesianGrid stroke="#26354c" strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="player" stroke="#8b9bb3" tickLine={false} axisLine={false} />
                        <YAxis stroke="#8b9bb3" tickLine={false} axisLine={false} />
                        <Tooltip contentStyle={{ background: "#111e32", border: "1px solid #30435f", borderRadius: "10px", color: "#fff" }} />
                        <Legend />
                        <Bar dataKey="average" fill="#4d9dff" radius={[5, 5, 0, 0]} />
                        <Bar dataKey="maximum" fill="#9b82ff" radius={[5, 5, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : <div className="chart-empty"><Activity size={25} /><span>Run an analysis to view player speed.</span></div>}
                </div>
              </article>

              <article className="chart-card">
                <div className="chart-heading"><div><h3>Segment Detection</h3><p>Valid coordinate frames by court side</p></div><Users size={20} /></div>
                <div className="chart-body">
                  {results ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={segments} margin={{ top: 12, right: 10, left: -18, bottom: 5 }}>
                        <CartesianGrid stroke="#26354c" strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="segment_id" tickFormatter={(v) => `S${v}`} stroke="#8b9bb3" tickLine={false} axisLine={false} />
                        <YAxis stroke="#8b9bb3" tickLine={false} axisLine={false} />
                        <Tooltip contentStyle={{ background: "#111e32", border: "1px solid #30435f", borderRadius: "10px", color: "#fff" }} />
                        <Legend />
                        <Bar dataKey="near_detected_frames" name="Near Player" fill="#4d9dff" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="far_detected_frames" name="Far Player" fill="#9b82ff" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : <div className="chart-empty"><Users size={25} /><span>Segment statistics appear after processing.</span></div>}
                </div>
              </article>
            </div>
          </section>

          <section className="sequences-section">
            <SectionHeading eyebrow="05 / SEQUENCE GENERATION" title="Movement Sequences" description="Two-second windows generated by the existing preprocessing pipeline." />
            <article className="chart-card sequence-card">
              <div className="chart-heading"><div><h3>Sequences by Segment</h3><p>Number of accepted 60-frame sequences</p></div><Clock3 size={20} /></div>
              <div className="sequence-content">
                <div className="sequence-chart">
                  {results ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={sequenceData}>
                        <CartesianGrid stroke="#26354c" strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="segment" stroke="#8b9bb3" tickLine={false} axisLine={false} />
                        <YAxis allowDecimals={false} stroke="#8b9bb3" tickLine={false} axisLine={false} />
                        <Tooltip contentStyle={{ background: "#111e32", border: "1px solid #30435f", borderRadius: "10px", color: "#fff" }} />
                        <Bar dataKey="sequences" fill="#48c6a5" radius={[5, 5, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  ) : <div className="chart-empty"><Clock3 size={25} /><span>Sequence information will appear here.</span></div>}
                </div>
                <div className="sequence-summary">
                  <span>TOTAL SEQUENCES</span><strong>{number(results?.sequences?.total)}</strong><p>60 frames per sequence</p>
                  <div className="sequence-divider" />
                  <span>WINDOW DURATION</span><strong>{results ? "2.00 sec" : "—"}</strong><p>15-frame stride</p>
                </div>
              </div>
            </article>
          </section>

          <PaperAlignment />

          <footer className="footer">
            <span>RALLYAI · BADMINTON PERFORMANCE ANALYTICS</span>
            <span>YOLOv8n MODEL DEVELOPMENT · FASTAPI · REACT</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
