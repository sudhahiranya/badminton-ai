import { Activity, Cpu, Target } from "lucide-react";
import "./PaperAlignment.css";

const FOOTWORK_CLASSES = [
  "Forehand front corner",
  "Backhand front corner",
  "Forehand side",
  "Backhand side",
  "Forehand back-court corner",
  "Backhand back-court corner",
  "Other in-court position (non-corner)",
];

export default function PaperAlignment() {
  return (
    <section id="paper-alignment" className="paper-align-section">
      <div className="paper-align-heading">
        <div>
          <span className="paper-align-eyebrow">FOOTWORK MODEL</span>
          <h2>YOLOv8n Footwork Detection</h2>
          <p>Seven-class badminton court-position detection using player bounding boxes.</p>
        </div>
        <span className="paper-align-status"><Cpu size={14} /> YOLOv8n</span>
      </div>

      <div className="paper-align-grid paper-align-grid-2">
        <article className="paper-align-card">
          <div className="paper-align-card-title"><Target size={18} /><h3>Footwork classes</h3></div>
          <p className="paper-align-muted">The seven target classes used for footwork annotation and training:</p>
          <ol className="paper-class-list">
            {FOOTWORK_CLASSES.map((name, index) => (
              <li key={name}>
                <span className="paper-class-index">{index}</span>
                <span>{name}</span>
              </li>
            ))}
          </ol>
        </article>

        <article className="paper-align-card">
          <div className="paper-align-card-title"><Activity size={18} /><h3>Model configuration</h3></div>
          <div className="paper-audit-classes">
            <div><span>Architecture</span><b>YOLOv8n</b></div>
            <div><span>Task</span><b>Footwork object detection</b></div>
            <div><span>Number of classes</span><b>7</b></div>
            <div><span>Dataset target</span><b>5,546 labelled images</b></div>
            <div><span>Split target</span><b>80% · 10% · 10%</b></div>
          </div>
        </article>
      </div>
    </section>
  );
}
