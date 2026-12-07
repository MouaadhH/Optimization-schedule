from __future__ import annotations
import sys, json, traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QStackedWidget,
    QSpinBox, QTableWidget, QTableWidgetItem, QTextEdit, QProgressBar,
    QMessageBox, QHeaderView, QAbstractItemView, QTabWidget
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from src.core.problem import get_data, generate_population, fitness, repair_solution, is_feasible
from src.core.config import RESULTS_DIR, RANDOM_SEED
from src.experiments.benchmark import Benchmark
from src.experiments.statistics import Statistics
from src.machine_learning.prediction import SessionPredictor

RESULTS_DIR = Path(RESULTS_DIR)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STYLE = """
QMainWindow,QWidget{background:#0b1120;color:#e5e7eb;font-family:'Segoe UI';font-size:10pt}
QFrame#side,QFrame#card{background:#111c31;border:1px solid #26364f;border-radius:14px}
QLabel#brand{font-size:18pt;font-weight:800;color:#f8fafc}
QLabel#title{font-size:21pt;font-weight:700;color:#f8fafc}
QLabel#muted{color:#94a3b8}
QLabel#metric{font-size:23pt;font-weight:700;color:#f8fafc}
QPushButton{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:8px;padding:10px}
QPushButton:hover{background:#293951}
QPushButton#primary{background:#2563eb;color:white;font-weight:700}
QPushButton#nav{background:transparent;text-align:left;border:0;padding:12px}
QPushButton#nav:checked{background:#1d3558;color:#93c5fd}
QSpinBox,QTextEdit,QTableWidget{background:#0b1425;color:#e2e8f0;border:1px solid #334155;border-radius:7px;padding:6px}
QHeaderView::section{background:#17243a;color:#cbd5e1;padding:7px;border:0}
QProgressBar{background:#17243a;border:0;border-radius:6px;height:12px}
QProgressBar::chunk{background:#3b82f6;border-radius:6px}
QTabBar::tab{background:#111c31;color:#94a3b8;padding:9px 14px}
QTabBar::tab:selected{background:#1d3558;color:#bfdbfe}
"""

class Worker(QObject):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, mode, config=None):
        super().__init__()
        self.mode, self.config = mode, config or {}

    @Slot()
    def run(self):
        try:
            if self.mode == "optimization":
                data = get_data()
                upper = np.repeat(data["n"][:, :, None], 3, axis=2).reshape(-1)
                cfg = self.config
                bench = Benchmark(
                    population_size=cfg["population"], max_iterations=cfg["iterations"],
                    num_runs=cfg["runs"], objective_function=fitness,
                    lower_bound=0, upper_bound=upper,
                    population_generator=generate_population,
                    repair_function=repair_solution,
                    feasibility_function=is_feasible, random_seed=cfg["seed"]
                )
                for i in range(cfg["runs"]):
                    self.progress.emit(i + 1, cfg["runs"], f"Paired experiment {i+1}/{cfg['runs']}")
                    bench.run_single(i)
                results = bench.get_results()
                report = Statistics(results).generate_report()
                with open(RESULTS_DIR / "statistical_report.json", "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=4, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())
                rows = [{"algorithm": a, "run": r["run"], "best_fitness": r["best_fitness"],
                         "execution_time": r["execution_time"]}
                        for a, runs in results.items() for r in runs]
                pd.DataFrame(rows).to_csv(RESULTS_DIR / "experiment_results.csv", index=False)
                self.done.emit({"results": results, "report": report})
            else:
                predictor = SessionPredictor(n_estimators=100, max_depth=None, random_state=42)
                data = predictor.load_data()
                metrics = predictor.evaluate(source=data, test_size=0.2)
                predictions = predictor.predict_multiple(data[predictor.FEATURES].copy())
                importance = predictor.get_feature_importance()
                serial = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in metrics.items()}
                with open(RESULTS_DIR / "ml_metrics.json", "w", encoding="utf-8") as f:
                    json.dump(serial, f, indent=4)
                predictions.to_csv(RESULTS_DIR / "ml_predictions.csv", index=False)
                importance.to_csv(RESULTS_DIR / "ml_feature_importance.csv", index=False)
                self.done.emit({"data": data, "metrics": metrics, "predictions": predictions, "importance": importance})
        except Exception:
            self.failed.emit(traceback.format_exc())

class Card(QFrame):
    def __init__(self, title, value="—", detail=""):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        t = QLabel(title); t.setObjectName("muted")
        self.value = QLabel(value); self.value.setObjectName("metric")
        self.detail = QLabel(detail); self.detail.setObjectName("muted")
        lay.addWidget(t); lay.addWidget(self.value); lay.addWidget(self.detail)
    def set(self, value, detail=None):
        self.value.setText(str(value))
        if detail is not None: self.detail.setText(detail)

class Chart(QWidget):
    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(7, 3.4), facecolor="#111c31")
        self.canvas = FigureCanvas(self.fig)
        lay = QVBoxLayout(self); lay.addWidget(self.canvas)
    def plot(self, results, kind):
        self.fig.clear(); ax = self.fig.add_subplot(111); ax.set_facecolor("#111c31")
        if kind == "convergence":
            for a in ("MOA", "PSO"):
                hist = np.array([r["convergence_history"] for r in results[a]])
                ax.plot(hist.mean(axis=0), label=a, linewidth=2)
            ax.set_xlabel("Iteration"); ax.set_ylabel("Best fitness")
            ax.set_title("Mean convergence (lower is better)")
            leg = ax.legend()
            for t in leg.get_texts(): t.set_color("#e5e7eb")
        else:
            ax.boxplot([[r["best_fitness"] for r in results[a]] for a in ("MOA", "PSO")],
                       tick_labels=["MOA", "PSO"])
            ax.set_title("Fitness distribution (lower is better)")
        ax.tick_params(colors="#cbd5e1")
        for s in ax.spines.values(): s.set_color("#334155")
        ax.grid(alpha=.18); self.fig.tight_layout(); self.canvas.draw()
    def importance(self, frame):
        self.fig.clear(); ax = self.fig.add_subplot(111); ax.set_facecolor("#111c31")
        top = frame.head(12).iloc[::-1]
        ax.barh(top["feature"], top["importance"])
        ax.set_title("Feature importance"); ax.tick_params(colors="#cbd5e1", labelsize=8)
        for s in ax.spines.values(): s.set_color("#334155")
        self.fig.tight_layout(); self.canvas.draw()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Schedule Optimizer | Operations Research")
        self.resize(1380, 860); self.setMinimumSize(1100, 700)
        self.thread = self.worker = None
        self.opt = self.ml = None
        root = QWidget(); self.setCentralWidget(root)
        row = QHBoxLayout(root); row.setContentsMargins(18,18,18,18); row.setSpacing(16)
        side = QFrame(); side.setObjectName("side"); side.setFixedWidth(220)
        sl = QVBoxLayout(side); sl.setContentsMargins(16,20,16,16)
        brand = QLabel("SCHEDULE\nOPTIMIZER"); brand.setObjectName("brand")
        sl.addWidget(brand); sub=QLabel("OPERATIONS RESEARCH"); sub.setObjectName("muted"); sl.addWidget(sub); sl.addSpacing(24)
        self.stack = QStackedWidget(); self.nav=[]
        pages = [("Overview", self.overview()), ("Optimization", self.optimization()),
                 ("Results", self.results()), ("Machine Learning", self.machine_learning())]
        for i,(name,page) in enumerate(pages):
            b=QPushButton(name); b.setObjectName("nav"); b.setCheckable(True)
            b.clicked.connect(lambda checked=False, ix=i:self.navigate(ix))
            self.nav.append(b); sl.addWidget(b); self.stack.addWidget(page)
        sl.addStretch(); foot=QLabel("USTO-MB • 2026/2027\nLocal desktop application"); foot.setObjectName("muted"); sl.addWidget(foot)
        row.addWidget(side); row.addWidget(self.stack,1); self.navigate(0)

    def heading(self, title, subtitle):
        v=QVBoxLayout(); a=QLabel(title); a.setObjectName("title")
        b=QLabel(subtitle); b.setObjectName("muted")
        v.addWidget(a); v.addWidget(b); return v

    def navigate(self, i):
        self.stack.setCurrentIndex(i)
        for n,b in enumerate(self.nav): b.setChecked(n==i)

    def overview(self):
        p=QWidget(); l=QVBoxLayout(p); l.addLayout(self.heading("Project overview","Your optimization and machine-learning workspace."))
        try: d=get_data(); vals=[str(d["M"]),str(d["P"])]
        except Exception as e: vals=["—","—"]
        grid=QGridLayout()
        for i,(t,v,s) in enumerate([("Modules",vals[0],"Problem instance"),("Skills",vals[1],"Skill constraints"),
                                    ("Algorithms","MOA + PSO","Paired benchmark"),("Classifier","Random Forest","Session recommendation")]):
            grid.addWidget(Card(t,v,s),0,i)
        l.addLayout(grid)
        info=QFrame(); info.setObjectName("card"); il=QVBoxLayout(info)
        label=QLabel("Workflow"); label.setObjectName("metric"); il.addWidget(label)
        il.addWidget(QLabel("1. Configure and run MOA vs PSO.\\n2. Compare convergence and fitness.\\n3. Train the Random Forest model.\\n4. Inspect session predictions and feature importance."))
        l.addWidget(info); l.addStretch(); return p

    def optimization(self):
        p=QWidget(); l=QVBoxLayout(p); l.addLayout(self.heading("Optimization laboratory","Run MOA and PSO with matched initial populations."))
        box=QFrame(); box.setObjectName("card"); f=QFormLayout(box)
        self.pop=QSpinBox(); self.pop.setRange(2,500); self.pop.setValue(20)
        self.it=QSpinBox(); self.it.setRange(1,5000); self.it.setValue(100)
        self.runs=QSpinBox(); self.runs.setRange(1,200); self.runs.setValue(30)
        self.seed=QSpinBox(); self.seed.setRange(0,2147483647); self.seed.setValue(RANDOM_SEED)
        f.addRow("Population size",self.pop); f.addRow("Maximum iterations",self.it)
        f.addRow("Independent runs",self.runs); f.addRow("Random seed",self.seed); l.addWidget(box)
        bar=QHBoxLayout(); self.runbtn=QPushButton("Run MOA vs PSO"); self.runbtn.setObjectName("primary")
        self.runbtn.clicked.connect(self.run_optimization); self.progress=QProgressBar(); self.progress.setValue(0)
        bar.addWidget(self.runbtn); bar.addWidget(self.progress,1); l.addLayout(bar)
        self.status=QLabel("Ready."); self.status.setObjectName("muted"); l.addWidget(self.status)
        self.log=QTextEdit(); self.log.setReadOnly(True); l.addWidget(self.log,1); return p

    def results(self):
        p=QWidget(); l=QVBoxLayout(p); l.addLayout(self.heading("Results & analytics","Review convergence, distribution and summary statistics."))
        self.summary=QLabel("No results in this session yet."); self.summary.setObjectName("muted"); l.addWidget(self.summary)
        tabs=QTabWidget(); self.conv=Chart(); self.dist=Chart()
        tabs.addTab(self.conv,"Convergence"); tabs.addTab(self.dist,"Fitness distribution")
        self.table=QTableWidget(0,4); self.table.setHorizontalHeaderLabels(["Algorithm","Mean fitness","Best fitness","Mean time (s)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tabs.addTab(self.table,"Statistics"); l.addWidget(tabs,1); return p

    def machine_learning(self):
        p=QWidget(); l=QVBoxLayout(p); l.addLayout(self.heading("Machine learning studio","Train the Random Forest recommendation classifier."))
        top=QHBoxLayout(); self.mlbtn=QPushButton("Train & evaluate model"); self.mlbtn.setObjectName("primary"); self.mlbtn.clicked.connect(self.run_ml)
        self.mlstatus=QLabel("Model not trained in this session."); self.mlstatus.setObjectName("muted")
        top.addWidget(self.mlbtn); top.addWidget(self.mlstatus,1); l.addLayout(top)
        grid=QGridLayout()
        self.ml_cards=[Card(x) for x in ("Accuracy","Precision","Recall","F1-score")]
        for i,c in enumerate(self.ml_cards): grid.addWidget(c,0,i)
        l.addLayout(grid)
        tabs=QTabWidget()
        self.predtable=QTableWidget(0,5); self.predtable.setHorizontalHeaderLabels(["Module","Type","Time slot","Prediction","P(not recommended)"])
        self.predtable.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.predtable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tabs.addTab(self.predtable,"Predictions")
        self.impchart=Chart(); tabs.addTab(self.impchart,"Feature importance")
        self.cm=QTableWidget(2,2); self.cm.setHorizontalHeaderLabels(["Predicted 0","Predicted 1"]); self.cm.setVerticalHeaderLabels(["Actual 0","Actual 1"])
        tabs.addTab(self.cm,"Confusion matrix"); l.addWidget(tabs,1)
        note=QLabel("Important: labels currently come from the notRecommended workbook sheet. Scores measure reproduction of those labels, not validated generalization to real student outcomes.")
        note.setWordWrap(True); note.setObjectName("muted"); l.addWidget(note); return p

    def launch_worker(self, mode, config=None):
        if self.thread is not None: return
        self.thread=QThread(); self.worker=Worker(mode,config); self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        if mode == "optimization":
            self.worker.progress.connect(self.progress_update)
        self.worker.done.connect(self.worker_done); self.worker.failed.connect(self.worker_failed)
        self.worker.done.connect(self.thread.quit); self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.cleanup); self.thread.start()

    def run_optimization(self):
        try: get_data()
        except Exception as e: QMessageBox.critical(self,"Workbook error",str(e)); return
        self.runbtn.setEnabled(False); self.log.clear(); self.progress.setValue(0)
        self.status.setText("Optimization running...")
        self.launch_worker("optimization",{"population":self.pop.value(),"iterations":self.it.value(),
                                           "runs":self.runs.value(),"seed":self.seed.value()})

    def run_ml(self):
        self.mlbtn.setEnabled(False); self.mlstatus.setText("Training and evaluating...")
        self.launch_worker("ml")

    @Slot(int,int,str)
    def progress_update(self, current,total,message):
        self.progress.setValue(int(current/total*100)); self.status.setText(message); self.log.append(message)

    @Slot(object)
    def worker_done(self, payload):
        if "results" in payload:
            self.opt=payload; r=payload["results"]; rep=payload["report"]
            self.conv.plot(r,"convergence"); self.dist.plot(r,"fitness")
            fs,ts=rep["fitness_statistics"],rep["time_statistics"]
            self.table.setRowCount(2)
            for i,a in enumerate(("MOA","PSO")):
                vals=[a,f'{fs[a]["mean"]:.6f}',f'{fs[a]["best"]:.6f}',f'{ts[a]["mean"]:.3f}']
                for j,v in enumerate(vals): self.table.setItem(i,j,QTableWidgetItem(v))
            c=rep["algorithm_comparison"]
            self.summary.setText(f'MOA wins {c["MOA_wins"]} • PSO wins {c["PSO_wins"]} • Ties {c["ties"]}')
            self.status.setText("Benchmark completed."); self.progress.setValue(100)
            self.log.append("Benchmark complete. See Results page.")
        else:
            self.ml=payload; m=payload["metrics"]
            for card,key in zip(self.ml_cards,("accuracy","precision","recall","f1_score")): card.set(f'{m[key]:.1%}')
            pred=payload["predictions"]; cols=["module","session_type","time_slot","status","not_recommended_probability"]
            self.predtable.setRowCount(len(pred))
            for i,(_,row) in enumerate(pred.iterrows()):
                for j,col in enumerate(cols):
                    v=f'{row[col]:.1%}' if col.endswith("probability") else str(row[col])
                    self.predtable.setItem(i,j,QTableWidgetItem(v))
            mat=np.asarray(m["confusion_matrix"])
            for i in range(2):
                for j in range(2): self.cm.setItem(i,j,QTableWidgetItem(str(mat[i,j])))
            self.impchart.importance(payload["importance"])
            self.mlstatus.setText(f'Model evaluated • {len(payload["data"])} observations • files saved to results/')

    @Slot(str)
    def worker_failed(self, error):
        QMessageBox.critical(self,"Execution failed",error[-4000:])
        self.status.setText("Execution failed."); self.mlstatus.setText("Execution failed.")

    def cleanup(self):
        self.runbtn.setEnabled(True); self.mlbtn.setEnabled(True)
        self.worker.deleteLater(); self.thread.deleteLater()
        self.worker=self.thread=None

def main():
    app=QApplication(sys.argv); app.setStyle("Fusion"); app.setStyleSheet(STYLE)
    w=MainWindow(); w.show(); sys.exit(app.exec())

if __name__=="__main__": main()
