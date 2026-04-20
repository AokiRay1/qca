# -*- coding: utf-8 -*-
"""
QCADesigner Py v5 (Ultimate Edition)
論文: Walus et al., "QCADesigner: A Rapid Design and Simulation Tool for QCA" に基づく実装
搭載機能: 
  - 4相クロックパイプライン伝播 (Switch/Hold/Release/Relax)
  - 連続時間微分方程式(オイラー積分)によるアナログ波形描画
  - レイテンシ自動算出 / Exhaustive Verification / Vector Simulation
"""
import sys, json, math, numpy as np, itertools
from enum import Enum
from dataclasses import dataclass
from PySide6.QtWidgets import *
from PySide6.QtCore import *
from PySide6.QtGui import *

GRID = 48

# ============================================================
# 物理定数 (QCADesigner標準値)
# ============================================================
EPSILON_0    = 8.854187817e-12
ELEMENTARY_Q = 1.602176634e-19
CELL_SIDE    = 18e-9             # 18nm
DOT_DIAM     = 5e-9
EPSILON_R    = 12.9
GAMMA_DEFAULT= 1e-22             # トンネリングエネルギー [J]

def dot_positions(cx_m, cy_m):
    d = CELL_SIDE * 0.5 - DOT_DIAM * 0.5
    return [
        (cx_m - d, cy_m - d),
        (cx_m + d, cy_m - d),
        (cx_m - d, cy_m + d),
        (cx_m + d, cy_m + d),
    ]

# ============================================================
# データモデル
# ============================================================
class CT(Enum):
    NORMAL="normal"; INPUT="input"; OUTPUT="output"; FIXED="fixed"

class CZ(Enum):
    Z0=0; Z1=1; Z2=2; Z3=3

@dataclass
class Cell:
    id: int; x: float; y: float
    ct: CT = CT.NORMAL
    pol: float = 0.0
    label: str = ""
    clock: CZ = CZ.Z0
    rotate: float = 0.0

    def charges(self):
        p = self.pol
        hi = min(1.0, max(0.08, abs(p)))
        return [hi,0.08,0.08,hi] if p >= 0 else [0.08,hi,hi,0.08]

    def center_m(self):
        scale = CELL_SIDE / GRID
        return self.x * scale, self.y * scale

FILL   = {CT.NORMAL:"#1a2332",CT.INPUT:"#1a1a2e",CT.OUTPUT:"#1e1a14",CT.FIXED:"#1e1414"}
BORDER = {CT.NORMAL:"#00d4aa",CT.INPUT:"#7c5cfc",CT.OUTPUT:"#f7931a",CT.FIXED:"#e74c3c"}
TINT   = ["#00d4aa33","#7c5cfc33","#f7931a33","#e74c3c33"]
BADGE  = {CT.INPUT:"IN",CT.OUTPUT:"OUT",CT.FIXED:"FIX"}
SEL="select"; PLC="place"; WIR="wire"; LBL="label"; DEL="delete"

def kink_energy(cell_a: Cell, cell_b: Cell) -> float:
    coeff = ELEMENTARY_Q**2 / (4 * math.pi * EPSILON_0 * EPSILON_R)
    dots_a = dot_positions(*cell_a.center_m())
    dots_b = dot_positions(*cell_b.center_m())
    sign = [+1,-1,-1,+1]
    Ek = 0.0
    for i,(ax,ay) in enumerate(dots_a):
        for j,(bx,by) in enumerate(dots_b):
            r = math.sqrt((ax-bx)**2+(ay-by)**2)
            if r < 1e-12: continue
            Ek += sign[i]*sign[j] / r
    return coeff * Ek

def get_neighbors(cells, cell, radius=1.5):
    return [c for c in cells if c.id != cell.id
            and abs(c.x-cell.x) <= GRID*radius
            and abs(c.y-cell.y) <= GRID*radius]

# ============================================================
# Engine 1: Digital Simulation Engine (Discrete Pipeline)
# ============================================================
class DigitalEngine:
    def run(self, cells, max_iter, tolerance, input_waveforms=None):
        mobile = [c for c in cells if c.ct not in (CT.INPUT, CT.FIXED)]
        inputs = [c for c in cells if c.ct == CT.INPUT]
        outputs = [c for c in cells if c.ct == CT.OUTPUT]
        history = [{c.id: c.pol for c in cells}]

        if not mobile: return True, 0.0, 0.0, {c.id: c.pol for c in cells}, history
        for c in mobile: c.pol = 0.0

        if input_waveforms:
            max_cycles = max(len(wf) for wf in input_waveforms.values()) + 8
            max_ticks = max_cycles * 4
        else:
            max_ticks = max_iter * 4

        latency_ticks = -1
        captured_outputs = {c.id: c.pol for c in cells}
        tick = 0

        for tick in range(max_ticks):
            cycle = tick // 4
            if input_waveforms:
                for c in inputs:
                    if c.id in input_waveforms:
                        wf = input_waveforms[c.id]
                        c.pol = wf[min(cycle, len(wf) - 1)]

            switch_zone = tick % 4
            hold_zone = (tick - 1) % 4

            for cell in mobile:
                if cell.clock.value not in (switch_zone, hold_zone):
                    cell.pol = 0.0

            eval_cells = [c for c in mobile if c.clock.value == switch_zone]
            for cell in eval_cells:
                nbs = get_neighbors(cells, cell)
                if not nbs: continue
                vote = sum(1 if nb.pol > 0.5 else (-1 if nb.pol < -0.5 else 0) for nb in nbs)
                if vote > 0:   cell.pol = 1.0
                elif vote < 0: cell.pol = -1.0
                else:          cell.pol = 0.0

            history.append({c.id: c.pol for c in cells})

            if latency_ticks < 0 and outputs and all(abs(o.pol) > 0.5 for o in outputs):
                latency_ticks = tick + 1
                captured_outputs = {c.id: c.pol for c in cells}
            
            if not input_waveforms and latency_ticks > 0 and tick >= latency_ticks + 4: break

        latency_cycles = latency_ticks / 4.0 if latency_ticks > 0 else float(tick // 4)
        speed_ps = round(1000.0 * (tick + 1) / max(max_ticks, 1), 2)
        return True, latency_cycles, speed_ps, captured_outputs, history

# ============================================================
# Engine 2: Nonlinear Approximation Engine (Continuous Euler)
# ============================================================
class NonlinearEngine:
    def run(self, cells, max_iter, tolerance, gamma=GAMMA_DEFAULT, input_waveforms=None):
        mobile = [c for c in cells if c.ct not in (CT.INPUT,CT.FIXED)]
        inputs = [c for c in cells if c.ct == CT.INPUT]
        outputs = [c for c in cells if c.ct == CT.OUTPUT]
        history = [{c.id: c.pol for c in cells}]

        if not mobile: return True, 0.0, 0.0, {c.id:c.pol for c in cells}, history
        for c in mobile: c.pol = 0.0

        nb_cache = {c.id: get_neighbors(cells, c) for c in mobile}
        ek_cache = {}
        for cell in mobile:
            for nb in nb_cache[cell.id]:
                key = (min(cell.id,nb.id), max(cell.id,nb.id))
                if key not in ek_cache: ek_cache[key] = kink_energy(cell, nb)

        # 連続時間パラメータ (1サイクル10ps, 緩和時間1ps)
        tau = 1e-12
        T_cycle = 1e-11
        steps_per_cycle = 40
        dt = T_cycle / steps_per_cycle
        gamma_max = 9.8e-22
        gamma_min = gamma # UIからの入力を下限とする

        wf_cycles = max(len(wf) for wf in input_waveforms.values()) if input_waveforms else max_iter
        total_cycles = wf_cycles + 2
        total_steps = total_cycles * steps_per_cycle
        
        latency_step = -1
        captured_outputs = {c.id: c.pol for c in cells}
        step = 0

        for step in range(total_steps):
            t_frac = step / steps_per_cycle
            cycle = int(t_frac)

            if input_waveforms:
                for c in inputs:
                    if c.id in input_waveforms:
                        wf = input_waveforms[c.id]
                        c.pol = wf[min(cycle, len(wf) - 1)]

            new_pols = {}
            for cell in mobile:
                # 4相クロックの物理的な台形波を生成
                phi = (t_frac - cell.clock.value * 0.25) % 1.0
                if phi < 0.25:   gamma_t = gamma_max - (gamma_max - gamma_min) * (phi / 0.25)
                elif phi < 0.50: gamma_t = gamma_min
                elif phi < 0.75: gamma_t = gamma_min + (gamma_max - gamma_min) * ((phi - 0.5) / 0.25)
                else:            gamma_t = gamma_max

                Ek_sum = sum(ek_cache[(min(cell.id,nb.id), max(cell.id,nb.id))] * nb.pol for nb in nb_cache[cell.id])
                
                # Nonlinear ターゲット状態
                x = Ek_sum / (2.0 * gamma_t)
                P_steady = x / math.sqrt(1.0 + x*x) if abs(x) > 1e-30 else 0.0
                P_steady = max(-1.0, min(1.0, P_steady))
                
                # オイラー積分による連続的な状態更新
                dP_dt = (P_steady - cell.pol) / tau
                new_pols[cell.id] = cell.pol + dP_dt * dt

            for cell in mobile:
                cell.pol = max(-1.0, min(1.0, new_pols[cell.id]))

            history.append({c.id: c.pol for c in cells})
            
            if latency_step < 0 and outputs and all(abs(o.pol) > 0.5 for o in outputs):
                latency_step = step
                captured_outputs = {c.id: c.pol for c in cells}
                
            if not input_waveforms and latency_step > 0 and step >= latency_step + steps_per_cycle: break

        latency_cycles = latency_step / steps_per_cycle if latency_step > 0 else float(total_cycles)
        speed_ps = round(1000.0 * (step + 1) / max(total_steps,1), 2)
        return True, latency_cycles, speed_ps, captured_outputs, history

# ============================================================
# Engine 3: Two-State Hamiltonian Engine (Continuous Euler)
# ============================================================
class TwoStateEngine:
    def run(self, cells, max_iter, tolerance, gamma=GAMMA_DEFAULT, input_waveforms=None):
        mobile = [c for c in cells if c.ct not in (CT.INPUT,CT.FIXED)]
        inputs = [c for c in cells if c.ct == CT.INPUT]
        outputs = [c for c in cells if c.ct == CT.OUTPUT]
        history = [{c.id: c.pol for c in cells}]

        if not mobile: return True, 0.0, 0.0, {c.id:c.pol for c in cells}, history
        for c in mobile: c.pol = 0.0

        nb_cache = {c.id: get_neighbors(cells, c) for c in mobile}
        ek_cache = {}
        for cell in mobile:
            for nb in nb_cache[cell.id]:
                key = (min(cell.id,nb.id), max(cell.id,nb.id))
                if key not in ek_cache: ek_cache[key] = kink_energy(cell, nb)

        tau = 1e-12
        T_cycle = 1e-11
        steps_per_cycle = 40
        dt = T_cycle / steps_per_cycle
        gamma_max = 9.8e-22
        gamma_min = gamma

        wf_cycles = max(len(wf) for wf in input_waveforms.values()) if input_waveforms else max_iter
        total_cycles = wf_cycles + 2
        total_steps = total_cycles * steps_per_cycle
        
        latency_step = -1
        captured_outputs = {c.id: c.pol for c in cells}
        step = 0

        for step in range(total_steps):
            t_frac = step / steps_per_cycle
            cycle = int(t_frac)

            if input_waveforms:
                for c in inputs:
                    if c.id in input_waveforms:
                        wf = input_waveforms[c.id]
                        c.pol = wf[min(cycle, len(wf) - 1)]

            new_pols = {}
            for cell in mobile:
                phi = (t_frac - cell.clock.value * 0.25) % 1.0
                if phi < 0.25:   gamma_t = gamma_max - (gamma_max - gamma_min) * (phi / 0.25)
                elif phi < 0.50: gamma_t = gamma_min
                elif phi < 0.75: gamma_t = gamma_min + (gamma_max - gamma_min) * ((phi - 0.5) / 0.25)
                else:            gamma_t = gamma_max

                Ek_eff = sum(ek_cache[(min(cell.id,nb.id), max(cell.id,nb.id))] * nb.pol for nb in nb_cache[cell.id])
                
                # ハミルトニアンの固有値解析によるターゲット状態
                H = np.array([[-0.5 * Ek_eff, -gamma_t], [-gamma_t, 0.5 * Ek_eff]])
                eigenvalues, eigenvectors = np.linalg.eigh(H)
                ground_state = eigenvectors[:, 0]
                P_steady = float(ground_state[0]**2 - ground_state[1]**2)
                P_steady = max(-1.0, min(1.0, P_steady))
                
                dP_dt = (P_steady - cell.pol) / tau
                new_pols[cell.id] = cell.pol + dP_dt * dt

            for cell in mobile:
                cell.pol = max(-1.0, min(1.0, new_pols[cell.id]))

            history.append({c.id: c.pol for c in cells})
            
            if latency_step < 0 and outputs and all(abs(o.pol) > 0.5 for o in outputs):
                latency_step = step
                captured_outputs = {c.id: c.pol for c in cells}
                
            if not input_waveforms and latency_step > 0 and step >= latency_step + steps_per_cycle: break

        latency_cycles = latency_step / steps_per_cycle if latency_step > 0 else float(total_cycles)
        speed_ps = round(1000.0 * (step + 1) / max(total_steps,1), 2)
        return True, latency_cycles, speed_ps, captured_outputs, history

# ============================================================
# SimWorker
# ============================================================
class SimWorker(QObject):
    done = Signal(tuple)
    def __init__(self, cells, engine_type, max_iter, tolerance, gamma, input_waveforms=None):
        super().__init__()
        self.cells = cells
        self.engine_type = engine_type
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.gamma = gamma
        self.input_waveforms = input_waveforms

    def run(self):
        if self.engine_type == 0:
            eng = DigitalEngine()
            result = eng.run(self.cells, self.max_iter, self.tolerance, self.input_waveforms)
        elif self.engine_type == 1:
            eng = NonlinearEngine()
            result = eng.run(self.cells, self.max_iter, self.tolerance, self.gamma, self.input_waveforms)
        else:
            eng = TwoStateEngine()
            result = eng.run(self.cells, self.max_iter, self.tolerance, self.gamma, self.input_waveforms)
        self.done.emit(result)

# ============================================================
# 波形ウィンドウ (マルチスケール対応版)
# ============================================================
class WaveformWindow(QMainWindow):
    def __init__(self, history, cells, engine_name):
        super().__init__()
        self.setWindowTitle(f"Simulation Results — {engine_name}")
        self.resize(1300, 650)
        self.setStyleSheet("background:#000;")

        tb = self.addToolBar("Tools")
        tb.setMovable(False)
        tb.setStyleSheet(
            "QToolBar{background:#1a1a1a;border-bottom:1px solid #333;padding:2px 6px;spacing:4px;}"
            "QToolButton{background:#2a2a2a;color:#ccc;border:1px solid #444;"
            "border-radius:4px;padding:4px 12px;font-size:11px;}"
            "QToolButton:hover{background:#3a3a3a;}")

        for txt, fn in [("Save PNG", self._save),
                        ("Reset Zoom", self._reset),
                        ("Zoom +", lambda: self._zoom(1.4)),
                        ("Zoom −", lambda: self._zoom(0.71))]:
            b = QToolButton(); b.setText(txt)
            b.clicked.connect(fn); tb.addWidget(b)

        lbl = QLabel(f"  Engine: {engine_name}  |  Ticks/Steps: {len(history)}")
        lbl.setStyleSheet("color:#888;font-size:11px;padding-left:12px;")
        tb.addWidget(lbl)

        self._chart = WaveChart(history, cells, engine_name)
        scroll = QScrollArea()
        scroll.setWidget(self._chart)
        scroll.setWidgetResizable(False)
        scroll.setStyleSheet(
            "QScrollArea{border:none;background:#000;}"
            "QScrollBar:horizontal{height:14px;background:#111;}"
            "QScrollBar::handle:horizontal{background:#444;border-radius:5px;min-width:30px;}"
            "QScrollBar:vertical{width:14px;background:#111;}"
            "QScrollBar::handle:vertical{background:#444;border-radius:5px;}")
        self.setCentralWidget(scroll)
        self._scroll = scroll

    def _zoom(self, f):
        self._chart.zoom(f); self._scroll.update()
    def _reset(self):
        self._chart.zoom_reset(); self._scroll.update()
    def _save(self):
        path,_ = QFileDialog.getSaveFileName(self,"Save","waveform.png","PNG (*.png)")
        if path: self._chart.grab().save(path)

class WaveChart(QWidget):
    LBL=155; RH=90; TICK=26

    def __init__(self, history, cells, engine_name):
        super().__init__()
        self.history=history; self.cells=cells; self.engine_name=engine_name
        self._zx=2.5
        self._recalc()

    def zoom(self, f):
        self._zx=max(0.2,min(20.0,self._zx*f)); self._recalc(); self.update()
    def zoom_reset(self):
        self._zx=2.5; self._recalc(); self.update()

    def _recalc(self):
        steps = max(len(self.history), 2)
        rows = 4 + len(self.cells)
        # エンジンによって時間解像度が違うため、1サイクルあたりのピクセル幅を均一化
        is_analog = "Nonlinear" in self.engine_name or "Two-State" in self.engine_name
        self.steps_per_cycle = 40 if is_analog else 4
        self.PX = 10 * self._zx * (4.0 / self.steps_per_cycle)
        
        w = int(self.LBL + steps * self.PX) + 80
        h = self.TICK + rows * self.RH + 20
        self.setFixedSize(w, h)

    def paintEvent(self, _):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor("#000"))
        
        steps = max(len(self.history), 2)
        L = self.LBL; RH = self.RH; TK = self.TICK
        PX = self.PX
        TW = int(L + steps * PX)
        spc = self.steps_per_cycle

        # 時間軸 (サイクル単位でラベリング)
        p.setPen(QPen(QColor("#555"),0.5))
        p.drawLine(L,TK,TW,TK)
        p.setFont(QFont("Arial",8)); p.setPen(QColor("#888"))
        
        cycle_px = spc * PX
        te = max(1, int(100 / cycle_px))
        
        for cycle in range(0, (steps // spc) + 1, te):
            step_idx = cycle * spc
            if step_idx >= steps: break
            x = int(L + step_idx * PX)
            p.drawLine(x,TK-5,x,TK)
            p.drawText(x+2,TK-6,f"C{cycle}")

        # クロック波形描画 (物理状態の台形波)
        for ci in range(4):
            y0=TK+ci*RH; ym=y0+RH//2; yb=y0+RH-2
            p.fillRect(L,y0,TW-L,RH,QColor("#080808" if ci%2==0 else "#050505"))
            p.fillRect(0,y0,L-1,RH,QColor("#101010"))
            
            p.setPen(QColor("#666")); p.setFont(QFont("Arial",7))
            p.drawText(4,y0+11,"High") # Relax (Null)
            p.setPen(QColor("#bbb")); p.setFont(QFont("Arial",9,QFont.Weight.Bold))
            p.drawText(4,ym+4,f"Clock {ci}")
            p.setPen(QColor("#666")); p.setFont(QFont("Arial",7))
            p.drawText(4,yb-1,"Low (Active)")
            
            p.setPen(QPen(QColor("#222"),1)); p.drawLine(0,yb+2,TW,yb+2)

            pts=[]
            for i in range(steps):
                x = int(L + i * PX)
                phase = (i / spc - ci * 0.25) % 1.0
                
                if phase < 0.25:   val = 1.0 - (phase / 0.25) * 2.0
                elif phase < 0.50: val = -1.0
                elif phase < 0.75: val = -1.0 + ((phase - 0.5) / 0.25) * 2.0
                else:              val = 1.0
                
                y = int(ym - val * (RH - 24) // 2)
                pts.append(QPoint(x, y))
                
            p.setPen(QPen(QColor("#cc2222"), 1.5))
            for i in range(len(pts)-1): p.drawLine(pts[i], pts[i+1])
            
            pen2=QPen(QColor("#003300"),0.8); pen2.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen2); p.drawLine(L,ym,TW,ym)

        # セル波形描画
        BCOL={CT.NORMAL:"#00d4aa",CT.INPUT:"#7c5cfc",
              CT.OUTPUT:"#f7931a",CT.FIXED:"#e74c3c"}
        for ci,cell in enumerate(self.cells):
            row=4+ci; y0=TK+row*RH; ym=y0+RH//2; yb=y0+RH-2
            col=BCOL.get(cell.ct,"#00d4aa")
            p.fillRect(L,y0,TW-L,RH,QColor("#080808" if row%2==0 else "#050505"))
            p.fillRect(0,y0,L-1,RH,QColor("#101010"))
            
            p.setPen(QColor("#666")); p.setFont(QFont("Arial",7))
            p.drawText(4,y0+11,"+1.00")
            name=cell.label or f"Cell {cell.id}"
            p.setPen(QColor(col)); p.setFont(QFont("Arial",9,QFont.Weight.Bold))
            p.drawText(4,ym+4,name)
            p.setPen(QColor("#666")); p.setFont(QFont("Arial",7))
            p.drawText(4,yb-1,"-1.00")
            
            p.setPen(QPen(QColor("#222"),1)); p.drawLine(0,yb+2,TW,yb+2)

            ah=(RH-18)//2
            path=QPainterPath(); first=True
            for i,snap in enumerate(self.history):
                pol=snap.get(cell.id,0.0)
                y=int(ym-pol*ah); x=int(L+i*PX)
                if first: path.moveTo(x,y); first=False
                else: path.lineTo(x,y)
            p.setPen(QPen(QColor(col),1.5))
            p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(path)

            for pol_ref,lc in [(1.0,"#003300"),(0.0,"#002200"),(-1.0,"#003300")]:
                yr=int(ym-pol_ref*ah)
                pen3=QPen(QColor(lc),0.6); pen3.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen3); p.drawLine(L,yr,TW,yr)

# ============================================================
# Truth Table Dialog
# ============================================================
class TruthTableDialog(QDialog):
    def __init__(self, inputs, outputs, results, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Truth Table (Exhaustive Verification)")
        self.resize(700, 400)
        self.setStyleSheet("background:#f8f8f8;")

        layout = QVBoxLayout(self)
        table = QTableWidget()
        table.setRowCount(len(results))
        table.setColumnCount(len(inputs) + len(outputs) + 1)
        table.setStyleSheet(
            "QTableWidget {background:#fff; gridline-color:#ccc; font-size:12px;}"
            "QHeaderView::section {background:#e8e8e8; font-weight:bold; padding:4px;}"
        )

        headers = [c.label or f"IN {c.id}" for c in inputs] + \
                  [c.label or f"OUT {c.id}" for c in outputs] + ["Converged / Latency"]
        table.setHorizontalHeaderLabels(headers)

        for r, (vec, outs, conv) in enumerate(results):
            col = 0
            for v in vec:
                val_str = "1" if v > 0 else "0"
                item = QTableWidgetItem(val_str)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor("#007755") if v > 0 else QColor("#cc4400"))
                table.setItem(r, col, item)
                col += 1
            for o in outs:
                logical = "1" if o > 0.5 else ("0" if o < -0.5 else "X")
                item = QTableWidgetItem(f"{logical}  ({o:+.2f})")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor("#007755") if logical == "1" else (QColor("#cc4400") if logical == "0" else QColor("#888")))
                table.setItem(r, col, item)
                col += 1
            
            status_text = f"レイテンシ {conv:.2f}" if isinstance(conv, float) else str(conv)
            item = QTableWidgetItem(status_text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, col, item)

        table.resizeColumnsToContents()
        layout.addWidget(table)

# ============================================================
# Canvas
# ============================================================
class Canvas(QWidget):
    s_status=Signal(str); s_count=Signal(int); s_select=Signal(object)

    def __init__(self):
        super().__init__()
        self.cells=[]; self.wires=[]; self.labels=[]
        self._cid=0; self._wid=0
        self.tool=SEL; self.pct=CT.NORMAL; self.ppol=0.0
        self.zoom=1.0; self.panx=100.0; self.pany=80.0
        self.sel=set(); self.hov=None
        self._drag=False; self._dl=QPoint()
        self._pl=None; self._ss=None; self._sc=None; self._wf=None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def w2s(self,wx,wy): return wx*self.zoom+self.panx, wy*self.zoom+self.pany
    def s2w(self,sx,sy): return (sx-self.panx)/self.zoom, (sy-self.pany)/self.zoom
    def snap(self,v):    return float(round(v/GRID)*GRID)

    def hit(self,sx,sy):
        for c in reversed(self.cells):
            cx,cy=self.w2s(c.x,c.y); sz=GRID*self.zoom
            if cx<=sx<=cx+sz and cy<=sy<=cy+sz: return c
        return None

    def at_grid(self,gx,gy):
        ix,iy=round(gx),round(gy)
        for c in self.cells:
            if round(c.x)==ix and round(c.y)==iy: return c
        return None

    def paintEvent(self,_):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor("#0a0c10"))
        self._pg(p); self._pw(p); self._plb(p)
        self._pcs(p); self._pwp(p); self._psr(p)

    def _pg(self,p):
        w,h=self.width(),self.height(); step=GRID*self.zoom
        if step<4: return
        ox=self.panx%step; oy=self.pany%step
        p.setPen(QPen(QColor("#1e2330"),0.5))
        x=ox
        while x<w: p.drawLine(int(x),0,int(x),h); x+=step
        y=oy
        while y<h: p.drawLine(0,int(y),w,int(y)); y+=step
        if step>=16:
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor("#2a3040"))
            x=ox
            while x<w:
                y=oy
                while y<h: p.drawEllipse(QRectF(x-1.5,y-1.5,3,3)); y+=step
                x+=step

    def _pw(self,p):
        half=GRID/2
        p.setPen(QPen(QColor("#3a5080"),max(1.0,2*self.zoom)))
        for w in self.wires:
            x1,y1=self.w2s(w[0]+half,w[1]+half)
            x2,y2=self.w2s(w[2]+half,w[3]+half)
            p.drawLine(int(x1),int(y1),int(x2),int(y2))

    def _plb(self,p):
        for lb in self.labels:
            sx,sy=self.w2s(lb[0],lb[1])
            p.setPen(QColor("#f7931a"))
            p.setFont(QFont("Arial",max(8,int(13*self.zoom)),QFont.Weight.Bold))
            p.drawText(int(sx),int(sy),lb[2])

    def _pcs(self,p):
        for c in self.cells:
            self._dc(p,c,c.id in self.sel,c.id==self.hov)

    def _dc(self,p,c,sel,hov):
        bh=BORDER[c.ct]; fh=FILL[c.ct]
        sx,sy=self.w2s(c.x,c.y); sz=GRID*self.zoom
        pad=sz*0.08; rx=max(3.0,4*self.zoom)
        inner=QRectF(sx+pad,sy+pad,sz-pad*2,sz-pad*2)
        rot=getattr(c,"rotate",0.0)
        cx_s=sx+sz/2; cy_s=sy+sz/2
        p.save()
        if rot!=0.0:
            p.translate(cx_s,cy_s); p.rotate(rot); p.translate(-cx_s,-cy_s)
        if sel:
            gc=QColor(bh); gc.setAlpha(80)
            p.setPen(QPen(gc,5)); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(sx+pad-6,sy+pad-6,sz-pad*2+12,sz-pad*2+12),rx+4,rx+4)
        path=QPainterPath(); path.addRoundedRect(inner,rx,rx)
        p.fillPath(path,QColor(fh)); p.fillPath(path,QColor(TINT[c.clock.value]))
        bc=QColor("#fff" if sel else bh)
        if not sel and not hov: bc.setAlphaF(0.75)
        p.setPen(QPen(bc,2.0 if sel else 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(path)
        dr=max(3.5,sz*0.10)
        for i,(dx,dy) in enumerate([(sx+sz*0.22,sy+sz*0.22),(sx+sz*0.78,sy+sz*0.22),
                                     (sx+sz*0.22,sy+sz*0.78),(sx+sz*0.78,sy+sz*0.78)]):
            dc=QColor(bh); dc.setAlphaF(min(1.0,0.1+c.charges()[i]*0.9))
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(dc)
            p.drawEllipse(QRectF(dx-dr,dy-dr,dr*2,dr*2))
        if c.label and sz>20:
            p.setPen(QColor("#fff"))
            p.setFont(QFont("Arial",max(7,int(sz*0.19)),QFont.Weight.Bold))
            p.drawText(QRectF(sx+pad,sy+pad,sz-pad*2,sz*0.36),
                Qt.AlignmentFlag.AlignHCenter|Qt.AlignmentFlag.AlignTop,c.label)
        badge=BADGE.get(c.ct)
        if badge and sz>24:
            p.setPen(QColor(bh))
            p.setFont(QFont("Arial",max(6,int(sz*0.14)),QFont.Weight.Bold))
            p.drawText(QRectF(sx+pad,sy+sz*0.60,sz-pad*2,sz*0.34),
                Qt.AlignmentFlag.AlignHCenter|Qt.AlignmentFlag.AlignVCenter,badge)
        if sz>30:
            pol=c.pol; col="#00d4aa" if pol>=0 else "#f7931a"
            p.setPen(QColor(col)); p.setFont(QFont("Arial",max(7,int(sz*0.14))))
            p.drawText(QRectF(sx,sy+sz*0.38,sz,sz*0.26),Qt.AlignmentFlag.AlignCenter,
                f"{'+' if pol>=0 else ''}{pol:.2f}")
        p.restore()

    def _pwp(self,p):
        if self._wf and self.tool==WIR:
            half=GRID/2; x1,y1=self.w2s(self._wf.x+half,self._wf.y+half)
            cur=self.mapFromGlobal(self.cursor().pos())
            pen=QPen(QColor("#00d4aaaa"),1.5); pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen); p.drawLine(int(x1),int(y1),cur.x(),cur.y())

    def _psr(self,p):
        if self._ss and self._sc:
            r=QRectF(self._ss,self._sc).normalized()
            p.setPen(QPen(QColor("#00d4aa99"),1))
            p.setBrush(QColor("#00d4aa0f")); p.drawRect(r)

    def mousePressEvent(self,e):
        sx=e.position().x(); sy=e.position().y(); btn=e.button()
        if btn in (Qt.MouseButton.MiddleButton,Qt.MouseButton.RightButton):
            self._pl=e.pos(); return
        if btn!=Qt.MouseButton.LeftButton: return
        wx,wy=self.s2w(sx,sy); gx=self.snap(wx); gy=self.snap(wy); t=self.tool
        if t==PLC:
            if self.at_grid(gx,gy):
                self.s_status.emit(f"({int(gx)},{int(gy)}) 占有済み"); return
            self._cid+=1
            pol=self.ppol
            if self.pct in (CT.INPUT,CT.FIXED) and pol==0.0: pol=1.0
            c=Cell(self._cid,gx,gy,self.pct,pol)
            self.cells.append(c); self.s_count.emit(len(self.cells))
            self.s_status.emit(f"✓ セル{self._cid}[{self.pct.value}]({int(gx)},{int(gy)})")
            self.update(); return
        if t==DEL:
            c=self.hit(sx,sy)
            if c:
                self.cells=[x for x in self.cells if x.id!=c.id]
                self.sel.discard(c.id); self.s_count.emit(len(self.cells))
            self.update(); return
        if t==WIR:
            c=self.hit(sx,sy)
            if c: self._wf=c
            return
        if t==LBL:
            txt,ok=QInputDialog.getText(self,"ラベル","テキスト:")
            if ok and txt.strip(): self.labels.append((gx,gy,txt.strip()))
            self.update(); return
        if t==SEL:
            c=self.hit(sx,sy)
            if c:
                if not e.modifiers()&Qt.KeyboardModifier.ShiftModifier: self.sel={c.id}
                else: self.sel^={c.id}
                self._drag=True; self._dl=e.pos(); self.s_select.emit(c)
            else:
                self.sel.clear()
                self._ss=QPointF(e.position()); self._sc=QPointF(e.position())
                self.s_select.emit(None)
            self.update()

    def mouseMoveEvent(self,e):
        sx,sy=e.position().x(),e.position().y()
        if self._pl is not None:
            d=e.pos()-self._pl; self.panx+=d.x(); self.pany+=d.y()
            self._pl=e.pos(); self.update(); return
        if self._drag and self.sel:
            d=e.pos()-self._dl; dx=d.x()/self.zoom; dy=d.y()/self.zoom
            for c in self.cells:
                if c.id in self.sel: c.x=self.snap(c.x+dx); c.y=self.snap(c.y+dy)
            self._dl=e.pos(); self.update(); return
        if self._ss is not None:
            self._sc=QPointF(e.position()); self.update(); return
        c=self.hit(sx,sy); hid=c.id if c else None
        if hid!=self.hov: self.hov=hid; self.update()
        if self._wf: self.update()
        wx,wy=self.s2w(sx,sy)
        self.s_status.emit(f"X:{int(wx)}  Y:{int(wy)} | {self.tool} | Cells:{len(self.cells)}")

    def mouseReleaseEvent(self,e):
        if self._pl is not None: self._pl=None; return
        if self._wf and self.tool==WIR:
            sx,sy=e.position().x(),e.position().y(); c=self.hit(sx,sy)
            if c and c.id!=self._wf.id:
                self._wid+=1; self.wires.append((self._wf.x,self._wf.y,c.x,c.y))
                self.s_status.emit(f"配線:{self._wf.id}→{c.id}")
            self._wf=None; self.update(); return
        if self._ss and self._sc:
            r=QRectF(self._ss,self._sc).normalized()
            for c in self.cells:
                cx,cy=self.w2s(c.x,c.y); sz=GRID*self.zoom
                if r.intersects(QRectF(cx,cy,sz,sz)): self.sel.add(c.id)
            self._ss=None; self._sc=None; self.update()
        self._drag=False

    def wheelEvent(self,e):
        f=1.12 if e.angleDelta().y()>0 else 0.89
        mx,my=e.position().x(),e.position().y()
        self.panx=(self.panx-mx)*f+mx; self.pany=(self.pany-my)*f+my
        self.zoom=max(0.1,min(6.0,self.zoom*f)); self.update()

    def keyPressEvent(self,e):
        if e.key() in (Qt.Key.Key_Delete,Qt.Key.Key_Backspace):
            self.cells=[c for c in self.cells if c.id not in self.sel]
            self.sel.clear(); self.s_count.emit(len(self.cells)); self.update()
        elif e.key()==Qt.Key.Key_Escape:
            self.sel.clear(); self._wf=None; self.update()
        elif e.key()==Qt.Key.Key_A and e.modifiers()&Qt.KeyboardModifier.ControlModifier:
            self.sel={c.id for c in self.cells}; self.update()

    def fit(self):
        if not self.cells: return
        xs=[c.x for c in self.cells]; ys=[c.y for c in self.cells]
        m=80; w=max(1,max(xs)-min(xs)+GRID); h=max(1,max(ys)-min(ys)+GRID)
        self.zoom=min((self.width()-m*2)/w,(self.height()-m*2)/h,2.5)
        self.panx=m-min(xs)*self.zoom; self.pany=m-min(ys)*self.zoom; self.update()

# ============================================================
# Properties Panel
# ============================================================
class Props(QWidget):
    s_redraw=Signal()

    def __init__(self):
        super().__init__()
        self._c=None; self._block=False
        self.setFixedWidth(220)
        self.setStyleSheet("background:#f8f8f8;")

        root=QVBoxLayout(self)
        root.setContentsMargins(8,8,8,8); root.setSpacing(6)

        GS=("QGroupBox{color:#555;font-size:10px;font-weight:bold;"
            "border:1px solid #ccc;border-radius:6px;margin-top:8px;padding-top:10px;}"
            "QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 3px;}")
        IS=("QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox{"
            "background:#fff;color:#222;border:1px solid #ccc;"
            "border-radius:4px;padding:3px 6px;font-size:11px;}"
            "QLineEdit:focus,QComboBox:focus{border-color:#00aa77;}"
            "QComboBox QAbstractItemView{background:#fff;color:#222;}")
        SS=("QSlider::groove:horizontal{height:5px;background:#ddd;border-radius:2px;}"
            "QSlider::handle:horizontal{background:#00aa77;width:14px;height:14px;"
            "margin:-5px 0;border-radius:7px;}"
            "QSlider::sub-page:horizontal{background:#00aa77;border-radius:2px;}")

        def grp(t):
            g=QGroupBox(t); g.setStyleSheet(GS); return g
        def mu(t):
            w=QLabel(t); w.setStyleSheet("color:#666;font-size:10px;"); return w
        def vl(t="--"):
            w=QLabel(t)
            w.setStyleSheet("color:#007755;font-size:11px;font-weight:bold;")
            w.setAlignment(Qt.AlignmentFlag.AlignRight); return w

        gi=grp("Cell Info"); li=QVBoxLayout(gi); li.setSpacing(3); self._iv={}
        for k,l in [("id","ID"),("type","Type"),("pos","Pos")]:
            row=QHBoxLayout(); row.addWidget(mu(l)); v=vl()
            row.addWidget(v); li.addLayout(row); self._iv[k]=v
        root.addWidget(gi)

        gp=grp("分極 / Polarization"); lp=QVBoxLayout(gp); lp.setSpacing(5)
        row=QHBoxLayout(); row.addWidget(mu("値"))
        self._plbl=QLabel("+0.00")
        self._plbl.setStyleSheet("color:#007755;font-size:14px;font-weight:bold;font-family:monospace;")
        self._plbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self._plbl); lp.addLayout(row)
        self._sl=QSlider(Qt.Orientation.Horizontal)
        self._sl.setRange(-100,100); self._sl.setValue(0); self._sl.setStyleSheet(SS)
        self._sl.valueChanged.connect(self._on_sl); lp.addWidget(self._sl)
        br=QHBoxLayout()
        for v2,t,col in [(-1,"−1","#cc4400"),(0,"　0","#888"),(1,"+1","#007755")]:
            b=QPushButton(t); b.setFixedHeight(26)
            b.setStyleSheet(f"QPushButton{{background:#f0f0f0;color:{col};"
                            f"border:1px solid #ccc;border-radius:4px;font-size:12px;font-weight:bold;}}"
                            f"QPushButton:hover{{background:#e0e0e0;}}")
            b.clicked.connect(lambda _,vv=v2: self._sl.setValue(vv*100))
            br.addWidget(b)
        lp.addLayout(br); root.addWidget(gp)

        gl=grp("ラベル / Label"); ll=QVBoxLayout(gl)
        self._le=QLineEdit(); self._le.setPlaceholderText("例: A, IN1 ...")
        self._le.setMaxLength(12); self._le.setStyleSheet(IS)
        self._le.textChanged.connect(self._on_lbl); ll.addWidget(self._le)
        root.addWidget(gl)

        gc=grp("クロック / Clock"); lc=QVBoxLayout(gc)
        self._ck=QComboBox(); self._ck.setStyleSheet(IS)
        for i in range(4): self._ck.addItem(f"Zone {i}")
        self._ck.currentIndexChanged.connect(self._on_ck); lc.addWidget(self._ck)
        root.addWidget(gc)

        gr=grp("回転 / Rotate"); lr=QVBoxLayout(gr); lr.setSpacing(4)
        rrow=QHBoxLayout(); rrow.addWidget(mu("角度"))
        self._rlbl=QLabel("0°")
        self._rlbl.setStyleSheet("color:#007755;font-size:12px;font-weight:bold;")
        self._rlbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        rrow.addWidget(self._rlbl); lr.addLayout(rrow)
        rbrow=QHBoxLayout()
        for deg,txt in [(0,"0°"),(45,"45°"),(90,"90°"),(135,"135°")]:
            b=QPushButton(txt); b.setFixedHeight(24)
            b.setStyleSheet("QPushButton{background:#f0f0f0;color:#333;border:1px solid #ccc;"
                            "border-radius:4px;font-size:10px;}"
                            "QPushButton:hover{background:#e0e0e0;}")
            b.clicked.connect(lambda _,d=deg: self._set_rot(d))
            rbrow.addWidget(b)
        lr.addLayout(rbrow); root.addWidget(gr)

        gsim=grp("シミュレーション設定"); lsim=QVBoxLayout(gsim); lsim.setSpacing(5)

        erow=QHBoxLayout(); erow.addWidget(mu("Engine"))
        self._eng=QComboBox(); self._eng.setStyleSheet(IS)
        self._eng.addItems(["Digital (Pipeline)","Nonlinear Approx.","Two-State Hamiltonian"])
        self._eng.setCurrentIndex(1) # Default to Nonlinear
        erow.addWidget(self._eng); lsim.addLayout(erow)

        mrow=QHBoxLayout(); mrow.addWidget(mu("Max Iter / Cycles"))
        self._max_iter=QSpinBox(); self._max_iter.setStyleSheet(IS)
        self._max_iter.setRange(1,10000); self._max_iter.setValue(20)
        self._max_iter.setSingleStep(10)
        mrow.addWidget(self._max_iter); lsim.addLayout(mrow)

        trow=QHBoxLayout(); trow.addWidget(mu("Tolerance"))
        self._tol=QDoubleSpinBox(); self._tol.setStyleSheet(IS)
        self._tol.setRange(1e-6,1.0); self._tol.setValue(1e-3)
        self._tol.setDecimals(6); self._tol.setSingleStep(1e-4)
        trow.addWidget(self._tol); lsim.addLayout(trow)

        grow=QHBoxLayout(); grow.addWidget(mu("γ [×10⁻²²J]"))
        self._gamma=QDoubleSpinBox(); self._gamma.setStyleSheet(IS)
        self._gamma.setRange(0.01,100.0); self._gamma.setValue(1.0)
        self._gamma.setDecimals(2); self._gamma.setSingleStep(0.1)
        grow.addWidget(self._gamma); lsim.addLayout(grow)

        root.addWidget(gsim)

        gs=grp("シミュレーション結果"); ls=QVBoxLayout(gs); ls.setSpacing(3)
        self._sv={}
        for k,l in [("eng","Engine"),("st","状態"),("cv","収束/到達"),("sp","速度")]:
            row=QHBoxLayout(); row.addWidget(mu(l))
            v=QLabel("--"); v.setStyleSheet("color:#888;font-size:10px;font-family:monospace;")
            v.setAlignment(Qt.AlignmentFlag.AlignRight)
            row.addWidget(v); ls.addLayout(row); self._sv[k]=v
        self._bw=QWidget(); self._bl=QVBoxLayout(self._bw)
        self._bl.setSpacing(2); self._bl.setContentsMargins(0,4,0,0)
        sc=QScrollArea(); sc.setWidget(self._bw); sc.setWidgetResizable(True)
        sc.setMaximumHeight(130)
        sc.setStyleSheet("QScrollArea{border:none;background:#f8f8f8;}")
        ls.addWidget(sc); root.addWidget(gs)
        root.addStretch()
        self.set_cell(None)

    def get_sim_params(self):
        return (self._eng.currentIndex(),
                self._max_iter.value(),
                self._tol.value(),
                self._gamma.value() * 1e-22)

    def get_engine_name(self):
        return self._eng.currentText()

    def set_cell(self,c):
        self._c=c; self._block=True; ok=c is not None
        if ok:
            self._iv["id"].setText(str(c.id))
            self._iv["type"].setText(c.ct.value)
            self._iv["pos"].setText(f"{int(c.x)},{int(c.y)}")
            self._upd(c.pol); self._sl.setValue(int(c.pol*100))
            self._le.setText(c.label); self._ck.setCurrentIndex(c.clock.value)
            rot=int(getattr(c,"rotate",0.0)); self._rlbl.setText(f"{rot}°")
        else:
            for w in self._iv.values(): w.setText("--")
            self._plbl.setText("--"); self._sl.setValue(0); self._le.clear()
        for w in (self._sl,self._le,self._ck): w.setEnabled(ok)
        self._block=False

    def _upd(self,pol):
        col="#007755" if pol>=0 else "#cc4400"
        self._plbl.setText(f"{'+' if pol>=0 else ''}{pol:.2f}")
        self._plbl.setStyleSheet(f"color:{col};font-size:14px;font-weight:bold;font-family:monospace;")

    def _on_sl(self,v):
        if self._block: return
        pol=v/100.0; self._upd(pol)
        if self._c: self._c.pol=pol; self.s_redraw.emit()

    def _on_lbl(self,t):
        if self._block or not self._c: return
        self._c.label=t; self.s_redraw.emit()

    def _on_ck(self,i):
        if self._block or not self._c: return
        self._c.clock=CZ(i); self.s_redraw.emit()

    def _set_rot(self,deg):
        if not self._c: return
        self._c.rotate=float(deg); self._rlbl.setText(f"{deg}°")
        self.s_redraw.emit()

    def show_sim(self,r,cells,engine_name):
        col="#007755" if r[0] else "#cc4400"
        self._sv["eng"].setText(engine_name)
        self._sv["eng"].setStyleSheet("color:#333;font-size:9px;font-family:monospace;")
        self._sv["st"].setText("完了/収束" if r[0] else "未収束")
        self._sv["st"].setStyleSheet(f"color:{col};font-size:10px;font-family:monospace;")
        
        if isinstance(r[1], float): self._sv["cv"].setText(f"{r[1]:.2f} サイクル")
        else: self._sv["cv"].setText(f"{r[1]}回反復")
            
        self._sv["cv"].setStyleSheet(f"color:{col};font-size:10px;font-family:monospace;")
        self._sv["sp"].setText(f"{r[2]} ps")
        self._sv["sp"].setStyleSheet("color:#5533bb;font-size:10px;font-family:monospace;")
        while self._bl.count():
            it=self._bl.takeAt(0)
            if it.widget(): it.widget().deleteLater()
        for c in cells:
            pol=r[3].get(c.id,0.0); col2="#007755" if pol>=0 else "#cc4400"
            row=QHBoxLayout(); row.setContentsMargins(0,0,0,0)
            nm=QLabel((c.label or f"C{c.id}")[:6]); nm.setFixedWidth(34)
            nm.setStyleSheet("color:#888;font-size:9px;font-family:monospace;")
            pv=QLabel(f"{'+' if pol>=0 else ''}{pol:.3f}"); pv.setFixedWidth(52)
            pv.setStyleSheet(f"color:{col2};font-size:9px;font-family:monospace;")
            bar=QProgressBar(); bar.setRange(0,100); bar.setValue(int(abs(pol)*100))
            bar.setFixedHeight(4); bar.setTextVisible(False)
            bar.setStyleSheet(f"QProgressBar{{background:#ddd;border-radius:2px;border:none;}}"
                              f"QProgressBar::chunk{{background:{col2};border-radius:2px;}}")
            row.addWidget(nm); row.addWidget(bar); row.addWidget(pv)
            cw=QWidget(); cw.setLayout(row); self._bl.addWidget(cw)

# ============================================================
# MainWindow
# ============================================================
TBS="""
QToolBar{background:#fff;border-bottom:1px solid #ccc;padding:3px 8px;spacing:4px;}
QToolButton{background:#f5f5f5;color:#333;border:1px solid #ccc;
    border-radius:5px;padding:5px 12px;font-size:12px;min-width:56px;}
QToolButton:hover{background:#e8e8e8;color:#111;border-color:#aaa;}
QToolButton:checked{background:#dff5f0;color:#007755;border-color:#00aa77;font-weight:bold;}
QToolButton#inp:checked{background:#ede8ff;color:#5533bb;border-color:#7c5cfc;}
QToolButton#out:checked{background:#fff3e0;color:#aa5500;border-color:#f7931a;}
QToolButton#fix:checked{background:#ffe8e8;color:#aa2222;border-color:#e74c3c;}
QToolButton#sim{background:#dff5f0;color:#006644;border-color:#00aa77;
    font-weight:bold;min-width:140px;}
QToolButton#sim:hover{background:#cceeee;}
QToolButton#sim:disabled{color:#aaa;border-color:#ccc;background:#f5f5f5;}
"""

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("QCADesigner Py v5  [Walus et al. 2004]")
        self.resize(1300,800); self.setMinimumSize(900,600)
        self.setStyleSheet(
            "QMainWindow{background:#f0f0f0;}"
            "QStatusBar{background:#e8e8e8;color:#333;"
            "font-size:11px;border-top:1px solid #ccc;padding:2px 10px;}"
            "QSplitter::handle{background:#ccc;width:1px;}")

        tb=QToolBar(); tb.setMovable(False); tb.setStyleSheet(TBS)
        self.addToolBar(tb)

        def mkb(t,chk=False,oid=""):
            b=QToolButton(); b.setText(t); b.setCheckable(chk)
            if oid: b.setObjectName(oid)
            return b

        def sep():
            f=QFrame(); f.setFrameShape(QFrame.Shape.VLine)
            f.setStyleSheet("QFrame{color:#ccc;}"); return f

        for t,fn in [("＋New",self._new),("Open",self._open),("Save",self._save)]:
            b=mkb(t); b.clicked.connect(fn); tb.addWidget(b)
        tb.addWidget(sep())

        self._tb={}; tg=QButtonGroup(self); tg.setExclusive(True)
        for t,m in [("↖ Select",SEL),("■ Place",PLC),("─ Wire",WIR),
                    ("Ａ Label",LBL),("✕ Delete",DEL)]:
            b=mkb(t,True); tg.addButton(b); tb.addWidget(b); self._tb[m]=b
            b.pressed.connect(lambda m=m: self._st(m))
        self._tb[SEL].setChecked(True); tb.addWidget(sep())

        self._cb={}; cg=QButtonGroup(self); cg.setExclusive(True)
        for t,ct,oid in [("Normal",CT.NORMAL,""),("Input",CT.INPUT,"inp"),
                         ("Output",CT.OUTPUT,"out"),("Fixed",CT.FIXED,"fix")]:
            b=mkb(t,True,oid); cg.addButton(b); tb.addWidget(b); self._cb[ct]=b
            b.pressed.connect(lambda c=ct: self._sc2(c))
        self._cb[CT.NORMAL].setChecked(True); tb.addWidget(sep())

        bf=mkb("⊞ Fit"); bf.clicked.connect(lambda: self.cv.fit()); tb.addWidget(bf)
        tb.addWidget(sep())

        self._bs = mkb("▶ Run Simulation",oid="sim")
        self._bs.clicked.connect(self._sim); tb.addWidget(self._bs)

        self._b_tt = mkb("▦ Truth Table", oid="tt")
        self._b_tt.setStyleSheet("QToolButton#tt{color:#aa5500; font-weight:bold;}")
        self._b_tt.clicked.connect(self._run_truth_table); tb.addWidget(self._b_tt)

        self._b_vec = mkb("♒ Vector Sim", oid="vec")
        self._b_vec.setStyleSheet("QToolButton#vec{color:#5533bb; font-weight:bold;}")
        self._b_vec.clicked.connect(self._run_vector_sim); tb.addWidget(self._b_vec)

        spc=QWidget(); spc.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred)
        tb.addWidget(spc)
        self._il=QLabel("Cells: 0")
        self._il.setStyleSheet("color:#666;font-size:10px;font-family:monospace;padding-right:10px;")
        tb.addWidget(self._il)

        cw=QWidget(); self.setCentralWidget(cw)
        lay=QHBoxLayout(cw); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        spl=QSplitter(Qt.Orientation.Horizontal); spl.setChildrenCollapsible(False)
        self.cv=Canvas(); self.pr=Props()
        spl.addWidget(self.cv); spl.addWidget(self.pr)
        spl.setStretchFactor(0,1); spl.setSizes([1050,220]); lay.addWidget(spl)

        self.sb=QStatusBar(); self.setStatusBar(self.sb)
        self.sb.showMessage("QCADesigner Py v5  |  論文: Walus et al. 2004")

        self.cv.s_status.connect(self.sb.showMessage)
        self.cv.s_count.connect(lambda n: self._il.setText(f"Cells: {n}"))
        self.cv.s_select.connect(self._on_sel)
        self.pr.s_redraw.connect(self.cv.update)

        for key,fn in [
            ("S",lambda:self._st(SEL)),("P",lambda:self._st(PLC)),
            ("W",lambda:self._st(WIR)),("L",lambda:self._st(LBL)),
            ("D",lambda:self._st(DEL)),
            ("1",lambda:self._sc2(CT.NORMAL)),("2",lambda:self._sc2(CT.INPUT)),
            ("3",lambda:self._sc2(CT.OUTPUT)),("4",lambda:self._sc2(CT.FIXED)),
            ("F",lambda:self.cv.fit()),("Space",self._sim),
            ("Ctrl+N",self._new),("Ctrl+O",self._open),("Ctrl+S",self._save),
        ]:
            sc=QShortcut(QKeySequence(key),self); sc.activated.connect(fn)

        self._wwin=None
        self._demo(); self.cv.fit()

    def _st(self,m):
        self.cv.tool=m
        if m in self._tb: self._tb[m].setChecked(True)
        self.sb.showMessage(f"ツール: {m}")

    def _sc2(self,ct):
        self.cv.pct=ct
        self.cv.ppol=1.0 if ct in (CT.INPUT,CT.FIXED) else 0.0
        if ct in self._cb: self._cb[ct].setChecked(True)

    def _on_sel(self,c):
        self.pr.set_cell(c)
        if c: self.sb.showMessage(f"選択: セル{c.id} | {c.ct.value} | 分極={c.pol:+.2f}")

    def _sim(self):
        if not self.cv.cells:
            QMessageBox.information(self,"Info","セルがありません"); return
        if hasattr(self,'_th') and self._th.isRunning(): return

        eng_idx, max_iter, tol, gamma = self.pr.get_sim_params()
        eng_name = self.pr.get_engine_name()

        self._bs.setText("計算中..."); self._bs.setEnabled(False)
        self.sb.showMessage(f"{eng_name} で計算中...")

        self._th=QThread()
        self._wk=SimWorker(self.cv.cells, eng_idx, max_iter, tol, gamma)
        self._wk.moveToThread(self._th)
        self._th.started.connect(self._wk.run)
        self._wk.done.connect(self._sim_done)
        self._wk.done.connect(self._th.quit)
        self._th.start()

    def _sim_done(self,r):
        eng_name = self.pr.get_engine_name()
        self._bs.setText("▶ Run Simulation"); self._bs.setEnabled(True)
        self._b_vec.setText("♒ Vector Sim"); self._b_vec.setEnabled(True)
        
        self.pr.show_sim(r, self.cv.cells, eng_name); self.cv.update()
        ok="OK" if r[0] else "WARN"
        
        if isinstance(r[1], float): msg_iter = f"レイテンシ: {r[1]:.2f} サイクル"
        else: msg_iter = f"{r[1]}回反復"
            
        self.sb.showMessage(f"[{ok}] {eng_name} | {'完了' if r[0] else '未収束'} | {msg_iter} | {r[2]} ps")
        history=r[4] if len(r)>4 else [{c.id:c.pol for c in self.cv.cells}]
        self._wwin=WaveformWindow(history, self.cv.cells, eng_name)
        self._wwin.show(); self._wwin.raise_()

    def _run_truth_table(self):
        inputs = sorted([c for c in self.cv.cells if c.ct == CT.INPUT], key=lambda c: c.id)
        outputs = sorted([c for c in self.cv.cells if c.ct == CT.OUTPUT], key=lambda c: c.id)

        if not inputs or not outputs:
            QMessageBox.information(self, "Info", "InputセルとOutputセルの両方が必要です。")
            return

        eng_idx, max_iter, tol, gamma = self.pr.get_sim_params()
        if eng_idx == 0: eng = DigitalEngine()
        elif eng_idx == 1: eng = NonlinearEngine()
        else: eng = TwoStateEngine()

        self.sb.showMessage(f"Truth Table生成中... 入力数: {len(inputs)} (計 {2**len(inputs)} パターン)")
        QApplication.processEvents()

        results = []
        for vec in itertools.product([-1.0, 1.0], repeat=len(inputs)):
            for c, v in zip(inputs, vec): c.pol = v
            for c in self.cv.cells:
                if c.ct == CT.NORMAL: c.pol = 0.0

            if eng_idx == 0:
                converged, metric, speed, final_pols, history = eng.run(self.cv.cells, max_iter, tol)
            else:
                converged, metric, speed, final_pols, history = eng.run(self.cv.cells, max_iter, tol, gamma)

            out_vals = [final_pols.get(c.id, 0.0) for c in outputs]
            status = metric if eng_idx == 0 else converged
            results.append((vec, out_vals, status))
            QApplication.processEvents()

        self._tt_dialog = TruthTableDialog(inputs, outputs, results, self)
        self._tt_dialog.show()
        self.sb.showMessage("Truth Tableの生成が完了しました。")

    def _run_vector_sim(self):
        inputs = sorted([c for c in self.cv.cells if c.ct == CT.INPUT], key=lambda c: c.id)

        if not inputs:
            QMessageBox.information(self, "Info", "テスト対象のInputセルがありません。")
            return

        eng_idx, max_iter, tol, gamma = self.pr.get_sim_params()
        
        # 波形が潰れないよう1パターンを4サイクル維持する
        HOLD_CYCLES = 4 
        num_patterns = 2 ** len(inputs)
        input_waveforms = {c.id: [] for c in inputs}

        for step in range(num_patterns):
            for i, c in enumerate(inputs):
                val = 1.0 if (step & (1 << i)) else -1.0
                for _ in range(HOLD_CYCLES):
                    input_waveforms[c.id].append(val)

        self._bs.setText("計算中..."); self._bs.setEnabled(False)
        self._b_vec.setText("計算中..."); self._b_vec.setEnabled(False)
        self.sb.showMessage(f"Vector Simulation実行中... (波形長: {len(input_waveforms[inputs[0].id])} サイクル)")

        self._th = QThread()
        self._wk = SimWorker(self.cv.cells, eng_idx, max_iter, tol, gamma, input_waveforms=input_waveforms)
        self._wk.moveToThread(self._th)
        self._th.started.connect(self._wk.run)
        self._wk.done.connect(self._sim_done)
        self._wk.done.connect(self._th.quit)
        self._th.start()

    def _demo(self):
        G=GRID; cv=self.cv
        def ac(x,y,ct,pol,lbl=""):
            cv._cid+=1; cv.cells.append(Cell(cv._cid,float(x),float(y),ct,pol,lbl))
        
        ac(0,G*2,CT.INPUT,1.0,"A"); cv.cells[-1].clock = CZ.Z0
        ac(0,G*4,CT.INPUT,-1.0,"B"); cv.cells[-1].clock = CZ.Z0
        ac(0,G*6,CT.INPUT,1.0,"C"); cv.cells[-1].clock = CZ.Z0
        
        ac(G*2,G*4,CT.NORMAL,0.0); cv.cells[-1].clock = CZ.Z1
        ac(G*4,G*4,CT.NORMAL,0.0); cv.cells[-1].clock = CZ.Z1
        
        ac(G*6,G*4,CT.OUTPUT,0.0,"OUT"); cv.cells[-1].clock = CZ.Z2
        
        for x1,y1,x2,y2 in [(0,G*2,G*2,G*4),(0,G*4,G*2,G*4),(0,G*6,G*2,G*4),
                              (G*2,G*4,G*4,G*4),(G*4,G*4,G*6,G*4)]:
            cv._wid+=1; cv.wires.append((float(x1),float(y1),float(x2),float(y2)))
        cv.labels=[(G*7+10,G*3+10,"Majority Gate (Walus et al.)")]
        self._il.setText(f"Cells: {len(cv.cells)}")

    def _new(self):
        r=QMessageBox.question(self,"New","回路をクリアしますか?",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
        if r!=QMessageBox.StandardButton.Yes: return
        cv=self.cv; cv.cells.clear(); cv.wires.clear(); cv.labels.clear()
        cv._cid=cv._wid=0; cv.sel.clear(); self.pr.set_cell(None)
        self._il.setText("Cells: 0"); cv.update()

    def _open(self):
        path,_=QFileDialog.getOpenFileName(self,"Open","","QCA (*.qcapy);;JSON (*.json);;All (*)")
        if not path: return
        try:
            with open(path,"r",encoding="utf-8") as f: d=json.load(f)
            cv=self.cv; cv.cells.clear(); cv.wires.clear(); cv.labels.clear(); cv._cid=0
            for cd in d.get("cells",[]):
                cv._cid=max(cv._cid,cd["id"])
                cv.cells.append(Cell(cd["id"],float(cd["x"]),float(cd["y"]),
                    CT(cd.get("type","normal")),float(cd.get("pol",0.0)),
                    cd.get("label",""),CZ(cd.get("clock",0)),float(cd.get("rotate",0.0))))
            cv._wid=0
            for wd in d.get("wires",[]):
                cv._wid+=1; cv.wires.append((float(wd["x1"]),float(wd["y1"]),
                                              float(wd["x2"]),float(wd["y2"])))
            cv.labels=[(float(l["x"]),float(l["y"]),l["text"]) for l in d.get("labels",[])]
            cv.fit(); self._il.setText(f"Cells: {len(cv.cells)}")
            self.sb.showMessage(f"読み込み: {path}")
        except Exception as ex: QMessageBox.critical(self,"Error",str(ex))

    def _save(self):
        path,_=QFileDialog.getSaveFileName(self,"Save","circuit.qcapy","QCA (*.qcapy);;JSON (*.json)")
        if not path: return
        cv=self.cv
        d={"version":"5.0",
           "cells":[{"id":c.id,"x":c.x,"y":c.y,"type":c.ct.value,
                     "pol":c.pol,"label":c.label,"clock":c.clock.value,
                     "rotate":getattr(c,"rotate",0.0)} for c in cv.cells],
           "wires":[{"x1":w[0],"y1":w[1],"x2":w[2],"y2":w[3]} for w in cv.wires],
           "labels":[{"x":l[0],"y":l[1],"text":l[2]} for l in cv.labels]}
        with open(path,"w",encoding="utf-8") as f: json.dump(d,f,ensure_ascii=False,indent=2)
        self.sb.showMessage(f"保存: {path}")

    def closeEvent(self,e): e.accept()

# ============================================================
def main():
    app=QApplication(sys.argv)
    app.setStyle("Fusion")
    pal=QPalette()
    pal.setColor(QPalette.ColorRole.Window,          QColor("#f0f0f0"))
    pal.setColor(QPalette.ColorRole.WindowText,      QColor("#222222"))
    pal.setColor(QPalette.ColorRole.Base,            QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Text,            QColor("#222222"))
    pal.setColor(QPalette.ColorRole.Button,          QColor("#f5f5f5"))
    pal.setColor(QPalette.ColorRole.ButtonText,      QColor("#222222"))
    pal.setColor(QPalette.ColorRole.Highlight,       QColor("#00aa77"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal)
    win=MainWindow(); win.show()
    sys.exit(app.exec())

if __name__=="__main__":
    main()