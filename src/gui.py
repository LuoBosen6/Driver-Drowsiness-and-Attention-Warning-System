"""
GUI 监测面板 (MonitoringWindow)
基于 PySide6 的实时监测界面 —— 重新设计版本（Precision Instrument Console）

设计语言（见 gui_redesign/DESIGN_HANDOFF.md）：
- 浅色技术画布 + 深色取景窗内嵌 + 钴蓝主色 + 等宽指标读数
- 顶栏：系统标题 + 状态药丸 + 运行时钟
- 左侧导航轨：实时监测 / 专家评审 两个清晰分区
- 实时监测：左侧取景窗 + 右侧当前状态卡 + 手动/自动/切换控制按钮
- 专家评审：5×4 缩略图网格(真实截图) + 逐帧判定 + 自动统分 + 导出

本文件与 detect.py 的集成契约（务必保留）：
MonitoringWindow(cfg) / show() / update_display(...) / set_fps() /
update_status_bar() / get_review_mode_type() / should_capture_auto(now) /
render_detections(frame,result,state) / _do_capture_frame(frame) /
mark_captured() / needs_manual_capture() / is_review_scoring / is_paused /
is_review_mode / requested_camera_id / cam_cfg / _current_device_id /
_get_camera_name(cap,dev_id) / review_auto_interval / close() / destroyed
模型热切换（2026-09-12 新增）：requested_models=(a|None,b|None) 轮询消费 /
set_detection_running(running) / set_active_models(a,b) —— 开始与暂停合并为
单按钮，切换模型后必须重新点击「开始检测」
"""

import os
import cv2
import time
import json
import glob
import logging
import platform
import numpy as np
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

# 项目根目录锚定（保证从任意工作目录运行都能定位模型/输出/音频）
try:
    from src.platform_utils import get_project_root
    _PROJECT_ROOT = get_project_root()
except ImportError:
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_project_path(p: str) -> str:
    """把相对路径锚定到项目根目录；绝对路径原样返回。"""
    if os.path.isabs(p):
        return p
    return str(_PROJECT_ROOT / p)

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QScrollArea, QGridLayout,
    QProgressBar, QMessageBox, QSizePolicy, QSpacerItem, QStackedWidget,
    QGraphicsDropShadowEffect, QDialog,
    QComboBox, QDialogButtonBox,
)
from PySide6.QtCore import Qt, QTimer as _QTimer, Signal, QRect, QPointF
from PySide6.QtGui import (
    QImage, QPixmap, QAction, QKeySequence, QShortcut,
    QPainter, QPen, QColor, QLinearGradient, QBrush,
)

# ============================================================
# 设计令牌（Design Tokens）
# ============================================================
C = {
    'bg':        '#E9EDF2',
    'surface':   '#FFFFFF',
    'surface2':  '#F3F6FA',
    'ink':       '#0E1726',
    'ink2':      '#475569',
    'ink3':      '#8595A8',
    'line':      '#D7DEE8',
    'primary':   '#2D5BD7',
    'primary600':'#234BB8',
    'primarySoft':'#E7EEFB',
    'ok':        '#15A34A',
    'warn':      '#E08A00',
    'danger':    '#DB2B2B',
    'critical':  '#B01616',
    'vp':        '#0A0F18',
    'vpLine':    '#1B2740',
    'vpShadow':  'rgba(10, 15, 24, 0.45)',
    'vpCorner':  '#3B5998',
}

QSS = f"""
QMainWindow {{ background-color: {C['bg']}; color: {C['ink']}; }}
* {{ font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif; }}

QFrame#appbar, QFrame#rail, QFrame#card, QFrame#toolbar, QFrame#reviewHead {{
    background-color: {C['surface']};
}}
QFrame#appbar {{ border-bottom: 1px solid {C['line']}; }}
QFrame#rail {{ border-right: 1px solid {C['line']}; background-color: {C['surface']}; }}

QLabel {{ color: {C['ink']}; font-size: 13px; }}
.mono {{ font-family: "Consolas", "JetBrains Mono", "Roboto Mono", ui-monospace, monospace; }}

QFrame#card {{ border: 1px solid {C['line']}; border-radius: 12px; }}
QLabel.cardTtl {{ font-size: 13px; font-weight: 700; color: {C['ink2']}; }}
QLabel.cardEn {{ font-size: 10px; font-weight: 700; letter-spacing: 1px; color: {C['ink3']}; }}

/* 按钮 */
QPushButton {{ background-color: {C['primary']}; color: #fff; border: none; border-radius: 8px;
    padding: 7px 14px; font-size: 13px; font-weight: 600; }}
QPushButton:hover {{ background-color: {C['primary600']}; }}
QPushButton:disabled {{ background-color: #C2CAD6; color: #fff; }}
QPushButton.ghost {{ background-color: {C['surface2']}; color: {C['ink2']}; border: 1px solid {C['line']}; }}
QPushButton.ghost:hover {{ background-color: #E6ECF4; color: {C['ink']}; }}
QPushButton.ok {{ background-color: {C['ok']}; }}
QPushButton.ok:hover {{ background-color: #128A3E; }}
QPushButton.danger {{ background-color: {C['danger']}; }}
QPushButton.danger:hover {{ background-color: #B91E1E; }}

/* 取景窗 */
QFrame#viewport {{ background-color: {C['vp']}; border: 1px solid {C['vpLine']}; border-radius: 12px; }}
QLabel#recLabel {{ color: #FF5B5B; font-size: 12px; font-weight: 700; font-family: "Consolas", monospace; }}
QLabel#ovLabel {{ color: #9FB3D1; font-size: 11px; font-weight: 600; font-family: "Consolas", monospace;
    background-color: rgba(10,15,24,0.55); padding: 2px 6px; border-radius: 6px; }}

/* 导航轨 */
QPushButton#navBtn {{ background-color: transparent; color: {C['ink3']}; border: none;
    border-left: 3px solid transparent; border-radius: 0; padding: 10px 0; font-size: 12px; font-weight: 600; }}
QPushButton#navBtn:hover {{ background-color: {C['surface2']}; color: {C['ink']}; }}
QPushButton#navBtn.active {{ background-color: {C['primarySoft']}; color: {C['primary']}; border-left: 3px solid {C['primary']}; }}

/* 状态药丸 */
QLabel.pill {{ font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px; }}
QLabel.statusPill {{ font-size: 12px; font-weight: 700; padding: 4px 12px; border-radius: 999px;
    background-color: {C['ok']}; color: #fff; }}

QProgressBar {{ background-color: {C['surface2']}; border: 1px solid {C['line']}; border-radius: 6px;
    text-align: center; color: {C['ink2']}; font-size: 11px; }}
QProgressBar::chunk {{ background-color: {C['primary']}; border-radius: 5px; }}

QScrollArea {{ border: none; background-color: transparent; }}
"""

STATE_COLORS = {
    'NORMAL':   C['ok'],
    'WARNING':  C['warn'],
    'DANGER':   C['danger'],
    'CRITICAL': C['critical'],
}
STATE_LABELS = {
    'NORMAL':   '正常',
    'WARNING':  '疲劳预警',
    'DANGER':   '中度危险',
    'CRITICAL': '重度危险',
}


# ============================================================
# 可点击标签
# ============================================================

class ClickableLabel(QLabel):
    """支持鼠标点击的 QLabel，发射 clicked 信号"""
    clicked = Signal()

    def __init__(self, text: str = '', parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


# ============================================================
# 取景窗（深色 16:9 + 四角刻线 + 叠加标签）
# ============================================================

class VideoView(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('viewport')
        self.video_label = QLabel(self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setScaledContents(True)
        self.setMinimumSize(640, 360)

        # 外部投影阴影
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(10, 15, 24, 100))
        self.setGraphicsEffect(shadow)

        self.rec = QLabel('● REC', self)
        self.rec.setObjectName('recLabel')
        self.mode = QLabel('MODE: 实时监测', self)
        self.mode.setObjectName('ovLabel')
        self._pix = None

    def set_pixmap(self, pix: QPixmap):
        self._pix = pix
        self._fit()

    def _fit(self):
        if self._pix is not None:
            self.video_label.setPixmap(
                self._pix.scaled(self.video_label.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self.video_label.setGeometry(0, 0, self.width(), self.height())
        self.rec.move(14, 12)
        self.mode.move(14, self.height() - self.mode.height() - 14)
        self._fit()
        super().resizeEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        # 内阴影 (inset shadow) — 顶部和底部渐变暗边
        inner_top = QLinearGradient(0, 0, 0, 40)
        inner_top.setColorAt(0.0, QColor(0, 0, 0, 70))
        inner_top.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(QRect(0, 0, w, 40), QBrush(inner_top))

        inner_bot = QLinearGradient(0, h - 50, 0, h)
        inner_bot.setColorAt(0.0, QColor(0, 0, 0, 0))
        inner_bot.setColorAt(1.0, QColor(0, 0, 0, 60))
        p.fillRect(QRect(0, h - 50, w, 50), QBrush(inner_bot))

        # 左侧内阴影
        inner_left = QLinearGradient(0, 0, 30, 0)
        inner_left.setColorAt(0.0, QColor(0, 0, 0, 50))
        inner_left.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(QRect(0, 0, 30, h), QBrush(inner_left))

        # 右侧内阴影
        inner_right = QLinearGradient(w - 30, 0, w, 0)
        inner_right.setColorAt(0.0, QColor(0, 0, 0, 0))
        inner_right.setColorAt(1.0, QColor(0, 0, 0, 50))
        p.fillRect(QRect(w - 30, 0, 30, h), QBrush(inner_right))

        # 四角刻线 — 更粗更有质感
        c = QColor(C['vpCorner'])
        c.setAlpha(160)
        p.setPen(QPen(c, 2.5))
        s, m = 28, 14
        for (x, y, dx, dy) in [
            (m, m, 1, 1),
            (w - m - s, m, -1, 1),
            (m, h - m - s, 1, -1),
            (w - m - s, h - m - s, -1, -1),
        ]:
            p.drawLine(x, y, x + dx * s, y)
            p.drawLine(x, y, x, y + dy * s)

        # 四角小圆点装饰
        p.setPen(Qt.NoPen)
        c.setAlpha(200)
        p.setBrush(c)
        dot_r = 3
        for (cx_, cy_) in [
            (m, m), (w - m, m),
            (m, h - m), (w - m, h - m),
        ]:
            p.drawEllipse(QPointF(cx_, cy_), dot_r, dot_r)
        p.end()


# ============================================================
# 评审缩略图控件
# ============================================================

class ReviewThumbnailWidget(QFrame):
    """单张评审缩略图：真实截图 + 底部半透明帧号叠加"""

    clicked = Signal(int)
    double_clicked = Signal(int)

    def __init__(self, frame: np.ndarray, index: int,
                 thumb_size=(160, 120), parent=None):
        super().__init__(parent)
        self._index = index
        self._status = None
        self._active = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._img_container = QFrame()
        self._img_container.setFixedSize(*thumb_size)
        self._img_container.setStyleSheet("background: transparent; border: none;")

        self._thumb_label = QLabel(self._img_container)
        self._thumb_label.setFixedSize(*thumb_size)
        self._thumb_label.setAlignment(Qt.AlignCenter)
        self._thumb_label.setScaledContents(True)
        self._thumb_label.setStyleSheet("background: transparent;")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        pix = QPixmap.fromImage(QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888))
        self._thumb_label.setPixmap(pix.scaled(*thumb_size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation))

        # 右上角判定标记
        self._badge = QLabel("", self._img_container)
        self._badge.setAlignment(Qt.AlignCenter)
        self._badge.setStyleSheet(
            "font-size: 12px; font-weight: 900; padding: 1px 6px; "
            "border-radius: 4px; font-family: 'Microsoft YaHei', sans-serif;")

        # 帧号悬浮在右下角（半透明蒙层）
        self._frame_num = QLabel(f"#{index + 1:02d}", self._img_container)
        self._frame_num.setAlignment(Qt.AlignRight | Qt.AlignBottom)
        self._frame_num.setStyleSheet(
            "font-size: 10px; color: #9FB3D1; background-color: rgba(10,15,24,0.6); "
            "padding: 1px 6px; border-radius: 4px; font-family: 'Consolas', monospace;")
        self._frame_num.adjustSize()

        layout.addWidget(self._img_container)
        self.setCursor(Qt.PointingHandCursor)
        self._apply_style()

    def _apply_style(self):
        if self._status is True:
            border, bg = C['ok'], C['ok']
            badge_text, badge_bg = "正确", C['ok']
            badge_color = "#fff"
        elif self._status is False:
            border, bg = C['danger'], C['danger']
            badge_text, badge_bg = "错误", C['danger']
            badge_color = "#fff"
        else:
            border, bg = C['ink3'], 'transparent'
            badge_text, badge_bg = "", "transparent"
            badge_color = "transparent"

        bw = "3px" if self._active else "2px"
        if self._active:
            border = C['primary']
        self.setStyleSheet(f"""
            ReviewThumbnailWidget {{ background-color: {C['vp']};
                border: {bw} solid {border}; border-radius: 8px; }}
            ReviewThumbnailWidget:hover {{ border: 2px solid {C['primary']}; }}
        """)
        self._frame_num.setText(f"#{self._index + 1:02d}")

        if badge_text:
            self._badge.setText(badge_text)
            self._badge.setStyleSheet(
                f"font-size: 14px; font-weight: 900; padding: 2px 8px; "
                f"border-radius: 6px; font-family: 'Microsoft YaHei', sans-serif; "
                f"background: {badge_bg}; color: {badge_color};")
            self._badge.setVisible(True)
        else:
            self._badge.setText("")
            self._badge.setVisible(False)

        # 将 badge 放在右上角
        tw = self._img_container.width()
        self._badge.adjustSize()
        bw_ = self._badge.width()
        self._badge.move(tw - bw_ - 4, 4)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        tw = self._img_container.width()
        self._badge.adjustSize()
        bw_ = self._badge.width()
        self._badge.move(tw - bw_ - 4, 4)
        th = self._img_container.height()
        self._frame_num.adjustSize()
        self._frame_num.move(tw - self._frame_num.width() - 4, th - self._frame_num.height() - 4)

    def set_status(self, status):
        self._status = status
        self._apply_style()

    def set_active(self, active: bool):
        self._active = active
        self._apply_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self._index)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self._index)
        super().mouseDoubleClickEvent(event)


# ============================================================
# 监测主窗口
# ============================================================

class MonitoringWindow(QMainWindow):

    def __init__(self, config: dict):
        super().__init__()
        self.cfg = config
        self.gui_cfg = config.get('gui', {})
        self.review_cfg = config.get('review', {})
        self.cam_cfg = config.get('camera', {})

        # 状态数据
        self._detection_result = None
        self._driver_state = 'NORMAL'
        self._perclos = 0.0
        self._blink_rate = 0.0
        self._anomaly_score = 0.0
        self._behavior_str = ''
        self._attention_active = False
        self._baseline_calibrated = False
        self._inference_ms = 0.0
        self._fps = 0.0
        self._scene_type = 'normal'
        self._device_type = 'CPU'
        self._fps = 0.0

        # 评审状态机
        self._review_mode = False
        self._review_mode_auto = True
        self._review_frames = []
        self._review_decisions = []
        self._review_index = 0
        self._review_collected = False
        self._capture_session_active = False
        self._last_capture_time = 0.0
        self._pending_manual_capture = False
        self._review_dir = ''

        self._paused = False
        self._muted = False
        self._current_view = 'live'

        # 开始检测请求（由 run.py 桥接层轮询消费）
        self.start_requested = False

        # 模型热切换：requested_models = (a_path|None, b_path|None)，由桥接层消费
        # None 路径 = 该模型不启用；_det_running 由桥接层经 set_detection_running 同步
        self.requested_models = None
        self._det_running = False
        _m = config.get("models", {})
        self._cur_a_path = _resolve_project_path(_m.get("model_a", {}).get("path", ""))
        self._cur_b_path = _resolve_project_path(_m.get("model_b", {}).get("path", ""))
        self._model_a_enabled = True
        self._model_b_enabled = Path(self._cur_b_path).exists()

        self.requested_camera_id = None
        self._available_cameras = []
        self._current_camera_index = 0
        self._current_device_id = self.cam_cfg.get('device_id', 0)

        # 重新校准请求（2026-09-18 新增）：置 True 由桥接层消费，
        # 复位基线状态后重新走「开始检测」的采集流程
        self.requested_recalibration = False

        # 评审 UI 组件（延迟创建）
        self._review_thumbnail_widgets = []
        self._review_thumbnail_grid = None
        self._review_thumbnail_container = None
        self._review_stat_frames = []  # 持有统计卡片 QFrame 引用，防止 GC

        self._init_ui()
        self._init_review_page_widgets()
        self._init_shortcuts()
        self._init_menu()
        self._scan_cameras()

        # 时钟
        self._clock_timer = _QTimer(self)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start(1000)
        self._tick_clock()

    # ============================================================
    # UI 初始化
    # ============================================================

    def _init_ui(self):
        self.setWindowTitle("驾驶员疲劳检测系统")
        self.resize(1400, 880)
        self.setMinimumSize(800, 500)
        self.setStyleSheet(QSS)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- 顶栏（全宽） ----
        appbar = QFrame(objectName="appbar")
        ab = QHBoxLayout(appbar)
        ab.setContentsMargins(16, 10, 16, 10)
        title = QLabel("驾驶员疲劳驾驶检测系统")
        title.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {C['ink']};")
        sub = QLabel("DRIVER FATIGUE DRIVING DETECTION")
        sub.setStyleSheet(f"font-size: 10px; letter-spacing: 1px; color: {C['ink3']}; font-family: 'Consolas', monospace;")
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title_box.addWidget(title)
        title_box.addWidget(sub)
        ab.addLayout(title_box)
        ab.addStretch()

        self.statusPill = QLabel("系统就绪")
        self.statusPill.setObjectName("statusPill")
        ab.addWidget(self.statusPill)
        ab.addSpacing(12)
        self.clockLabel = QLabel("00:00:00")
        self.clockLabel.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {C['ink']}; font-family: 'Consolas', monospace;")
        ab.addWidget(self.clockLabel)
        root.addWidget(appbar)

        # ---- 主体：左侧导航轨 + 右侧堆叠内容 ----
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        root.addLayout(body, stretch=1)

        # 左侧导航轨
        rail = QFrame(objectName="rail")
        rail.setFixedWidth(140)
        rail.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        rv = QVBoxLayout(rail)
        rv.setContentsMargins(0, 0, 0, 16)
        rv.setSpacing(4)
        rv.setAlignment(Qt.AlignTop)

        brand = QLabel("◉")
        brand.setStyleSheet(f"color: {C['primary']}; font-size: 26px; font-weight: 800; padding: 14px 0 6px;")
        brand.setAlignment(Qt.AlignCenter)
        rv.addWidget(brand)

        self.navLive = QPushButton("实时监测")
        self.navLive.setObjectName("navBtn")
        self.navLive.setCheckable(False)
        self.navLive.clicked.connect(lambda: self._show_view('live'))
        rv.addWidget(self.navLive)

        self.navReview = QPushButton("专家评审")
        self.navReview.setObjectName("navBtn")
        self.navReview.clicked.connect(lambda: self._show_view('review'))
        rv.addWidget(self.navReview)

        self.navBadge = QLabel("0/20")
        self.navBadge.setAlignment(Qt.AlignCenter)
        self.navBadge.setStyleSheet(f"font-size: 10px; font-weight: 700; color: #fff; background: {C['ink3']}; "
                                    f"border-radius: 999px; padding: 1px 0; margin: 0 48px;")
        rv.addWidget(self.navBadge)

        rv.addStretch()

        body.addWidget(rail)

        # 右侧堆叠主区
        self.stack = QStackedWidget()
        self.stack.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.stack, stretch=1)

        self._init_live_page()
        self._init_review_page()

        self._show_view('live')

    # ---- 实时监控页 ----
    def _init_live_page(self):
        page = QWidget()
        self.stack.addWidget(page)
        outer = QHBoxLayout(page)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        # ---- 左侧：取景窗 ----
        left = QVBoxLayout()
        left.setSpacing(0)
        self.video_view = VideoView()
        self.video_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left.addWidget(self.video_view)
        outer.addLayout(left, stretch=1)

        # ---- 右侧：状态 + 控制 ----
        right_panel = QFrame()
        right_panel.setFixedWidth(160)
        right_panel.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        right_panel.setStyleSheet("background: transparent; border: none;")
        right = QVBoxLayout(right_panel)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(14)
        right.setAlignment(Qt.AlignTop)

        # 当前状态卡片
        status_card = QFrame(objectName="card")
        scl = QVBoxLayout(status_card)
        scl.setContentsMargins(16, 14, 16, 14)
        scl.setSpacing(12)
        ttl = QLabel("当前状态")
        ttl.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {C['ink']};")
        scl.addWidget(ttl)

        self._status_rows = {}
        rows = [
            ('fatigue', '疲劳检测', '正常'),
            ('infer', '推理时延', '0.0 ms'),
            ('fps', '实时帧率', '--'),
            ('capture', '已经截图', '0/20 张'),
            ('perclos', 'PERCLOS', '0.000'),
            ('blink', '眨眼率', '测量中'),
            ('model_a', '模型A', '未启用'),
            ('model_b', '模型B', '未启用'),
        ]
        for key, name, default in rows:
            row = QHBoxLayout()
            row.setSpacing(8)
            nl = QLabel(name)
            nl.setStyleSheet(f"font-size: 13px; color: {C['ink2']};")
            vl = QLabel(default)
            vl.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {C['ink']}; font-family: 'Consolas', monospace;")
            row.addWidget(nl)
            row.addStretch()
            row.addWidget(vl)
            scl.addLayout(row)
            self._status_rows[key] = vl
        # 模型A/B 行：填当前选择（悬停显示完整路径）。
        # config 指向的根目录文件是库文件副本，按内容（MD5）反查真实库路径，
        # 避免行里显示别名文件名误导选型对比。
        for key, cur, enabled, lib in (('model_a', self._cur_a_path, self._model_a_enabled, "Model_A"),
                                       ('model_b', self._cur_b_path, self._model_b_enabled, "Model_B")):
            real = self._resolve_library_model(cur, lib) if enabled else None
            if real:
                if key == 'model_a':
                    self._cur_a_path = real
                else:
                    self._cur_b_path = real
                cur = real
            w = self._status_rows[key]
            w.setText(self._short_model_name(cur, enabled))
            w.setToolTip(str(cur) if enabled else "未启用")
        right.addWidget(status_card)

        # 控制按钮卡片
        btn_card = QFrame(objectName="card")
        bcl = QVBoxLayout(btn_card)
        bcl.setContentsMargins(16, 14, 16, 14)
        bcl.setSpacing(10)

        self.startBtn = QPushButton("开始检测")
        self._style_ghost(self.startBtn)
        self.startBtn.clicked.connect(self._on_start_btn)
        bcl.addWidget(self.startBtn)

        self.snapBtn = QPushButton("手动截图")
        self._style_ghost(self.snapBtn)
        self.snapBtn.clicked.connect(self._request_manual_capture)
        bcl.addWidget(self.snapBtn)

        self.autoBtn = QPushButton("自动截图")
        self._style_ghost(self.autoBtn)
        self.autoBtn.clicked.connect(self._toggle_auto_capture)
        bcl.addWidget(self.autoBtn)

        # 模型热切换（开始/暂停合并进开始按钮）
        self.modelBtn = QPushButton("选择模型")
        self._style_ghost(self.modelBtn)
        self.modelBtn.clicked.connect(self._open_model_dialog)
        bcl.addWidget(self.modelBtn)

        self.cameraBtn = QPushButton("切换摄像头")
        self._style_ghost(self.cameraBtn)
        self.cameraBtn.clicked.connect(self._switch_camera)
        bcl.addWidget(self.cameraBtn)

        # 重新采集个性化基线（换驾驶员/换模型后使用；旧基线在新采集成功前仍保留在磁盘）
        self.recalBtn = QPushButton("重新校准")
        self._style_ghost(self.recalBtn)
        self.recalBtn.clicked.connect(self._request_recalibration)
        bcl.addWidget(self.recalBtn)

        self.muteBtn = QPushButton("🔊 静音 (M)")
        self._style_ghost(self.muteBtn)
        self.muteBtn.clicked.connect(self._toggle_mute)
        bcl.addWidget(self.muteBtn)

        self.snapClear = QPushButton("清空截图")
        self.snapClear.setStyleSheet(f"background: transparent; color: {C['ink3']}; border: none; "
                                     f"padding: 4px 0; font-size: 12px; text-align: left;")
        self.snapClear.clicked.connect(self._clear_capture)
        bcl.addWidget(self.snapClear)

        right.addWidget(btn_card)
        right.addStretch()
        outer.addWidget(right_panel)

    def _style_ghost(self, btn):
        btn.setStyleSheet(f"background: {C['surface2']}; color: {C['ink2']}; "
                          f"border: 1px solid {C['line']}; border-radius: 8px; padding: 7px 14px; font-size: 13px;")

    # ---- 专家评审页 ----
    def _init_review_page(self):
        page = QWidget()
        self.stack.addWidget(page)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(14)

        # ====== 顶部：图例 + 超大得分显示 ======
        head = QFrame(objectName="reviewHead")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(16)

        # 图例
        legend = QHBoxLayout()
        legend.setSpacing(14)
        for txt, col in [("待定", C['ink3']), ("正确", C['ok']), ("错误", C['danger'])]:
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {col}; font-size: 14px;")
            lab = QLabel(txt)
            lab.setStyleSheet(f"color: {C['ink2']}; font-size: 12px;")
            legend.addWidget(dot)
            legend.addWidget(lab)
        hl.addLayout(legend)
        hl.addStretch()

        # 超大得分药丸（主视觉焦点）
        score_wrap = QFrame()
        score_wrap.setStyleSheet(f"background: {C['surface2']}; border: 2px solid {C['line']}; border-radius: 16px;")
        swl = QVBoxLayout(score_wrap)
        swl.setContentsMargins(24, 12, 24, 12)
        swl.setSpacing(2)
        score_title = QLabel("评审得分")
        score_title.setStyleSheet(f"font-size: 11px; color: {C['ink3']}; font-weight: 600; font-family: 'Consolas', monospace;")
        score_title.setAlignment(Qt.AlignCenter)
        swl.addWidget(score_title)
        self.rvScorePill = QLabel("0.00 / 35.00")
        self.rvScorePill.setStyleSheet(
            f"font-size: 32px; font-weight: 900; color: {C['primary']}; "
            f"padding: 0px; font-family: 'Consolas', monospace;")
        self.rvScorePill.setAlignment(Qt.AlignCenter)
        swl.addWidget(self.rvScorePill)
        hl.addWidget(score_wrap)
        outer.addWidget(head)

        # 进度条（加高加粗）
        self.rvProgress = QProgressBar()
        self.rvProgress.setRange(0, 20)
        self.rvProgress.setValue(0)
        self.rvProgress.setFormat("%v / 20 已判")
        self.rvProgress.setMinimumHeight(14)
        self.rvProgress.setStyleSheet(
            f"QProgressBar {{ background-color: {C['surface2']}; border: 1px solid {C['line']}; "
            f"border-radius: 7px; text-align: center; color: {C['ink2']}; font-size: 12px; font-weight: 600; "
            f"min-height: 14px; }}"
            f"QProgressBar::chunk {{ background-color: {C['primary']}; border-radius: 6px; }}")
        outer.addWidget(self.rvProgress)

        # 主体：网格 + 统计
        body = QHBoxLayout()
        body.setSpacing(14)

        # 缩略图网格
        grid_card = QFrame(objectName="card")
        gcl = QVBoxLayout(grid_card)
        gcl.setContentsMargins(14, 14, 14, 14)
        gcl.setSpacing(8)
        self._review_hint_label = QLabel("请在「实时监控」中截图采集（最多 20 张），再进入本页打分。")
        gcl.addWidget(self._review_hint_label)
        self._review_hint_label.setStyleSheet(f"color: {C['ink3']}; font-size: 13px; padding: 8px 0;")
        self._review_grid_scroll = QScrollArea()
        self._review_grid_scroll.setWidgetResizable(True)
        self._review_thumbnail_container = QWidget()
        self._review_thumbnail_grid = QGridLayout(self._review_thumbnail_container)
        self._review_thumbnail_grid.setContentsMargins(4, 4, 4, 4)
        self._review_thumbnail_grid.setSpacing(10)
        self._review_grid_scroll.setWidget(self._review_thumbnail_container)
        gcl.addWidget(self._review_grid_scroll, stretch=1)
        body.addWidget(grid_card, stretch=4)

        # 统计 + 按钮（增强视觉权重）
        side = QVBoxLayout()
        side.setSpacing(12)

        # ---- 统计卡片：彩色大卡 ----
        stats = QFrame(objectName="card")
        sl = QVBoxLayout(stats)
        sl.setContentsMargins(16, 14, 16, 14)
        sl.setSpacing(6)
        stats_title = QLabel("判定统计")
        stats_title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {C['ink']};")
        sl.addWidget(stats_title)
        sl.addSpacing(4)

        # 正确帧 — 绿色背景大卡
        f_correct = self._review_stat_card("正确帧 ✓", '0', C['ok'], C['ok'] + '15')
        sl.addWidget(f_correct)
        self.rvCorrectCard = f_correct._value_label

        # 错误帧 — 红色背景大卡
        f_wrong = self._review_stat_card("错误帧 ✗", '0', C['danger'], C['danger'] + '15')
        sl.addWidget(f_wrong)
        self.rvWrongCard = f_wrong._value_label

        # 准确率 — 蓝色大卡
        f_acc = self._review_stat_card("准确率", '—', C['primary'], C['primarySoft'])
        sl.addWidget(f_acc)
        self.rvAccCard = f_acc._value_label
        side.addWidget(stats)

        btn_all = QPushButton("全部正确")
        btn_all.setObjectName("ok")
        btn_all.setStyleSheet(f"background: {C['ok']}; color:#fff; border:none; border-radius:8px; padding:10px; font-size:13px; font-weight:600;")
        btn_all.clicked.connect(self._reset_review_all_correct)
        side.addWidget(btn_all)
        btn_reset = QPushButton("重置待定")
        self._style_ghost(btn_reset)
        btn_reset.clicked.connect(self._reset_review_pending)
        side.addWidget(btn_reset)
        btn_export = QPushButton("导出评审报告")
        btn_export.clicked.connect(self._finish_review_scoring)
        side.addWidget(btn_export)
        btn_back = QPushButton("返回实时监控")
        self._style_ghost(btn_back)
        btn_back.clicked.connect(lambda: self._show_view('live'))
        side.addWidget(btn_back)
        side.addStretch()
        body.addLayout(side, stretch=1)

        outer.addLayout(body)

    def _kv_row(self, layout, name, val, color):
        f = QFrame()
        l = QHBoxLayout(f)
        l.setContentsMargins(0, 0, 0, 0)
        nm = QLabel(name)
        nm.setStyleSheet(f"font-size: 13px; color: {C['ink2']};")
        v = QLabel(val)
        v.setStyleSheet(f"font-size: 16px; font-weight: 800; color: {color}; font-family: 'Consolas', monospace;")
        l.addWidget(nm)
        l.addStretch()
        l.addWidget(v)
        layout.addWidget(f)
        return v

    def _review_stat_card(self, name: str, default_val: str, fg_color: str, bg_color: str) -> QFrame:
        """创建判定统计用的彩色大卡片，返回 QFrame。可通过 frame._value_label 访问数值 QLabel。"""
        f = QFrame()
        f.setStyleSheet(f"background: {bg_color}; border-radius: 10px;")
        fl = QVBoxLayout(f)
        fl.setContentsMargins(14, 10, 14, 10)
        fl.setSpacing(4)
        nm = QLabel(name)
        nm.setStyleSheet(f"font-size: 12px; color: {fg_color}; font-weight: 600;")
        fl.addWidget(nm)
        val = QLabel(default_val)
        val.setStyleSheet(
            f"font-size: 26px; font-weight: 900; color: {fg_color}; font-family: 'Consolas', monospace;")
        fl.addWidget(val)
        f._value_label = val  # 暴露内部 QLabel，供外部 setText
        self._review_stat_frames.append(f)  # 持有引用防止 GC
        return f

    def _init_review_page_widgets(self):
        """占位：评审页控件已在 _init_review_page 创建（保持与旧接口命名兼容）"""
        pass

    # ============================================================
    # 视图切换
    # ============================================================

    def _show_view(self, name):
        self._current_view = name
        if name == 'live':
            self.navLive.setProperty("class", "active")
            self.navLive.setStyleSheet("")
            self._apply_nav_active('live')
            # 离开评审：解冻检测、停止自动截帧（保留已截帧）
            if self._review_collected:
                self._review_collected = False
            self._stop_auto_capture(silent=True)
            self._review_mode = False
            self.stack.setCurrentIndex(0)
        else:
            self._apply_nav_active('review')
            self.stack.setCurrentIndex(1)
            if self._review_frames:
                self._enter_review_scoring()
            else:
                self._show_review_empty()

    def _apply_nav_active(self, name):
        for btn, key in [(self.navLive, 'live'), (self.navReview, 'review')]:
            if key == name:
                btn.setStyleSheet(f"background: {C['primarySoft']}; color: {C['primary']}; "
                                  f"border: none; border-left: 3px solid {C['primary']}; border-radius: 0; "
                                  f"padding: 10px 0; font-size: 12px; font-weight: 700;")
            else:
                btn.setStyleSheet(f"background: transparent; color: {C['ink3']}; border: none; "
                                  f"border-left: 3px solid transparent; border-radius: 0; padding: 10px 0; "
                                  f"font-size: 12px; font-weight: 600;")

    def _show_review_empty(self):
        self._review_hint_label.setVisible(True)
        self._review_grid_scroll.setVisible(False)
        self._review_decisions = []
        self._update_review_score_panel()

    # ============================================================
    # 窗口自适应
    # ============================================================

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._current_view == 'review' and self._review_collected:
            self._schedule_review_grid_rebuild()

    def _schedule_review_grid_rebuild(self):
        if hasattr(self, '_grid_rebuild_timer') and self._grid_rebuild_timer.isActive():
            return
        self._grid_rebuild_timer = _QTimer(self)
        self._grid_rebuild_timer.setSingleShot(True)
        self._grid_rebuild_timer.timeout.connect(self._do_review_rebuild)
        self._grid_rebuild_timer.start(120)

    def _do_review_rebuild(self):
        new_w = self._review_grid_scroll.viewport().width()
        last_w = getattr(self, '_last_review_panel_w', 0)
        if abs(new_w - last_w) < 12:
            return
        self._build_thumbnail_grid()

    # ============================================================
    # 菜单 / 快捷键
    # ============================================================

    def _init_menu(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")
        exit_action = QAction("退出", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        help_menu = menubar.addMenu("帮助")
        about_action = QAction("关于", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _init_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+J"), self, activated=self._toggle_auto_capture,
                  context=Qt.ApplicationShortcut)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self._reset_review_all_correct,
                  context=Qt.ApplicationShortcut)
        QShortcut(QKeySequence("Space"), self, activated=self._request_manual_capture,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("P"), self, activated=self._toggle_pause,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("M"), self, activated=self._toggle_mute,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("Q"), self, activated=self.close,
                  context=Qt.WidgetWithChildrenShortcut)
        # 评审判定
        QShortcut(QKeySequence("Y"), self, activated=self._review_key_correct,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("N"), self, activated=self._review_key_incorrect,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("Right"), self, activated=self._review_key_next,
                  context=Qt.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence("Left"), self, activated=self._review_key_prev,
                  context=Qt.WidgetWithChildrenShortcut)

    # ============================================================
    # 显示更新（detect.py 主循环调用）
    # ============================================================

    def update_display(self, frame: np.ndarray, detection_result, driver_state,
                       perclos: float = 0.0, blink_rate: float = 0.0,
                       blink_rate_valid: bool = False,
                       anomaly_score: float = 0.0, behavior_str: str = '',
                       attention_active: bool = False,
                       baseline_calibrated: bool = False,
                       inference_ms: float = 0.0, scene_type: str = 'normal',
                       device_type: str = 'CPU'):
        if frame is None:
            return
        # 评审打分中：冻结画面，不再更新取景窗
        if self._review_collected:
            return

        # 存储
        self._detection_result = detection_result
        self._driver_state = driver_state.name if hasattr(driver_state, 'name') else str(driver_state)
        self._perclos = perclos
        self._blink_rate = blink_rate
        self._blink_rate_valid = blink_rate_valid
        self._anomaly_score = anomaly_score
        self._behavior_str = behavior_str
        self._attention_active = attention_active
        self._baseline_calibrated = baseline_calibrated
        self._inference_ms = inference_ms
        self._scene_type = scene_type
        self._device_type = device_type

        # 仅在实时监控视图渲染取景窗（评审页覆盖在上层）
        if self._current_view == 'live':
            display_frame = self.render_detections(frame, detection_result, driver_state)
            # BGR888 直包免 cvtColor（实测省 ~2ms/帧，2026-09-18 优化）。
            # QImage 零拷贝包装 numpy 缓冲，QPixmap.fromImage 即深拷贝，安全。
            if not display_frame.flags['C_CONTIGUOUS']:
                display_frame = np.ascontiguousarray(display_frame)
            h, w, ch = display_frame.shape
            if hasattr(QImage, 'Format_BGR888'):
                img = QImage(display_frame.data, w, h, ch * w, QImage.Format_BGR888)
            else:  # 兜底：极老 Qt 无 BGR888 时回退 RGB 转换路径
                rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            pix = QPixmap.fromImage(img)
            self.video_view.set_pixmap(pix)
            self._update_tiles()
            self._update_metrics()

    def _update_tiles(self):
        state = self._driver_state
        label = STATE_LABELS.get(state, state)
        color = STATE_COLORS.get(state, C['ink'])
        fatigue_label = self._status_rows.get('fatigue')
        if fatigue_label is not None:
            # 等值守卫：setStyleSheet 不查等值，每帧重解析样式表会触发无谓重绘
            if fatigue_label.text() != label:
                fatigue_label.setText(label)
                fatigue_label.setStyleSheet(
                    f"font-size: 13px; font-weight: 700; color: {color}; font-family: 'Consolas', monospace;")

    def _update_metrics(self):
        perclos_label = self._status_rows.get('perclos')
        if perclos_label is not None:
            txt = f"{self._perclos:.3f}"
            if perclos_label.text() != txt:      # 等值守卫：避免无谓重绘
                perclos_label.setText(txt)
        # 眨眼率：满窗（blink_rate_window_sec，默认 60s）前显示"测量中"——
        # 未满窗时数值恒为 0，直接显示 0.0 会被误读为"驾驶员不眨眼"
        blink_label = self._status_rows.get('blink')
        if blink_label is not None:
            txt = f"{self._blink_rate:.1f} 次/分" if self._blink_rate_valid else "测量中"
            if blink_label.text() != txt:        # 等值守卫
                blink_label.setText(txt)
        infer_label = self._status_rows.get('infer')
        if infer_label is not None:
            txt = f"{self._inference_ms:.1f} ms"
            if infer_label.text() != txt:        # 等值守卫
                infer_label.setText(txt)
        fps_label = self._status_rows.get('fps')
        if fps_label is not None:
            txt = f"{self._fps:.1f} fps" if self._fps > 0 else "--"
            if fps_label.text() != txt:          # 等值守卫
                fps_label.setText(txt)

    def render_detections(self, frame: np.ndarray, detection_result, driver_state) -> np.ndarray:
        """在帧上叠加检测框和标签（detect.py 截帧时也调用）"""
        state_name = driver_state.name if hasattr(driver_state, 'name') else 'NORMAL'
        has_detections = detection_result is not None and len(detection_result.detections) > 0

        if not has_detections and state_name == 'NORMAL':
            return frame

        display = frame.copy()
        if state_name != 'NORMAL':
            border = {'WARNING': (224, 138, 0), 'DANGER': (219, 43, 43),
                      'CRITICAL': (176, 22, 22)}.get(state_name, (21, 163, 74))
            h, w = display.shape[:2]
            cv2.rectangle(display, (0, 0), (w - 1, h - 1), border, 6)

        for det in detection_result.detections:
            x1, y1, x2, y2 = det.bbox
            cls_name = det.class_name
            conf = det.confidence
            color = {
                'face': (45, 91, 215), 'eye_closed': (219, 43, 43),
                'eye_open': (21, 163, 74), 'mouth_open': (168, 85, 247),
                'person': (224, 200, 0), 'phone': (0, 165, 255),
                'cigarette': (0, 128, 255),
            }.get(cls_name, (128, 128, 128))
            label = f"{cls_name} {conf:.2f}"

            # INNO-3 几何判定着色（2026-10-19 用户两轮拍板，最终口径）：
            # 行为框（phone/cigarette）——VER 绿框；非 VER（REJ/PEN）一律灰框
            # 标 REJ，即「检测到但未确认使用」统一表态。原 REJ 条件（远且静）
            # 太窄 + 放置状态常低于检出阈值，导致灰框几乎不出现、消解无证据。
            # 嘴框（mouth_open）——PENDING（SHAPE_FAIL 显示态）静默，说话压制
            # 无需框体提示。仅显示层：verdict 数据照常传递，判定/统计不受影响
            verdict = getattr(det, 'verdict', '')
            if verdict == 'PENDING' and cls_name not in ('phone', 'cigarette'):
                continue
            if verdict:
                if verdict == 'VERIFIED':
                    color = (21, 163, 74)  # 绿色 —— 确认使用中
                    label += ' VER'
                else:
                    # REJECTED 与 PENDING 统一灰框 REJ：检测到但未确认使用
                    color = (110, 110, 110)
                    label += ' REJ'

            # 绘制 bbox 线框（verdict 着色后统一绘制，线框颜色与标签一致）
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)  # 2026-09-29 用户反馈：3→2 稍细，不糊内容
            (lw, lh), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            if y1 - lh - 4 >= 0:
                yl, yt = y1 - lh - 4, y1 - 4
            else:
                yl, yt = y1, y1 + lh + 2
            cv2.rectangle(display, (x1, yl), (x1 + lw + 4, yl + lh + 4), color, -1)
            cv2.putText(display, label, (x1 + 2, yt), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return display

    def set_fps(self, fps: float):
        """实时帧率（2026-09-30 复活：帧泵上线后需直观看端到端帧率）。

        桥接层每帧调用；数值由 _update_metrics 等值守卫写入状态卡 fps 行。
        """
        self._fps = float(fps)

    def update_status_bar(self, msg: str):
        """顶栏状态药丸（同时兼容旧接口名）"""
        self.statusPill.setText(msg.split('|')[0].strip() or "系统就绪")
        if '错误' in msg:
            col = C['danger']
        elif '评审' in msg or '基线' in msg:
            col = C['warn']
        elif '就绪' in msg or '监测' in msg or '正常' in msg:
            col = C['ok']
        else:
            col = C['primary']
        self.statusPill.setStyleSheet(f"font-size: 12px; font-weight: 700; padding: 4px 12px; "
                                      f"border-radius: 999px; background-color: {col}; color: #fff;")

    # ============================================================
    # 截图（手动 / 自动 / 清空）
    # ============================================================

    def _begin_capture_session(self):
        """开始一个新的截帧会话（仅首次清空并建立输出目录）"""
        if self._capture_session_active:
            return
        self._review_init_common()
        self._capture_session_active = True

    def _request_manual_capture(self):
        """手动截图：确保进入手动截帧模式并请求抓一帧（由 detect.py 主循环实际抓取）"""
        if self._review_collected:
            return
        if self._review_mode_auto:
            self._stop_auto_capture(silent=True)
        if not self._capture_session_active:
            self._begin_capture_session()
        self._review_mode = True
        self._review_mode_auto = False
        if len(self._review_frames) >= self.review_cfg.get('capture_count', 20):
            self.update_status_bar("已达 20 张上限，点击「清空」可重截")
            return
        self._pending_manual_capture = True
        self._update_review_count()

    def _toggle_auto_capture(self):
        """自动截图开关：每 3 秒抓一帧（真实摄像头），截满 20 张自动停止"""
        if self._review_collected:
            return
        if self._review_mode_auto and self._review_mode:
            self._stop_auto_capture()
            return
        if not self._capture_session_active:
            self._begin_capture_session()
        if len(self._review_frames) >= self.review_cfg.get('capture_count', 20):
            self.update_status_bar("已达 20 张上限，点击「清空」可重截")
            return
        self._review_mode = True
        self._review_mode_auto = True
        self._last_capture_time = time.time()
        self.autoBtn.setText("⏹ 停止自动")
        self.autoBtn.setStyleSheet(f"background: {C['danger']}; color:#fff; border:none; border-radius:8px; padding:7px 14px; font-size:13px; font-weight:600;")
        self.update_status_bar("自动截图中（每 3 秒）")
        self._update_review_count()

    def _stop_auto_capture(self, silent=False):
        self._review_mode_auto = False
        if not self._review_collected:
            self._review_mode = False
        self.autoBtn.setText("⏱ 自动截图")
        self._style_ghost(self.autoBtn)
        if not silent:
            self.update_status_bar("自动截图已停止")

    def _clear_capture(self):
        self._review_mode = False
        self._review_mode_auto = False
        self._review_collected = False
        self._capture_session_active = False
        self._review_frames.clear()
        self._review_decisions.clear()
        self._pending_manual_capture = False
        self._clear_thumbnail_grid()
        self.autoBtn.setText("⏱ 自动截图")
        self._style_ghost(self.autoBtn)
        self._review_hint_label.setVisible(True)
        self._review_grid_scroll.setVisible(False)
        self._update_review_count()
        self._update_review_score_panel()
        self.update_status_bar("已清空截图")

    def _review_init_common(self):
        self._review_mode = True
        self._review_collected = False
        self._review_frames.clear()
        self._review_decisions.clear()
        self._review_index = 0
        self._last_capture_time = time.time()
        self._pending_manual_capture = False
        self._clear_thumbnail_grid()
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = _resolve_project_path(self.review_cfg.get('output_dir', 'outputs/review'))
        review_dir = os.path.join(out_dir, timestamp)
        os.makedirs(review_dir, exist_ok=True)
        self._review_dir = review_dir

    def _do_capture_frame(self, frame: np.ndarray):
        max_count = self.review_cfg.get('capture_count', 20)
        if len(self._review_frames) >= max_count:
            return
        self._review_frames.append(frame.copy())
        self._update_review_count()
        if len(self._review_frames) >= max_count and self._review_mode_auto:
            self._stop_auto_capture(silent=True)
            self.update_status_bar("已自动截满 20 张")

    def _update_review_count(self):
        count = len(self._review_frames)
        max_count = self.review_cfg.get('capture_count', 20)
        capture_label = self._status_rows.get('capture')
        if capture_label is not None:
            capture_label.setText(f"{count}/{max_count} 张")
        at_cap = count >= max_count
        self.snapBtn.setEnabled(not at_cap)
        self.autoBtn.setEnabled(not at_cap)

    def is_capture_imminent(self, now: float) -> bool:
        """检查本帧是否即将截图（peek 不消耗标志，供推理前预判）"""
        review_type = self.get_review_mode_type()
        if review_type == 'auto':
            interval = self.review_cfg.get('auto_interval_sec', 3.0)
            return (now - self._last_capture_time) >= interval
        elif review_type == 'manual':
            return self._pending_manual_capture
        return False

    def get_review_mode_type(self) -> str:
        if not self._review_mode:
            return 'none'
        if self._review_collected:
            return 'scoring'
        return 'auto' if self._review_mode_auto else 'manual'

    def should_capture_auto(self, now: float) -> bool:
        if not self._review_mode or self._review_collected or not self._review_mode_auto:
            return False
        interval = self.review_cfg.get('auto_interval_sec', 3.0)
        return (now - self._last_capture_time) >= interval

    def mark_captured(self):
        self._last_capture_time = time.time()

    def needs_manual_capture(self) -> bool:
        if self._pending_manual_capture:
            self._pending_manual_capture = False
            return True
        return False

    def _write_review_frames_to_disk(self):
        for i, frame in enumerate(self._review_frames):
            try:
                # cv2.imwrite 在中文路径下静默失败，走 imencode（见 platform_utils.safe_imwrite）
                from src.platform_utils import safe_imwrite
                safe_imwrite(os.path.join(self._review_dir, f"frame_{i + 1:02d}.jpg"), frame)
            except Exception as e:
                logger.warning(f"截图写入失败: {e}")

    # ============================================================
    # 专家评审 —— 进入打分
    # ============================================================

    def _enter_review_scoring(self):
        if not self._review_frames:
            self._show_review_empty()
            return
        self._write_review_frames_to_disk()
        self._review_decisions = [None] * len(self._review_frames)
        self._review_index = 0
        self._review_collected = True
        self._review_hint_label.setVisible(False)
        self._review_grid_scroll.setVisible(True)
        self._build_thumbnail_grid()
        self._update_review_score_panel()
        self._update_review_nav_badge()
        self.update_status_bar("评审打分中")

    def _build_thumbnail_grid(self):
        self._clear_thumbnail_grid()
        n = len(self._review_frames)
        if n == 0:
            return

        viewport = self._review_grid_scroll.viewport()
        panel_w = max(viewport.width() - 16, 400)
        spacing = 10
        cols = 3
        w = (panel_w - (cols - 1) * spacing) // cols
        h = int(w * 0.75)
        rows = (n + cols - 1) // cols

        self._review_thumbnail_widgets = []
        for i, frame in enumerate(self._review_frames):
            tw_ = ReviewThumbnailWidget(frame, i, thumb_size=(w, h))
            tw_.clicked.connect(self._on_thumbnail_clicked)
            tw_.double_clicked.connect(self._on_thumbnail_double_clicked)
            self._review_thumbnail_widgets.append(tw_)
            self._review_thumbnail_grid.addWidget(tw_, i // cols, i % cols)

        if rows * (h + spacing + 4) < self._review_thumbnail_container.height():
            spacer = QSpacerItem(0, 0, QSizePolicy.Minimum, QSizePolicy.Expanding)
            self._review_thumbnail_grid.addItem(spacer, rows, 0, 1, cols)

        self._last_review_panel_w = panel_w
        self._update_all_thumbnail_styles()

    def _clear_thumbnail_grid(self):
        for tw in self._review_thumbnail_widgets:
            try:
                tw.clicked.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                tw.double_clicked.disconnect()
            except (TypeError, RuntimeError):
                pass
            tw.setParent(None)
            tw.deleteLater()
        self._review_thumbnail_widgets.clear()
        while self._review_thumbnail_grid.count():
            item = self._review_thumbnail_grid.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

    def _update_thumbnail_style(self, index: int):
        if 0 <= index < len(self._review_thumbnail_widgets):
            tw = self._review_thumbnail_widgets[index]
            tw.set_status(self._review_decisions[index])
            tw.set_active(index == self._review_index)

    def _update_all_thumbnail_styles(self):
        for i, tw in enumerate(self._review_thumbnail_widgets):
            if i < len(self._review_decisions):
                tw.set_status(self._review_decisions[i])
            tw.set_active(i == self._review_index)

    def _on_thumbnail_clicked(self, index: int):
        """点击缩略图：选中并循环判定（待定→正确→错误→待定）"""
        if not (0 <= index < len(self._review_frames)):
            return
        self._review_index = index
        current = self._review_decisions[index]
        if current is None:
            self._review_decisions[index] = True
        elif current is True:
            self._review_decisions[index] = False
        else:
            self._review_decisions[index] = None
        self._update_all_thumbnail_styles()
        self._update_review_score_panel()
        self._update_review_nav_badge()

    def _on_thumbnail_double_clicked(self, index: int):
        """双击缩略图：放大查看原图"""
        if not (0 <= index < len(self._review_frames)):
            return
        self._review_index = index
        self._update_all_thumbnail_styles()
        self._show_zoom_dialog(index)

    def _show_zoom_dialog(self, index: int):
        cur = [max(0, min(index, len(self._review_frames) - 1))]
        n = len(self._review_frames)

        dlg = QDialog(self)
        dlg.setWindowTitle("评审放大查看")
        dlg.setStyleSheet(f"background-color: {C['vp']};")
        dlg.setMinimumSize(640, 480)
        outer = QVBoxLayout(dlg)
        outer.setContentsMargins(8, 8, 8, 0)
        outer.setSpacing(6)

        img_frame = QFrame()
        img_frame.setStyleSheet("background: transparent; border: none;")
        img_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        outer.addWidget(img_frame, stretch=1)

        img_label = QLabel(img_frame)
        img_label.setAlignment(Qt.AlignCenter)
        img_label.setStyleSheet("background: transparent;")

        badge = QLabel(img_frame)
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(
            "font-size: 16px; font-weight: 900; padding: 4px 12px; "
            "border-radius: 6px; font-family: 'Microsoft YaHei', sans-serif;")

        frame_num = QLabel("", img_frame)
        frame_num.setStyleSheet(
            "font-size: 12px; color: #9FB3D1; background-color: rgba(10,15,24,0.6); "
            "padding: 2px 8px; border-radius: 4px; font-family: 'Consolas', monospace;")

        def _update_display():
            i = cur[0]
            frame = self._review_frames[i]
            dec = self._review_decisions[i] if i < len(self._review_decisions) else None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)
            h, w, ch = rgb.shape
            pix = QPixmap.fromImage(QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888))

            fw, fh = img_frame.width(), img_frame.height()
            if fw > 0 and fh > 0:
                scale = min((fw - 8) / w, (fh - 8) / h)
            else:
                scale = min(800 / w, 600 / h)
            disp_w, disp_h = int(w * scale), int(h * scale)
            img_label.setGeometry(0, 0, disp_w, disp_h)
            img_label.setPixmap(pix.scaled(disp_w, disp_h, Qt.KeepAspectRatio, Qt.SmoothTransformation))

            # 右上角判定标记
            if dec is True:
                badge.setText("正确")
                badge.setStyleSheet(
                    "font-size: 16px; font-weight: 900; padding: 4px 12px; "
                    f"border-radius: 6px; background: {C['ok']}; color: #fff; font-family: 'Microsoft YaHei', sans-serif;")
                badge.setVisible(True)
            elif dec is False:
                badge.setText("错误")
                badge.setStyleSheet(
                    "font-size: 16px; font-weight: 900; padding: 4px 12px; "
                    f"border-radius: 6px; background: {C['danger']}; color: #fff; font-family: 'Microsoft YaHei', sans-serif;")
                badge.setVisible(True)
            else:
                badge.setVisible(False)
            badge.adjustSize()
            badge.move(disp_w - badge.width() - 8, 8)

            # 右下角帧号
            frame_num.setText(f"#{i + 1:02d} / {n}")
            frame_num.adjustSize()
            frame_num.move(disp_w - frame_num.width() - 8, disp_h - frame_num.height() - 8)

            self._review_index = i
            self._update_all_thumbnail_styles()
            self._update_review_score_panel()

        def _judge(value):
            i = cur[0]
            if i < len(self._review_decisions):
                self._review_decisions[i] = value
            _update_display()
            if cur[0] < n - 1:

                def _adv():
                    cur[0] += 1
                    _update_display()

                _QTimer.singleShot(250, _adv)

        def _prev():
            if cur[0] > 0:
                cur[0] -= 1
                _update_display()

        def _next():
            if cur[0] < n - 1:
                cur[0] += 1
                _update_display()

        bar = QHBoxLayout()
        bar.setSpacing(8)

        btn_prev = QPushButton("◀ 上一张")
        btn_prev.setStyleSheet(f"background: {C['surface2']}; color: {C['ink2']}; border: 1px solid {C['line']}; "
                               f"border-radius: 6px; padding: 6px 12px; font-size: 12px;")
        btn_prev.clicked.connect(_prev)
        bar.addWidget(btn_prev)

        btn_next = QPushButton("下一张 ▶")
        btn_next.setStyleSheet(f"background: {C['surface2']}; color: {C['ink2']}; border: 1px solid {C['line']}; "
                               f"border-radius: 6px; padding: 6px 12px; font-size: 12px;")
        btn_next.clicked.connect(_next)
        bar.addWidget(btn_next)

        bar.addStretch()

        btn_correct = QPushButton("✓ 正确")
        btn_correct.setStyleSheet(f"background: {C['ok']}; color: #fff; border: none; "
                                  f"border-radius: 6px; padding: 6px 14px; font-size: 12px; font-weight: 600;")
        btn_correct.clicked.connect(lambda: _judge(True))
        bar.addWidget(btn_correct)

        btn_wrong = QPushButton("✗ 错误")
        btn_wrong.setStyleSheet(f"background: {C['danger']}; color: #fff; border: none; "
                                f"border-radius: 6px; padding: 6px 14px; font-size: 12px; font-weight: 600;")
        btn_wrong.clicked.connect(lambda: _judge(False))
        bar.addWidget(btn_wrong)

        outer.addLayout(bar)

        img_frame.resizeEvent = lambda e: _update_display()
        _update_display()
        dlg.exec()

    def _review_key_correct(self):
        if self._current_view == 'review' and self._review_collected:
            self._review_decisions[self._review_index] = True
            self._after_judge()

    def _review_key_incorrect(self):
        if self._current_view == 'review' and self._review_collected:
            self._review_decisions[self._review_index] = False
            self._after_judge()

    def _review_key_next(self):
        if self._current_view == 'review' and self._review_index < len(self._review_decisions) - 1:
            self._review_index += 1
            self._update_all_thumbnail_styles()

    def _review_key_prev(self):
        if self._current_view == 'review' and self._review_index > 0:
            self._review_index -= 1
            self._update_all_thumbnail_styles()

    def _after_judge(self):
        self._update_all_thumbnail_styles()
        self._update_review_score_panel()
        self._update_review_nav_badge()
        if self._review_index < len(self._review_decisions) - 1:
            self._review_index += 1
            self._update_all_thumbnail_styles()

    def _update_review_score_panel(self):
        total = len(self._review_decisions)
        decided = sum(1 for d in self._review_decisions if d is not None)
        correct = sum(1 for d in self._review_decisions if d is True)
        wrong = sum(1 for d in self._review_decisions if d is False)
        pending = total - decided
        per = self.review_cfg.get('per_image_score', 1.75)
        max_score = self.review_cfg.get('max_score', 35.0)
        score = min(correct * per, max_score)
        acc = f"{round(correct / decided * 100)}%" if decided else '—'

        # 更新彩色统计卡片
        self.rvCorrectCard.setText(str(correct))
        self.rvWrongCard.setText(str(wrong))
        self.rvAccCard.setText(acc)

        # 更新超大得分药丸（根据得分变色）
        score_ratio = score / max_score if max_score > 0 else 0
        if score_ratio >= 0.8:
            sc = C['ok']
        elif score_ratio >= 0.5:
            sc = C['warn']
        else:
            sc = C['danger']
        self.rvScorePill.setText(f"{score:.2f} / {max_score:.2f}")
        self.rvScorePill.setStyleSheet(
            f"font-size: 32px; font-weight: 900; color: {sc}; "
            f"padding: 0px; font-family: 'Consolas', monospace;")

        self.rvProgress.setMaximum(max(total, 1))
        self.rvProgress.setValue(decided)

    def _update_review_nav_badge(self):
        total = len(self._review_decisions)
        decided = sum(1 for d in self._review_decisions if d is not None)
        self.navBadge.setText(f"{decided}/{total}" if total else "0/20")
        self.navBadge.setStyleSheet(f"font-size: 10px; font-weight: 700; color: #fff; background: {C['primary']}; "
                                    f"border-radius: 999px; padding: 1px 0; margin: 0 24px;")

    # ============================================================
    # 评审导出 / 完成
    # ============================================================

    def _reset_review_all_correct(self):
        if not (self._current_view == 'review' and self._review_collected):
            return
        self._review_decisions = [True] * len(self._review_frames)
        self._update_all_thumbnail_styles()
        self._update_review_score_panel()
        self._update_review_nav_badge()

    def _reset_review_pending(self):
        if not (self._current_view == 'review' and self._review_collected):
            return
        self._review_decisions = [None] * len(self._review_frames)
        self._update_all_thumbnail_styles()
        self._update_review_score_panel()
        self._update_review_nav_badge()

    def _finish_review_scoring(self):
        """导出评审报告（JSON + TXT），然后复位并切回实时监控"""
        if not (self._current_view == 'review' and self._review_collected):
            return
        count = len(self._review_decisions)
        correct = sum(1 for d in self._review_decisions if d is True)
        per = self.review_cfg.get('per_image_score', 1.75)
        max_score = self.review_cfg.get('max_score', 35.0)
        score = min(correct * per, max_score)

        result_json = {
            'project': '驾驶员疲劳检测系统',
            'generated': datetime.now().isoformat(),
            'total_frames': count,
            'judged': count,
            'correct': correct,
            'wrong': count - correct,
            'score': score,
            'max_score': max_score,
            'per_image_score': per,
            'frames': [{'frame': i + 1,
                        'judgment': 'correct' if self._review_decisions[i] is True
                        else 'incorrect' if self._review_decisions[i] is False else 'pending'}
                       for i in range(count)],
        }
        json_path = _resolve_project_path(self.review_cfg.get('result_json', 'outputs/review_result.json'))
        report_path = _resolve_project_path(self.review_cfg.get('report_txt', 'outputs/review_report.txt'))
        saved = []
        try:
            os.makedirs(os.path.dirname(json_path), exist_ok=True)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(result_json, f, indent=2, ensure_ascii=False)
            saved.append(json_path)
        except Exception as e:
            logger.warning(f"JSON 报告保存失败: {e}")
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("驾驶员疲劳检测系统 — 专家评审报告\n")
                f.write(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 40 + "\n")
                f.write(f"已判帧：{count}\n正确帧：{correct}\n错误帧：{count - correct}\n")
                f.write(f"准确率：{round(correct / count * 100) if count else 0}%\n")
                f.write(f"当前得分：{score:.2f} / {max_score:.0f}（每帧 {per} 分）\n")
            saved.append(report_path)
        except Exception as e:
            logger.warning(f"TXT 报告保存失败: {e}")

        if saved:
            QMessageBox.information(self, "导出完成",
                                     "评审报告已保存至:\n" + "\n".join(saved))
        # 复位
        self._review_mode = False
        self._review_collected = False
        self._capture_session_active = False
        self._review_frames.clear()
        self._review_decisions.clear()
        self._clear_thumbnail_grid()
        self._update_review_count()
        self._update_review_nav_badge()
        self._show_view('live')
        self.update_status_bar("评审已完成")

    # ============================================================
    # 公共控制
    # ============================================================

    def _request_start_detection(self):
        """请求开始检测（基线采集 + 实时检测），由桥接层消费。"""
        if self._review_collected:
            return
        if not self._model_a_enabled:
            # 疲劳检测以模型A为核心：A未启用时无法开始（无论B是否启用）
            if not self._model_b_enabled:
                self.update_status_bar("当前项目没有模型，请在[选择模型]中进行选择")
            else:
                self.update_status_bar(
                    "疲劳检测需要模型A，当前仅启用了模型B；请在[选择模型]中启用模型A")
            return
        self.start_requested = True

    def _on_start_btn(self):
        """开始/暂停合并按钮：未运行→开始检测；运行中→暂停/继续。"""
        if self._review_collected:
            return
        if self._det_running:
            self._toggle_pause()
        else:
            self._request_start_detection()

    def set_start_button(self, text: str, enabled: bool = True):
        """更新「开始检测」按钮文案与可用状态（基线采集阶段使用）。"""
        self.startBtn.setText(text)
        self.startBtn.setEnabled(enabled)

    def set_detection_running(self, running: bool):
        """桥接层同步检测运行状态（按钮在 开始检测 ↔ 暂停 间切换）。"""
        self._det_running = running
        self._paused = False
        self.startBtn.setText("⏸ 暂停 (P)" if running else "开始检测")
        self.startBtn.setEnabled(True)

    def _toggle_pause(self):
        if self._review_collected or not self._det_running:
            return
        self._paused = not self._paused
        if self._paused:
            self.startBtn.setText("▶ 继续 (P)")
            self.update_status_bar("已暂停")
        else:
            self.startBtn.setText("⏸ 暂停 (P)")
            self.update_status_bar("监测中")

    def _request_recalibration(self):
        """请求重新采集个性化基线（由桥接层消费：复位状态后重走采集流程）。"""
        self.requested_recalibration = True
        self.update_status_bar("正在复位基线，请稍候…")

    # ---- 模型热切换 ----

    def _scan_onnx_models(self, subdir: str):
        """列出 models/<subdir>/ 下的全部 onnx，返回 (绝对路径, 文件名)。

        目录即类别：模型A候选放 models/Model_A/，模型B候选放 models/Model_B/，
        互不混淆；要不要列出某个模型由文件夹内容决定，不做文件名猜测。
        """
        root = Path(_resolve_project_path(f"models/{subdir}"))
        if not root.exists():
            return []
        return [(str(p), p.name) for p in sorted(root.glob("*.onnx"))]

    @staticmethod
    def _combo_index_by_md5(combo, cur_path):
        """按文件内容（MD5）在下拉框中定位当前模型。

        现役别名文件（config 指向的 models 根目录文件）是库文件的副本，
        路径对不上但内容相同；首次打开对话框时靠它找回预选项。
        """
        import hashlib
        if not cur_path or not os.path.exists(cur_path):
            return -1
        with open(cur_path, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        for i in range(combo.count()):
            p = combo.itemData(i)
            if p and os.path.exists(p):
                with open(p, "rb") as f:
                    if hashlib.md5(f.read()).hexdigest() == h:
                        return i
        return -1

    def _preselect_combo(self, combo, cur_path, enabled):
        """预选下拉框：路径精确匹配优先，内容匹配兜底；未启用选「不启用」。"""
        if not enabled:
            combo.setCurrentIndex(0)
            return
        i = combo.findData(cur_path)
        if i < 0:
            i = self._combo_index_by_md5(combo, cur_path)
        combo.setCurrentIndex(i if i >= 0 else 0)

    def _open_model_dialog(self):
        """弹出模型选择对话框：模型A/模型B 各自可下拉选择或「不启用」。"""
        dlg = QDialog(self)
        dlg.setWindowTitle("选择模型")
        v = QVBoxLayout(dlg)
        v.setSpacing(10)

        v.addWidget(QLabel("模型A（疲劳检测: face/eye_closed/mouth_open/eye_open/person）"))
        combo_a = QComboBox()
        combo_a.addItem("（不启用）", None)
        for path, name in self._scan_onnx_models("Model_A"):
            combo_a.addItem(name, path)
        self._preselect_combo(combo_a, self._cur_a_path, self._model_a_enabled)
        v.addWidget(combo_a)

        v.addWidget(QLabel("模型B（行为检测: phone/cigarette，可不启用）"))
        combo_b = QComboBox()
        combo_b.addItem("（不启用）", None)
        for path, name in self._scan_onnx_models("Model_B"):
            combo_b.addItem(name, path)
        self._preselect_combo(combo_b, self._cur_b_path, self._model_b_enabled)
        v.addWidget(combo_b)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("确定")
        btns.button(QDialogButtonBox.Cancel).setText("取消")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        v.addWidget(btns)

        if dlg.exec() != QDialog.Accepted:
            return

        a_path, b_path = combo_a.currentData(), combo_b.currentData()
        # 选择与当前完全一致时不动（避免无谓地打断检测）
        cur_a = self._cur_a_path if self._model_a_enabled else None
        cur_b = self._cur_b_path if self._model_b_enabled else None
        if a_path == cur_a and b_path == cur_b:
            return
        # 请求桥接层切换：停检测 → 热替换 → 等待重新「开始检测」
        self.requested_models = (a_path, b_path)
        self.update_status_bar("模型切换中…")

    def set_active_models(self, a_path, b_path):
        """桥接层应用新模型后回调：更新状态卡里的模型A/B行。"""
        self._cur_a_path = os.path.abspath(a_path) if a_path else None
        self._model_a_enabled = a_path is not None
        self._cur_b_path = os.path.abspath(b_path) if b_path else None
        self._model_b_enabled = b_path is not None
        for key, cur, enabled in (('model_a', self._cur_a_path, self._model_a_enabled),
                                  ('model_b', self._cur_b_path, self._model_b_enabled)):
            w = self._status_rows.get(key)
            if w is None:
                continue
            w.setText(self._short_model_name(cur, enabled))
            w.setToolTip(str(cur) if enabled else "未启用")

    @staticmethod
    def _resolve_library_model(cur_path, subdir: str):
        """把现役别名路径反查成 Model_A/Model_B 库里的原文件（按MD5内容匹配）。"""
        import hashlib
        if not cur_path or not os.path.exists(cur_path):
            return None
        with open(cur_path, "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        lib_dir = Path(_resolve_project_path(f"models/{subdir}"))
        if not lib_dir.exists():
            return None
        for p in sorted(lib_dir.glob("*.onnx")):
            with open(p, "rb") as f:
                if hashlib.md5(f.read()).hexdigest() == h:
                    return str(p)
        return None

    @staticmethod
    def _short_model_name(cur_path, enabled) -> str:
        """模型行短名：只去**精度标记与扩展名**，保留 fatigue/behavior 角色词。

        2026-09-18 修复：原后缀表把 A 的角色词一起吃掉了——旧表含
        `_fatigue_fp16.onnx` 却没有 `_behavior_fp16.onnx`，导致同一份双模型
        显示成 `yolo11m`（A）与 `yolo11m_behavior`（B），形式不一致。

        yolo11m_fatigue_fp16.onnx  → yolo11m_fatigue
        yolo11m_behavior_fp16.onnx → yolo11m_behavior
        yolov8m_fatigue.onnx       → yolov8m_fatigue（旧命名同样只去扩展名）
        """
        if not enabled or not cur_path:
            return "未启用"
        # 分隔符无关的 basename（2026-09-25 修复）：`Path(...).name` 在 POSIX 上
        # **不认反斜杠**——喂 Windows 路径时整串被当成文件名原样返回，且不报错、
        # 静默产出垃圾（实测 `C:\p\models\Model_A\yolo11m_fatigue_fp16.onnx`
        # → `C:\p\models\Model…`）。模型路径可能来自配置或文件对话框，
        # 两种分隔符都必须能处理。
        base = str(cur_path).replace("\\", "/").rsplit("/", 1)[-1]
        n = base
        for suf in ("_fp16.onnx", "_fp32.onnx", "_int8.onnx", ".onnx"):
            if n.endswith(suf):
                n = n[: -len(suf)]
                break
        n = n or base
        return n if len(n) <= 18 else n[:17] + "…"

    def _toggle_mute(self):
        self._muted = not self._muted
        if self._muted:
            self.muteBtn.setText("🔇 已静音 (M)")
        else:
            self.muteBtn.setText("🔊 静音 (M)")

    # ---- 摄像头 ----
    def _scan_cameras(self):
        self._available_cameras = []
        current_id = self.cam_cfg.get('device_id', 0)
        current_found_index = 0
        system = platform.system()

        # 静默 OpenCV/ffmpeg 原生 C++ 日志（redirect_stderr 拦截不到）
        # 兼容：OpenCV 4.10+ 移除了 cv2.utils.logging 子模块，改为顶层
        # setLogLevel/getLogLevel（LOG_LEVEL_SILENT 常量也未导出，SILENT=0
        # 数字传入，4.11 实测可用）；更老版本仍走 cv2.utils.logging
        _cvlog = getattr(getattr(cv2, 'utils', None), 'logging', None)
        _prev_cv_log = None
        if _cvlog is not None and hasattr(_cvlog, 'setLogLevel'):
            _prev_cv_log = _cvlog.getLogLevel()
            _cvlog.setLogLevel(_cvlog.LOG_LEVEL_SILENT)
        elif hasattr(cv2, 'setLogLevel') and hasattr(cv2, 'getLogLevel'):
            _prev_cv_log = cv2.getLogLevel()
            cv2.setLogLevel(getattr(cv2, 'LOG_LEVEL_SILENT', 0))
        _prev_ffmpeg = os.environ.get('OPENCV_FFMPEG_LOGLEVEL')
        os.environ['OPENCV_FFMPEG_LOGLEVEL'] = 'quiet'
        try:
            if system == 'Linux':
                video_devs = sorted(glob.glob('/dev/video*'))
                seen = set()
                for dev_path in video_devs:
                    try:
                        dev_id = int(dev_path.replace('/dev/video', ''))
                    except ValueError:
                        continue
                    if dev_id in seen or dev_id > 9:
                        continue
                    seen.add(dev_id)
                    cap = cv2.VideoCapture(dev_id)
                    ok = cap.isOpened()
                    if ok:
                        name = self._get_camera_name(cap, dev_id)
                        cap.release()
                        self._available_cameras.append((dev_id, name))
                        if dev_id == current_id:
                            current_found_index = len(self._available_cameras) - 1
                    else:
                        try:
                            cap.release()
                        except Exception:
                            pass
            else:
                backend = cv2.CAP_DSHOW if system == 'Windows' else cv2.CAP_AVFOUNDATION
                for dev_id in range(10):
                    cap = cv2.VideoCapture(dev_id, backend)
                    ok = cap.isOpened()
                    if ok:
                        name = self._get_camera_name(cap, dev_id)
                        cap.release()
                        self._available_cameras.append((dev_id, name))
                        if dev_id == current_id:
                            current_found_index = len(self._available_cameras) - 1
                    else:
                        try:
                            cap.release()
                        except Exception:
                            pass
        finally:
            if _prev_cv_log is not None:
                if _cvlog is not None and hasattr(_cvlog, 'setLogLevel'):
                    _cvlog.setLogLevel(_prev_cv_log)
                elif hasattr(cv2, 'setLogLevel'):
                    cv2.setLogLevel(_prev_cv_log)
            if _prev_ffmpeg is not None:
                os.environ['OPENCV_FFMPEG_LOGLEVEL'] = _prev_ffmpeg
            else:
                os.environ.pop('OPENCV_FFMPEG_LOGLEVEL', None)

        if not self._available_cameras:
            self._available_cameras = [(0, "(无摄像头)")]
            self._current_camera_index = 0
        else:
            self._current_camera_index = current_found_index

    @staticmethod
    def _get_camera_name(cap, dev_id: int) -> str:
        system = platform.system()
        if system == 'Linux':
            dev_path = f"/dev/video{dev_id}"
            if os.path.exists(dev_path):
                name_path = f"/sys/class/video4linux/video{dev_id}/name"
                try:
                    with open(name_path, 'r') as f:
                        name = f.read().strip()
                    if name:
                        return name[:30]
                except (OSError, FileNotFoundError):
                    pass
                return dev_path
        backend_val = cap.get(cv2.CAP_PROP_BACKEND)
        backends = {
            200: 'V4L2', 300: 'GStreamer', 400: 'FFmpeg',
            700: 'AVF', 1400: 'DSHOW' if system == 'Windows' else 'V4L2',
        }
        return f"Camera {dev_id} ({backends.get(int(backend_val), f'ID{dev_id}')})"

    def _switch_camera(self):
        if self._review_collected:
            self.update_status_bar("评审中无法切换摄像头")
            return
        if len(self._available_cameras) <= 1:
            self.update_status_bar("没有其他可用摄像头")
            return
        for i, (cid, _) in enumerate(self._available_cameras):
            if cid == self._current_device_id:
                self._current_camera_index = i
                break
        nxt = (self._current_camera_index + 1) % len(self._available_cameras)
        new_id, name = self._available_cameras[nxt]
        if new_id == self._current_device_id:
            self.update_status_bar(f"仅有一个摄像头: {name}")
            return
        self._current_camera_index = nxt
        self._current_device_id = new_id
        self.requested_camera_id = new_id
        self.update_status_bar(f"切换至: {name}")

    def _tick_clock(self):
        self.clockLabel.setText(datetime.now().strftime('%H:%M:%S'))

    def _show_about(self):
        QMessageBox.about(self, "关于",
                          "驾驶员疲劳驾驶检测系统\n"
                          "基于 YOLO11m + ONNX Runtime 的实时疲劳检测\n\n"
                          "创新点:\n"
                          "INNO-1: 双模态协同注意力机制\n"
                          "INNO-2: 个性化驾驶基线(自编码器)\n"
                          "INNO-3: 几何感知空间分神判定")

    # ============================================================
    # 属性（detect.py 读取）
    # ============================================================

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def is_review_view(self) -> bool:
        """当前是否位于专家评审界面（导航视图）。"""
        return self._current_view == 'review'

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def is_review_mode(self) -> bool:
        return self._review_mode and not self._review_collected

    @property
    def is_review_scoring(self) -> bool:
        return self._review_mode and self._review_collected

    @property
    def review_auto_interval(self) -> float:
        return self.review_cfg.get('auto_interval_sec', 3.0)

    def closeEvent(self, event):
        event.accept()
