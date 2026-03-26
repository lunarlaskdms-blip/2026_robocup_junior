from controller import Robot, Motor, DistanceSensor, Camera, Emitter, GPS, Lidar, InertialUnit
import struct
import numpy as np
import cv2 as cv
import pathlib
from pathlib import Path
pathlib.PosixPath = pathlib.WindowsPath
from typing import Tuple, Literal
import torch
import sys
import time
import math

# ── 추가된 import (GUI용) ──────────────────────────────────
import threading
import queue
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk   # pip install pillow
import cv2
# ──────────────────────────────────────────────────────────

np.set_printoptions(threshold=sys.maxsize)

timeStep = 32  # Set the time step for the simulation
max_velocity = 6.28  # Set a maximum velocity time constant

# Make robot controller instance
robot = Robot()
colour_sensor = robot.getDevice("CS")
colour_sensor.enable(timeStep)
Ca1 = robot.getDevice("Ca1")
Ca1.enable(timeStep)
Ca2 = robot.getDevice("Ca2")
Ca2.enable(timeStep)
gps = robot.getDevice("gps")
gps.enable(timeStep)

'''
Every component on the robot is initialised through robot.getDevice("name") 
If the "name" does not register well, check the custom_robot.proto file in the /games/protos folder
There you will find the configuration for the robot includimg each component name
'''

# Define the wheels
wheel1 = robot.getDevice("wheel1 motor")  # Create an object to control the left wheel
wheel2 = robot.getDevice("wheel2 motor")  # Create an object to control the right wheel

# Set the wheels to have infinite rotation
wheel1.setPosition(float("inf"))
wheel2.setPosition(float("inf"))

# Define distance sensors

s1 = robot.getDevice("d2")  # Front distance sensor
s2 = robot.getDevice("d1")
s3 = robot.getDevice("d3")
s4 = robot.getDevice("distance sensor4")
s5 = robot.getDevice("distance sensor5")
'''
The names ps0, ps1, etc corresponds to the distance sensors located on the e-puck robot. 
When you create your custom robot the names should change to "distance sensor1", "distance sensor2", etc
The custom_robot.proto file should be refered for any such differences. 
'''

# Enable distance sensors N.B.: This needs to be done for every sensor

s1.enable(timeStep)
s2.enable(timeStep)
s3.enable(timeStep)
s4.enable(timeStep)
s5.enable(timeStep)

lidar = Lidar('lidar')
lidar.enable(timeStep)
lidar.enablePointCloud()

inertial_unit = InertialUnit('inertial_unit') #방향 알려주는 용도? roll, pitch and yaw angles
inertial_unit.enable(timeStep)

emitter = robot.getDevice("emitter")

# Mini visualiser for the distance sensors on the console
def numToBlock(num):
    if num > 0.7:
        return '▁'
    elif num > 0.6:
        return '▂'
    elif num > 0.5:
        return '▃'
    elif num > 0.4:
        return '▄'
    elif num > 0.3:
        return '▅'
    elif num > 0.2:
        return '▆'
    elif num > 0.1:
        return '▇'
    elif num > 0:
        return '█'

CONF_TH = 0.81
YOLO_SIZE = (640, 640)
DEBUG_DRAW = False
VALID_TYPES = {'C', 'F', 'O', 'P', 'H', 'S', 'U'}

victim_check_counter = 0
VICTIM_CHECK_INTERVAL = 2.5
reported_victims = set()

CAMERA_FOV = 45 #카메라가 보는 각도 -> 거리 측정하기 위해서 
MAX_DETECTION_DISTANCE = 0.15  
CAMERA_HEIGHT = 0.06  
VICTIM_HEIGHT = 0.05 #빅팀 크기 5cm   


def calculate_victim_distance(bbox, image_width, image_height):
    x_center = (bbox['xmin'] + bbox['xmax']) / 2
    y_center = (bbox['ymin'] + bbox['ymax']) / 2
    dx = x_center - image_width / 2
    dy = y_center - image_height / 2
    bbox_height = bbox['ymax'] - bbox['ymin']
    if bbox_height > 0:
        estimated_distance = (VICTIM_HEIGHT * image_height) / (bbox_height * 2 * np.tan(np.radians(CAMERA_FOV / 2)))
        return estimated_distance
    return float('inf')


# ══════════════════════════════════════════════════════════════════════════
#  [추가] 실시간 tkinter 디버그 GUI
# ══════════════════════════════════════════════════════════════════════════
_gui_queue   = queue.Queue(maxsize=30)
_gui_running = True

class DebugGUI(threading.Thread):
    RING_COLORS = {
        'Red': '#FF4444', 'Green': '#44FF44',
        'Yellow': '#FFFF00', 'Blue': '#4488FF', 'Black': '#888888',
    }
    def __init__(self):
        super().__init__(daemon=True)
        self._img_refs = {}

    def run(self):
        self.root = tk.Tk()
        self.root.title("Webots 실시간 디버그 뷰어")
        self.root.configure(bg='#1a1a2e')
        self.root.geometry('1100x740')
        self._build_ui()
        self._poll()
        self.root.mainloop()

    def _build_ui(self):
        BG='#1a1a2e'; BG2='#16213e'; FG='#e0e0e0'
        FONT=('Consolas',10); HDR=('Consolas',11,'bold'); PAD=6

        top = tk.Frame(self.root, bg=BG)
        top.pack(fill='x', padx=PAD, pady=(PAD,0))
        for key, label in [('ca1','Camera Ca1 (좌)'),('ca2','Camera Ca2 (우)')]:
            f = tk.LabelFrame(top, text=label, bg=BG, fg=FG, font=HDR, bd=1, relief='solid')
            f.pack(side='left', expand=True, fill='both', padx=PAD)
            lbl = tk.Label(f, bg=BG2, text='신호 대기 중…', fg='#555')
            lbl.pack(padx=4, pady=4)
            self._img_refs[f'raw_{key}'] = lbl

        mid = tk.Frame(self.root, bg=BG)
        mid.pack(fill='x', padx=PAD, pady=(PAD,0))
        for key, label in [('orig','원본 + 타원'),('viz','정규화 동심원')]:
            f = tk.LabelFrame(mid, text=label, bg=BG, fg=FG, font=HDR, bd=1, relief='solid')
            f.pack(side='left', expand=True, fill='both', padx=PAD)
            lbl = tk.Label(f, bg=BG2, text='분석 대기 중…', fg='#555')
            lbl.pack(padx=4, pady=4)
            self._img_refs[f'ring_{key}'] = lbl

        vote_outer = tk.LabelFrame(self.root, text='링별 색상 투표 현황',
                                   bg=BG, fg=FG, font=HDR, bd=1, relief='solid')
        vote_outer.pack(fill='x', padx=PAD+4, pady=(PAD,0))
        self._vote_frame = tk.Frame(vote_outer, bg=BG)
        self._vote_frame.pack(fill='x', padx=4, pady=4)
        self._vote_bars = []
        for i in range(5):
            row = tk.Frame(self._vote_frame, bg=BG)
            row.pack(fill='x', pady=1)
            tk.Label(row, text=f'R{i+1}', width=3, bg=BG, fg=FG, font=FONT).pack(side='left')
            canvas = tk.Canvas(row, height=18, bg=BG2, highlightthickness=0)
            canvas.pack(side='left', fill='x', expand=True, padx=(4,0))
            info_lbl = tk.Label(row, text='', width=22, bg=BG, fg=FG, font=FONT, anchor='w')
            info_lbl.pack(side='left', padx=4)
            self._vote_bars.append((canvas, info_lbl))

        self._result_lbl = tk.Label(self.root, text='결과 대기 중…',
                                    font=('Consolas',20,'bold'), bg=BG, fg='#ffffff', pady=6)
        self._result_lbl.pack(fill='x', padx=PAD)

        log_frame = tk.LabelFrame(self.root, text='로그', bg=BG, fg=FG,
                                  font=HDR, bd=1, relief='solid')
        log_frame.pack(fill='both', expand=True, padx=PAD, pady=PAD)
        self._log_text = tk.Text(log_frame, bg='#0d0d1a', fg='#a0ffa0',
                                 font=FONT, wrap='word', state='disabled', height=8, bd=0)
        sb = ttk.Scrollbar(log_frame, orient='vertical', command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self._log_text.pack(fill='both', expand=True, padx=2, pady=2)

    def _poll(self):
        global _gui_running
        if not _gui_running:
            self.root.destroy(); return
        try:
            while True:
                msg_type, payload = _gui_queue.get_nowait()
                if   msg_type == 'frame': self._update_raw(payload)
                elif msg_type == 'rings': self._update_rings(payload)
                elif msg_type == 'log':   self._append_log(payload)
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def _update_raw(self, payload):
        for key in ('ca1','ca2'):
            arr = payload.get(key)
            if arr is None: continue
            lbl = self._img_refs[f'raw_{key}']
            photo = self._to_photo(arr)
            lbl.configure(image=photo, text=''); lbl.image = photo

    def _update_rings(self, payload):
        for key in ('orig','viz'):
            arr = payload.get(key)
            if arr is None: continue
            lbl = self._img_refs[f'ring_{key}']
            photo = self._to_photo(arr)
            lbl.configure(image=photo, text=''); lbl.image = photo

        results = payload.get('results', [])
        for i, (canvas, info_lbl) in enumerate(self._vote_bars):
            canvas.delete('all')
            if i >= len(results): info_lbl.configure(text=''); continue
            color, pct, votes = results[i]
            total = max(sum(votes.values()), 1)
            sv = sorted(votes.items(), key=lambda x: -x[1])
            x_off = 0; w = canvas.winfo_width() or 300
            for c_name, cnt in sv:
                seg_w = int(w * cnt / total)
                hex_c = self.RING_COLORS.get(c_name, '#888888')
                canvas.create_rectangle(x_off, 0, x_off+seg_w, 18, fill=hex_c, outline='')
                if seg_w > 20:
                    canvas.create_text(x_off+seg_w//2, 9, text=c_name[:3],
                                       fill='#000', font=('Consolas',8))
                x_off += seg_w
            info_lbl.configure(text=f'{color}  {pct:.0f}%  [{", ".join(f"{c}:{n}" for c,n in sv[:3])}]')

        result = payload.get('result'); cam = payload.get('cam','?')
        COLOR_MAP = {'F':'#ff6b35','P':'#f7c59f','C':'#efefd0',
                     'O':'#004e89','H':'#1a936f','S':'#88d498','U':'#c6dabf'}
        if result:
            bg = COLOR_MAP.get(result, '#333')
            self._result_lbl.configure(text=f'  [{cam}]  결과:  {result}  ',
                                       bg=bg, fg='#000' if result in ('P','C','U') else '#fff')
        else:
            self._result_lbl.configure(text=f'  [{cam}]  분석 완료 – 미분류',
                                       bg='#333', fg='#fff')

    def _append_log(self, text):
        self._log_text.configure(state='normal')
        self._log_text.insert('end', text+'\n')
        self._log_text.see('end')
        self._log_text.configure(state='disabled')

    @staticmethod
    def _to_photo(arr, size=(240,180)):
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize(size, Image.LANCZOS)
        return ImageTk.PhotoImage(img)

def _gui_log(msg):
    try: _gui_queue.put_nowait(('log', msg))
    except queue.Full: pass

def _gui_send(t, p):
    try: _gui_queue.put_nowait((t, p))
    except queue.Full: pass

# GUI 스레드 시작
_debug_gui = DebugGUI()
_debug_gui.start()
_gui_log("컨트롤러 시작 – GUI 실행 중")


# ══════════════════════════════════════════════════════════════════════════
#  [추가] normalize_rings 로직 (normalize_rings.py에서 이식)
# ══════════════════════════════════════════════════════════════════════════
_NR_COLOR_BGR = {
    'Red':(0,0,255), 'Green':(0,255,0),
    'Yellow':(0,255,255), 'Blue':(255,0,0), 'Black':(0,0,0),
}

def _nr_classify_pixel(img, x, y):
    if y<0 or y>=img.shape[0] or x<0 or x>=img.shape[1]: return None
    b,g,r = float(img[y,x,0]), float(img[y,x,1]), float(img[y,x,2])
    if b+g+r < 80: return 'Black'
    hp = cv2.cvtColor(img[y:y+1,x:x+1], cv2.COLOR_BGR2HSV)[0,0]
    hv,sv,vv = float(hp[0]),float(hp[1]),float(hp[2])
    if vv<60 or sv<80:    return 'Black'
    if hv<=10 or hv>=160: return 'Red'
    if 15<=hv<=40:        return 'Yellow'
    if 40<hv<=85:         return 'Green'
    if 100<=hv<=130:      return 'Blue'
    return 'Black'

def _nr_detect_outer_ellipse(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    masks = [
        cv2.inRange(hsv,(0,100,100),(10,255,255))|cv2.inRange(hsv,(160,100,100),(180,255,255)),
        cv2.inRange(hsv,(40,80,80),(85,255,255)),
        cv2.inRange(hsv,(15,80,80),(40,255,255)),
        cv2.inRange(hsv,(100,80,80),(130,255,255)),
    ]
    best, best_r = None, 0
    for m in masks:
        pts = np.argwhere(m>0)[:,::-1]
        if len(pts)<5: continue
        e = cv2.fitEllipse(pts.reshape(-1,1,2).astype(np.int32))
        r = max(e[1])/2
        if r>best_r: best_r,best = r,e
    return best

def _nr_normalize_rings(img, canvas_px=300, n_rings=5, n_angles=360, n_radii=5, target_r_px=125):
    ellipse = _nr_detect_outer_ellipse(img)
    if ellipse is None: return None, [], None
    cx,cy = ellipse[0]; ax_w,ax_h = ellipse[1]; angle = ellipse[2]
    outer_r_major = max(ax_w,ax_h)/2; outer_r_minor = min(ax_w,ax_h)/2
    ratio = outer_r_major/max(outer_r_minor,1)
    angle_rad = np.deg2rad(angle); cos_a,sin_a = np.cos(angle_rad),np.sin(angle_rad)

    ring_results = []
    for ring_idx in range(n_rings):
        r_inner = ring_idx/n_rings; r_outer = (ring_idx+1)/n_rings
        votes = {}
        for frac in np.linspace(r_inner+0.02, r_outer-0.02, n_radii):
            for theta in np.linspace(0, 2*np.pi, n_angles, endpoint=False):
                dx = frac*outer_r_major*np.cos(theta)/ratio
                dy = frac*outer_r_major*np.sin(theta)
                px = int(round(cx + dx*cos_a - dy*sin_a))
                py = int(round(cy + dx*sin_a + dy*cos_a))
                c = _nr_classify_pixel(img, px, py)
                if c: votes[c] = votes.get(c,0)+1
        total = sum(votes.values())
        if total==0: ring_results.append(('Black',0.0,{})); continue
        dominant,best_n = max(votes.items(), key=lambda x:x[1])
        ring_results.append((dominant, best_n/total*100, votes))

    canvas = np.zeros((canvas_px,canvas_px,3), np.uint8)
    CX,CY = canvas_px//2, canvas_px//2
    for i,(color,pct,_) in enumerate(ring_results):
        inner_r = int(target_r_px*i/n_rings); outer_r = int(target_r_px*(i+1)/n_rings)
        mo = np.zeros((canvas_px,canvas_px), np.uint8); cv2.circle(mo,(CX,CY),outer_r,255,-1)
        mi = np.zeros((canvas_px,canvas_px), np.uint8)
        if inner_r>0: cv2.circle(mi,(CX,CY),inner_r,255,-1)
        canvas[mo-mi==255] = _NR_COLOR_BGR.get(color,(0,0,0))
    viz = canvas.copy()
    for i,(color,pct,_) in enumerate(ring_results):
        inner_r = int(target_r_px*i/n_rings); outer_r = int(target_r_px*(i+1)/n_rings)
        cv2.circle(viz,(CX,CY),outer_r,(80,80,80),1)
        mid_r = (inner_r+outer_r)//2
        lx = CX+int(mid_r*np.cos(np.deg2rad(40)))+2
        ly = CY-int(mid_r*np.sin(np.deg2rad(40)))
        cv2.putText(viz,f"R{i+1}:{color[:3]}({pct:.0f}%)",(lx,ly),
                    cv2.FONT_HERSHEY_SIMPLEX,0.26,(220,220,220),1)
    return viz, ring_results, ellipse

_NR_SCORE  = {'Red':-1,'Yellow':0,'Green':1,'Blue':2,'Black':-2}
_NR_RESULT = {0:'F', 1:'P', 2:'C', 3:'O'}


# ══════════════════════════════════════════════════════════════════════════
#  [교체] detect_cognitive_target  ← normalize_rings 방식
# ══════════════════════════════════════════════════════════════════════════
def detect_cognitive_target(camera_device):
    cam_name = camera_device.getName() if hasattr(camera_device,'getName') else '?'
    img = camera_device.getImage()
    if img is None: return None

    width,height = camera_device.getWidth(), camera_device.getHeight()
    img_array = np.frombuffer(img, np.uint8).reshape((height,width,4))
    bgr = cv2.cvtColor(img_array, cv2.COLOR_BGRA2BGR)
    _gui_log(f"[{cam_name}] 분석 시작 ({width}×{height})")

    viz, ring_results, ellipse = _nr_normalize_rings(bgr)
    if viz is None or not ring_results:
        _gui_log(f"[{cam_name}] 타원 검출 실패 → None")
        _gui_send('rings',{'cam':cam_name,'viz':None,'orig':bgr,'results':[],'ellipse':None,'result':None})
        return None

    orig_overlay = bgr.copy()
    if ellipse:
        cv2.ellipse(orig_overlay, ellipse, (0,255,0), 2)
        cv2.circle(orig_overlay, (int(ellipse[0][0]),int(ellipse[0][1])), 3, (0,0,255), -1)

    scores = []
    for i,(color,pct,votes) in enumerate(ring_results):
        sv = sorted(votes.items(), key=lambda x:-x[1])
        score = _NR_SCORE.get(color)
        scores.append(score)
        _gui_log(f"  Ring{i+1} {color}({pct:.0f}%) score={score} [{', '.join(f'{c}:{n}' for c,n in sv[:3])}]")

    result = None
    if len(scores)==5 and all(s is not None and s!=-2 for s in scores):
        total = sum(scores)
        result = _NR_RESULT.get(total)
        _gui_log(f"[{cam_name}] Scores={scores} Sum={total} → {result}")
    else:
        _gui_log(f"[{cam_name}] 유효하지 않은 링 → 미분류  scores={scores}")

    _gui_send('rings',{'cam':cam_name,'viz':viz,'orig':orig_overlay,
                       'results':ring_results,'ellipse':ellipse,'result':result})
    return result


def Find_and_Report_Victim_improved(force_check=False):
    """개선된 동심원 기반 타겟 검출 및 보고 함수"""
    global victim_check_counter
    
    if not force_check:
        victim_check_counter += 1
        if victim_check_counter < VICTIM_CHECK_INTERVAL:
            return
        victim_check_counter = 0

    # 왼쪽 카메라 (Ca1) 확인
    if s4.getValue() <= 0.18:
        # GUI 원본 프레임 전송
        img_raw = Ca1.getImage()
        if img_raw is not None:
            w,h = Ca1.getWidth(), Ca1.getHeight()
            arr = np.frombuffer(img_raw,np.uint8).reshape((h,w,4))
            _gui_send('frame',{'ca1': cv2.cvtColor(arr,cv2.COLOR_BGRA2BGR)})
        target = detect_cognitive_target(Ca1)
        if target and not is_already_reported(target, 'left'):
            report(target, 'left')

    # 오른쪽 카메라 (Ca2) 확인
    if s5.getValue() <= 0.18:
        # GUI 원본 프레임 전송
        img_raw = Ca2.getImage()
        if img_raw is not None:
            w,h = Ca2.getWidth(), Ca2.getHeight()
            arr = np.frombuffer(img_raw,np.uint8).reshape((h,w,4))
            _gui_send('frame',{'ca2': cv2.cvtColor(arr,cv2.COLOR_BGRA2BGR)})
        target = detect_cognitive_target(Ca2)
        if target and not is_already_reported(target, 'right'):
            report(target, 'right')

Find_and_Report_Victim = Find_and_Report_Victim_improved

def is_already_reported(victimType, camera_side):
    global curr_coords, curr_angle, MyMap, reported_victims
    
    x, z = gps.getValues()[::2]
    curr_coords = getNormalizedCoords(x, z)
    curr_angle = getAngle()
    
    cell = MyMap.get_cell(curr_coords)
    
    if not cell:
        return False  
    
    front_angle = find_nearest(mvmt_angles, curr_angle) % 360
    
    wall_row, wall_col = None, None
    
    if camera_side == 'left':  
        if front_angle == 0:  
            wall_row, wall_col = 2, 0
        elif front_angle == 90:  
            wall_row, wall_col = 0, 2
        elif front_angle == 180: 
            wall_row, wall_col = 2, 4
        else: 
            wall_row, wall_col = 4, 2
    else:  
        if front_angle == 0:  
            wall_row, wall_col = 2, 4
        elif front_angle == 90: 
            wall_row, wall_col = 4, 2
        elif front_angle == 180:  
            wall_row, wall_col = 2, 0
        else:  
            wall_row, wall_col = 0, 2
    
    ix = int(round(curr_coords[0] / _ONETILE))
    iz = int(round(curr_coords[1] / _ONETILE))
    
    victim_key = (ix, iz, wall_row, wall_col, victimType)
    if victim_key in reported_victims:
        print(f"[SKIP] {victimType} already in reported set at tile[{ix},{iz}] wall({wall_row},{wall_col})")
        return True
    
    current_value = cell.cell[wall_row][wall_col]
    if current_value in VALID_TYPES:
        if current_value == victimType:
            print(f"[SKIP] Same {victimType} already in map at ({wall_row},{wall_col})")
            reported_victims.add(victim_key)
            return True
        else:
            print(f"[SKIP] Different victim {current_value} already at ({wall_row},{wall_col}), not replacing with {victimType}")
            return True
    
    return False


last_report_pos = None
POSITION_CHANGE_THRESHOLD = 0.041
pos_change=0

def delay(ms):
    initTime = robot.getTime()
    while robot.step(timeStep) != -1:
        if (robot.getTime() - initTime) * 1000.0 > ms:
            break

def report(victimType, camera_side):
    global last_report_pos, pos_change, reported_victims
    
    print("\n" + "="*50)
    print(f"[REPORT START] Type={victimType}, Side={camera_side}")
    
    # 1. victimType 검증
    if len(victimType) != 1 or victimType not in VALID_TYPES:
        print(f"[ERROR] Invalid victim type: '{victimType}'")
        return
    
    # 2. GPS 값 가져오기 - 수정된 부분
    gps_values = gps.getValues()
    print(f"[DEBUG] Raw GPS values: {gps_values}")
    
    # curr_coords에서 사용하는 방식과 동일하게
    posX = gps_values[0]  # X 좌표
    posZ = gps_values[2]  # Z 좌표
    
    # curr_coords 값과 비교
    x, z = gps.getValues()[::2]
    curr_coords = getNormalizedCoords(x, z)
    print(f"[DEBUG] curr_coords: x={x:.4f}, z={z:.4f}")
    print(f"[DEBUG] Using for report: X={posX:.4f}, Z={posZ:.4f}")
    
    # 만약 값이 다르다면 curr_coords 방식 사용
    if abs(posX - x) > 0.01 or abs(posZ - z) > 0.01:
        print(f"[WARNING] GPS mismatch! Using x,z instead")
        posX = x
        posZ = z
    
    print(f"[GPS] Final X={posX:.4f}, Z={posZ:.4f}")
    
    # 3. 위치 변화 체크
    if last_report_pos is not None:
        pos_change = ((posX - last_report_pos[0])**2 + (posZ - last_report_pos[1])**2)**0.5
        if pos_change < POSITION_CHANGE_THRESHOLD:
            print(f"[SKIP] Too close to last report: {pos_change:.3f}")
            return
    
    # 4. 로봇 완전 정지
    print("[ACTION] Stopping robot...")
    wheel1.setVelocity(0)   
    wheel2.setVelocity(0)
    robot.step(timeStep)
    delay(500)
    
    # 5. 맵 업데이트
    curr_angle = getAngle()
    cell = MyMap.get_cell(curr_coords)
    
    if not cell:
        print(f"[ERROR] Cannot get cell for report")
        return
    
    front_angle = find_nearest(mvmt_angles, curr_angle) % 360
    
    if camera_side == 'left':  
        if front_angle == 0: wall_row, wall_col = 2, 0
        elif front_angle == 90: wall_row, wall_col = 0, 2
        elif front_angle == 180: wall_row, wall_col = 2, 4
        else: wall_row, wall_col = 4, 2
    else:  
        if front_angle == 0: wall_row, wall_col = 2, 4
        elif front_angle == 90: wall_row, wall_col = 4, 2
        elif front_angle == 180: wall_row, wall_col = 2, 0
        else: wall_row, wall_col = 0, 2
    
    ix = int(round(curr_coords[0] / _ONETILE))
    iz = int(round(curr_coords[1] / _ONETILE))
    
    cell.cell[wall_row][wall_col] = victimType
    victim_key = (ix, iz, wall_row, wall_col, victimType)
    reported_victims.add(victim_key)
    
    print(f"[MAP] Updated tile[{ix},{iz}] wall({wall_row},{wall_col})")
    
    posX = gps.getValues()[0]
    posZ = gps.getValues()[2]
    
    if last_report_pos is not None:
        pos_change = ((posX - last_report_pos[0])**2 + (posZ - last_report_pos[1])**2)**0.5
        if pos_change < POSITION_CHANGE_THRESHOLD:
            return
    
    wheel1.setVelocity(0)   
    wheel2.setVelocity(0)
    delay(1300)
    
    map_victim_to_wall(victimType, camera_side)
    
    victimType_bytes = bytes(victimType, "utf-8")    
    posX_int = int(posX * 100)    
    posZ_int = int(posZ * 100)
    message = struct.pack("i i c", posX_int, posZ_int, victimType_bytes)
    emitter.send(message)
    robot.step(timeStep)
    
    last_report_pos = (posX, posZ)

def map_victim_to_wall(victimType, camera_side):
    pass

def map_victim_to_wall(victimType, camera_side):
    global curr_coords, curr_angle, MyMap
    
    x, z = gps.getValues()[::2]
    curr_coords = getNormalizedCoords(x, z)
    curr_angle = getAngle()
    
    cell = MyMap.get_cell(curr_coords)
    
    if not cell:
        return
    
    front_angle = find_nearest(mvmt_angles, curr_angle) % 360
    
    
    wall_row, wall_col = None, None
    
    if camera_side == 'left':  
        if front_angle == 0:  
            wall_row, wall_col = 2, 0
        elif front_angle == 90:  
            wall_row, wall_col = 0, 2
        elif front_angle == 180: 
            wall_row, wall_col = 2, 4
        else: 
            wall_row, wall_col = 4, 2
    else:  
        if front_angle == 0:  
            wall_row, wall_col = 2, 4
        elif front_angle == 90: 
            wall_row, wall_col = 4, 2
        elif front_angle == 180:  
            wall_row, wall_col = 2, 0
        else:  
            wall_row, wall_col = 0, 2
   
    cell.cell[wall_row][wall_col] = victimType
    
    ix = int(round(curr_coords[0] / _ONETILE))
    iz = int(round(curr_coords[1] / _ONETILE))
    wall_direction = ""
    if wall_row == 0 and wall_col == 2:
        wall_direction = "위"
    elif wall_row == 4 and wall_col == 2:
        wall_direction = "아"
    elif wall_row == 2 and wall_col == 0:
        wall_direction = "왼"
    elif wall_row == 2 and wall_col == 4:
        wall_direction = "오"

#방향센서는 라디안 단위 각도를 변환하나봐 받아와서 도 단위로 바꿔주는 함수 from Dubrovnik.py 
def getAngle() -> float:
    """
    Gets the current angle in radiants and converts it to normal degrees(0 is north and goes clockwise)

    @return: The direction you're looking at in degrees
    """
    angle = (inertial_unit.getRollPitchYaw()[2] * 180 / math.pi + 360) % 360
    if angle > 180:
        angle = 360 - angle
    else:
        angle = -angle
    return angle % 360

thresh = 0

blocked = False
blocked_start_time = -1
stop_duration = -1

List1 = []
List2 = []
Front = False
Left = False
Right = False
countCrossroadsNumber = int(0)
countMovementsNumber = int(0)
DeadEnd = False
savingTime = 1000000000

startX = gps.getValues()[0]
startZ = gps.getValues()[2]
a = 0.003
Stime = 0
_LIDAR_LAYER = 2
LIDAR_THRESHOLD = 0.1

Lidar_Limit = {
    'right': LIDAR_THRESHOLD, 
    'half': math.sqrt(2)*LIDAR_THRESHOLD, 
    'hh': math.sqrt(3)/2*LIDAR_THRESHOLD,
    'special' : math.cos(math.pi/180 * 10) * LIDAR_THRESHOLD}

speed1 =0
speed2 =0


def find_nearest(array, value):
    # 각 요소와 value의 차이(abs)가 가장 작은 요소를 반환
    return min(array, key=lambda x: abs(x - value))

mvmt_angles = [0,90,180,270,360]

# 각도 정렬
def alignAngle(target_angle):
    global curr_angle
    
    # 허용 오차=
    tolerance = 2.2
    cnt = 1

    while True:
        curr_angle = getAngle()
        error = target_angle - curr_angle
        # 정규화~
        error = (error + 180) % 360 - 180
    
        if abs(error) < tolerance:
            break
        
        if error > 0:
            spd1 = -max_velocity * 0.5
            spd2 = max_velocity * 0.5
        else:
            spd1 = max_velocity * 0.5
            spd2 = -max_velocity * 0.5
        print(f"curr_angle: {curr_angle} target_angle: {target_angle} error: {error} cnt: {cnt}")
        cnt +=1 
        if cnt > 20:
            tolerance+=0.25
            cnt = 1
        
            
        wheel1.setVelocity(spd1)
        wheel2.setVelocity(spd2)
        delay(0.001)
    print(f"completed!  curr_angle: {curr_angle} target_angle: {target_angle} error: {error}")
    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    delay(5)

# 입력 각도만큼 회전) +가 시계방향 -가 반시계방향
def turn_relative(input_angle: Literal[90, 180, 270, -90, -180, -270]):
    global curr_angle
    curr_angle = getAngle()
    
    # 예상 도착 각도
    predicted_angle = (curr_angle + input_angle) % 360
    
    # 예상 도착 각도에서 가장 가까운 90도 단위
    snapped_target_abs = find_nearest(mvmt_angles, predicted_angle)
    if snapped_target_abs == 360:
        snapped_target_abs = 0
        
    needed_turn = snapped_target_abs - curr_angle
    
    if needed_turn > 180:
        needed_turn -= 360
    elif needed_turn < -180:
        needed_turn += 360
        
    #print(f"Plan: Curr({curr_angle:.1f}) + In({input_angle}) -> Grid({snapped_target_abs}) | Real Turn: {needed_turn:.1f}")
    
    prev_angle = curr_angle
    accumulated_angle = 0
    tolerance = 1.0

    if needed_turn > 0:
        sp1 = -max_velocity
        sp2 = max_velocity
    else:
        sp1 = max_velocity
        sp2 = -max_velocity
        
    wheel1.setVelocity(sp1)
    wheel2.setVelocity(sp2)

    while abs(accumulated_angle) < abs(needed_turn) - tolerance:
        curr_angle = getAngle()
        
        delta = curr_angle - prev_angle
        
        # 정규화
        if delta > 180:
            delta -= 360
        elif delta < -180:
            delta += 360
            
        accumulated_angle += delta
        prev_angle = curr_angle

        delay(0.01)

    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    print(f"Turn Complete. Moved: {accumulated_angle:.2f}, Final Heading: {getAngle():.1f}")
    delay(1)
    
    best_target = find_nearest(mvmt_angles, getAngle())
    alignAngle(best_target)
    ds1 = s1.getValue()
    ds2 = s2.getValue()
    ds3 = s3.getValue()
    while ds1 <= 0.03 or ds2 <= 0.025 or ds3 <= 0.025:
        wheel1.setVelocity(-max_velocity * 0.6)
        wheel2.setVelocity(-max_velocity * 0.6)
        delay(0.1)
        ds1 = s1.getValue()
        ds2 = s2.getValue()
        ds3 = s3.getValue()
    Find_and_Report_Victim(True)


# 특정 각도의 라이다 값 반환
def getLidarValue(angle: int) -> float:
    global curr_cloud

    if curr_cloud is None:
        return float('inf')

    index_central_ray = round((angle % 360) * 1.422) - 1  # Multiply by the ratio 512 / 360
    # Get the 3 rays around that angle
    rays = [
        curr_cloud[(index_central_ray - 1) % 512],
        curr_cloud[index_central_ray % 512],
        curr_cloud[(index_central_ray + 1) % 512]
    ]
    average = sum(rays) / 3
    standard_deviation = math.sqrt(((rays[0] - average) ** 2 + (rays[1] - average) ** 2 + (rays[2] - average) ** 2) / 3)

    if standard_deviation >= 0.02:
        avg_left = (rays[0] + rays[1]) / 2
        sd_left = math.sqrt(((rays[0] - avg_left) ** 2 + (rays[1] - avg_left) ** 2) / 2)

        avg_right = (rays[1] + rays[2]) / 2
        sd_right = math.sqrt(((rays[1] - avg_right) ** 2 + (rays[2] - avg_right) ** 2) / 2)

        if sd_left >= 0.02 and sd_right >= 0.02:
            return min(rays)
        elif sd_left < 0.02 and sd_right < 0.02:
            return average
        else:
            if sd_left < 0.02:
                return min(avg_left, rays[2])

            if sd_right < 0.02:
                return min(rays[0], avg_right)

    return average 

# 라이다 활용 벽 체크
def checkwall(angle: int, limit_index:Literal['right', 'half', 'hh', 'special']):
    # 해당 각도의 라이다 값이 그 각도에 해당하는 한계값보다 작으면 벽이라고 판정 
    if limit_index == 'hh': p = 0.001
    else: p = 0.01
    if getLidarValue(angle) <= Lidar_Limit[limit_index] + p:
        return _WALL
    else: return _UNDEFINED

# 현재 각도 활용 라이다 정보 회전
def rotate_LidarValue():
    global curr_cloud, curr_angle

    index_ray = int(round(((360-curr_angle) % 360) * (512.0/360.0))) % 512  # Multiply by the ratio 512 / 360
    return curr_cloud[index_ray:] + curr_cloud[:index_ray]

prev_coords = [None, None]

# 좌표 맞추기... 
def getNormalizedCoords(x, z):
    global prev_coords
    if None in prev_coords:
        prev_coods = [x, z]
    return (x - prev_coords[0])*10, (z - prev_coords[1])*10

_UNDEFINED = -1
_WALL = 1
_HOLES = 2
_SWAMPS = 3
_CHECKPOINT = 4
_STARTINGTILE = 5
# 바닥이나 토큰 코드 추가
_COLOR = ['b', 'p', 'r', 'g', 'o', 'y']


_ICONS = {
    -1: "?",      # _UNDEFINED
    0: " ",       
    1: "▮", # _WALL
    2: "2" ,
    3: "3", 
    4: "4", 
    5: "5" ,
    'C': "C",
    'F': "F",
    'O': "O",
    'P': "P",
    'H': "H",
    'S': "S",
    'U': "U",
    'b': 'b',
    'p': 'p',
    'r': 'r',
    'g': 'g',
    'o': 'o',
    'y': 'y'
}

_ONETILE = 1.2

class Cell:
    def __init__(self, explored=False, c_t= 0, center=_UNDEFINED, 
                 cc=_UNDEFINED, cf=_UNDEFINED, cr=_UNDEFINED, cb=_UNDEFINED, cl=_UNDEFINED,
                 dsf=_UNDEFINED, dsr=_UNDEFINED, dsb=_UNDEFINED, dsl=_UNDEFINED,
                 ds0=_UNDEFINED, ds1=_UNDEFINED, ds2=_UNDEFINED, ds3=_UNDEFINED,
                 ds4=_UNDEFINED, ds5=_UNDEFINED, ds6=_UNDEFINED, ds7=_UNDEFINED,
                 fr=_UNDEFINED, br=_UNDEFINED, fl=_UNDEFINED, bl=_UNDEFINED):
        
        
     self.cell = [
            [fl, ds0, dsf, ds1, fr],
            [ds7, c_t, cf, c_t, ds2],
            [dsl, cl, cc, cr, dsr],
            [ds6, c_t, cb, c_t, ds3],
            [bl, ds5, dsb, ds4, br]
        ]
     self.explored = explored
     self.center = center 
    def get_rotated_cell(self, angle):
        times = (angle // 90)%4

        res = [row[:] for row in self.cell]
        
        
        for _ in range(times):
            rotated = [[0]*5 for _ in range(5)]
            for i in range(5):
                for j in range(5):
                    rotated[4 - j][i] = res[i][j]
            res = rotated
            
        return res
    

class GridMap:
    def __init__(self, n, m):
        self.width = 2 * n - 1
        self.height = 2 * m - 1 
        self.center_x = n - 1
        self.center_z = m - 1
            
        #2차원 배열 
        self.grid = [[Cell() for _ in range(self.height)] for _ in range(self.width)]

    def get_cell(self, r_coords):
        ix = int(round(r_coords[0]/_ONETILE)) + self.center_x
        iz = int(round(r_coords[1]/_ONETILE)) + self.center_z
        
        if 0 <= ix < self.width and 0 <= iz < self.height:
            return self.grid[ix][iz]
        return None
    
    def get_grid_cell(self, ix, iz):
        ix += self.center_x
        iz += self.center_z
        if 0 <= ix < self.width and 0 <= iz < self.height:
            return self.grid[ix][iz]
        return None
    
    def get_cell_coords(self, r_coords):
        ix = int(round(r_coords[0]/_ONETILE)) + self.center_x
        iz = int(round(r_coords[1]/_ONETILE)) + self.center_z
        
        if 0 <= ix < self.width and 0 <= iz < self.height:
            return ix, iz
        return None
    
    def display(self):
        # 1. 탐색 영역 계산 (Bounding Box)
        min_x, max_x = self.width, -1
        min_z, max_z = self.height, -1
        found_explored = False

        for x in range(self.width):
            for z in range(self.height):
                if self.grid[x][z].explored:
                    if x < min_x: min_x = x
                    if x > max_x: max_x = x
                    if z < min_z: min_z = z
                    if z > max_z: max_z = z
                    found_explored = True

        if not found_explored:
            print("아직 탐색된 구역이 없습니다.")
            return

        # 2. 출력 시작
        for z in range(min_z, max_z + 1):
            lines = ["", "", "", "", ""]
            for x in range(min_x, max_x + 1):
                t_cell = self.grid[x][z]

                for r in range(5):
                    dis_str = ""
                    for c in range(5):
                        v = t_cell.cell[r][c]
                        ic = _ICONS.get(v, str(v))
                        
                        
                        if r == 2 and c == 2:
                            ic = str(int(t_cell.explored))

                        if not ic: ic = "  "

                        # --- 핵심 수정 구간: 글자 너비 강제 정규화 ---
                        # ▮ 처럼 이미 2칸인 놈은 그대로, ?, 1 처럼 1칸인 놈은 뒤에 공백 하나 추가
                        if len(ic) == 1:
                            target_ic = f"{ic} " 
                        else:
                            target_ic = ic
                        
                        dis_str += target_ic
                    
                    # 타일 사이 구분선은 너비 1짜리 세로선 사용
                    lines[r] += dis_str + "│"
            
            # 5줄 출력
            for line in lines:
                print(line)
            
            # 3. 가로 구분선 (타일 너비는 10칸 + 세로선 1칸 = 11칸)
            current_width_count = (max_x - min_x + 1)
            # '─' 도 전각 문자라 너비가 2니까, 11을 2로 나눈 값만큼 반복
            print("─" * (current_width_count * 5) + "─" * current_width_count)
MyMap = GridMap(13,13) # w * h

starting_tile_set = False

def detect_tile_type():
    colour = colour_sensor.getImage()
    r = colour_sensor.imageGetRed(colour, 1, 0, 0)
    g = colour_sensor.imageGetGreen(colour, 1, 0, 0)
    b = colour_sensor.imageGetBlue(colour, 1, 0, 0)
    
    rgb_normalized = np.array([r/255.0, g/255.0, b/255.0])
    
    rgb_reshaped = rgb_normalized.reshape(1, 1, 3)
    hsv = cv.cvtColor(rgb_reshaped.astype(np.float32), cv.COLOR_RGB2HSV)
    h, s, v = hsv[0, 0]
    
    if r < 70 and g < 70 and b < 70:
        return _HOLES
    
    if 190 < r < 255 and 170 < g < 230 and 80 < b < 150:
        return _SWAMPS
    
    if curr_coords[0] == 0 and curr_coords[1] == 0 and not starting_tile_set:
        return _STARTINGTILE
    
    if 115 < h < 245 and s < 0.03 and v < 0.95:
        return _CHECKPOINT
    return 0  

def UpdateMap():
    global prev_coords, curr_coords, starting_tile_set, curr_cloud
    
    cell = MyMap.get_cell(curr_coords)
    
    if not cell:
        return
    
    cell.explored = True
    
    tile_type = detect_tile_type()
    
    if tile_type == _STARTINGTILE:
        starting_tile_set = True
    
    curr_cloud = lidar.range_image[512 * _LIDAR_LAYER:512 * (_LIDAR_LAYER + 1):]
    curr_cloud = rotate_LidarValue() 

    new_data = [
        [checkwall(315, 'half'), checkwall(333, 'hh'), max(checkwall(360-10, 'special'), checkwall(0, 'right'), checkwall(10, 'special')),       
         checkwall(27, 'hh'),  checkwall(45, 'half')],
        [checkwall(297, 'hh'),  tile_type,  _UNDEFINED,  tile_type,     checkwall(63, 'hh')],
        [max(checkwall(270-10, 'special'), checkwall(270, 'right'), checkwall(270+10, 'special')), _UNDEFINED,_UNDEFINED, _UNDEFINED, max(checkwall(90-10, 'special'), checkwall(90, 'right'), checkwall(90+10, 'special'))],  
        [checkwall(243, 'hh'), tile_type, _UNDEFINED, tile_type, checkwall(117, 'hh')],
        [checkwall(225, 'half'), checkwall(207, 'hh'), max(checkwall(180-10, 'special'), checkwall(180, 'right'), checkwall(180+10, 'special')), checkwall(153, 'hh'), checkwall(135, 'half')]
    ]
    
    path = [[0, 2], [2, 4], [4, 2], [2, 0]]

    for r, c in path:
        if new_data[r][c] == _UNDEFINED: 
            if c==2:
                new_data[r][c+1] = _UNDEFINED
                new_data[r][c-1] = _UNDEFINED
            else:
                new_data[r+1][c] = _UNDEFINED
                new_data[r-1][c] = _UNDEFINED

    impt_info = [_STARTINGTILE, _CHECKPOINT, _HOLES] + _COLOR + list(VALID_TYPES)
    for r in range(5):
        for c in range(5):
            if new_data[r][c] != _UNDEFINED:
                if cell.cell[r][c] in impt_info:
                    continue
                cell.cell[r][c] = new_data[r][c]

def get_tile_color():
    global r, g, b
    
    if r < 85 and g < 85 and b > 245:
        return 'b'
    elif r < 175 and r > 155 and g < 85 and b > 230 and b < 250:
        return 'p'
    elif r > 245 and g < 85 and b < 85:
        return 'r'
    elif r < 85 and g > 245 and b < 85:
        return 'g'
    elif r > 245 and g < 248 and g > 230 and b < 85:
        return 'o'
    elif r > 245 and g > 248 and b < 85:
        return 'y'
    
    return None   

def send_map_bonus():
    print("맵 전송 시작")
    
    map_height = 1 + MyMap.height * 4  
    map_width = 1 + MyMap.width * 4    
    
    print(f"맵 크기: {map_height} x {map_width}")
    
    erebus_map = np.full((map_height, map_width), '0', dtype='U1')
    
    for grid_z in range(MyMap.height):
        for grid_x in range(MyMap.width):
            cell = MyMap.grid[grid_x][grid_z]
            
            start_z = grid_z * 4
            start_x = grid_x * 4
            
            for cell_r in range(5):
                for cell_c in range(5):
                    value = cell.cell[cell_r][cell_c]
                    
                    actual_z = start_z + cell_r
                    actual_x = start_x + cell_c
                    
                    if actual_z < map_height and actual_x < map_width:
                        if value == _WALL:
                            erebus_map[actual_z][actual_x] = '1'
                        elif value == _HOLES:
                            erebus_map[actual_z][actual_x] = '2'
                        elif value == _SWAMPS:
                            erebus_map[actual_z][actual_x] = '3'
                        elif value == _CHECKPOINT:
                            erebus_map[actual_z][actual_x] = '4'
                        elif value == _STARTINGTILE:
                            erebus_map[actual_z][actual_x] = '5'
                        elif value in _COLOR:
                            erebus_map[actual_z][actual_x] = value
                        elif value in VALID_TYPES:  
                            erebus_map[actual_z][actual_x] = value
                        elif value != _UNDEFINED:
                            erebus_map[actual_z][actual_x] = '0'
    
    for row in erebus_map:
        print(','.join(row))
    
    s = erebus_map.shape
    s_bytes = struct.pack('2i', *s)
    
    flatMap = ','.join(erebus_map.flatten())
    sub_bytes = flatMap.encode('utf-8')
    
    a_bytes = s_bytes + sub_bytes
    
    emitter.send(a_bytes)
    delay(100)
    
    map_evaluate_request = struct.pack('c', b'M')
    emitter.send(map_evaluate_request)
    delay(100)

curr_zone = 1

def UpdateZone():
    global curr_zone, r, g, b, curr_coords

    cell = MyMap.get_cell(curr_coords)
    if not cell:
        return 
        
    tilecolor = ''
    
    if r < 85 and g < 85 and b > 245:
        tilecolor = 'b'
        if curr_zone == 1: curr_zone = 2
        elif curr_zone == 2: curr_zone =1
    elif r < 175 and r > 155 and g < 85 and b > 230 and b < 250:
        tilecolor = 'p'
        if curr_zone == 2: curr_zone = 3
        elif curr_zone == 3: curr_zone =2
    elif r > 245 and g < 85 and b < 85:
        tilecolor = 'r'
        if curr_zone == 3: curr_zone = 4
        elif curr_zone == 4: curr_zone =3
    elif r < 85 and g > 245 and b < 85:
        tilecolor = 'g'
        if curr_zone == 1: curr_zone = 4
        elif curr_zone == 4: curr_zone =1
    elif r > 245 and g < 248 and g > 230 and b < 85:
        tilecolor = 'o'
        if curr_zone == 2: curr_zone = 4
        elif curr_zone == 4: curr_zone =2
    elif r > 245 and g > 248 and b < 85:
        tilecolor = 'y'
        if curr_zone == 1: curr_zone = 3
        elif curr_zone == 3: curr_zone =1
    
    if tilecolor:  
        cell.cell[1][1] = tilecolor
        cell.cell[1][3] = tilecolor
        cell.cell[3][1] = tilecolor
        cell.cell[3][3] = tilecolor

def move_Backward():
    global tileCheck_coords, mvmt_angles, ReturnStack, oneTileCheck, front_angle
    x, z = gps.getValues()[::2]
    curr_coords = getNormalizedCoords(x, z)
    
    if front_angle %180 ==0:
        safe_x = curr_coords[0]
        safe_z = tileCheck_coords[1]
    else:
        safe_x = tileCheck_coords[0]
        safe_z = curr_coords[1]

    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    delay(10)
    # 안전한 타일 중심까지 후진
    while abs(curr_coords[0] - safe_x) > 0.15 or abs(curr_coords[1] - safe_z) > 0.15:
        # 거리가 멀어지는 게 아니라 가까워져야 함 (현재 구멍 근처 -> 안전 타일 중심)
        # tileCheck_coords 근처로 가는 것이 확실함
        
        x, z = gps.getValues()[::2]
        curr_coords = getNormalizedCoords(x, z)
        wheel1.setVelocity(-max_velocity * 0.5)
        wheel2.setVelocity(-max_velocity * 0.5)
            
        # 만약 후진하다가 너무 멀리가면 멈춤 (안전장치)
        if abs(curr_coords[0] - safe_x) < 0.15 and abs(curr_coords[1] - safe_z) < 0.15:
            break
        print(f"Back... error: {abs(curr_coords[0] - safe_x)}, {abs(curr_coords[1] - safe_z)}")
        delay(1)

    wheel1.setVelocity(0)
    wheel2.setVelocity(0)
    delay(50)

    x, z = gps.getValues()[::2]
    curr_coords = getNormalizedCoords(x, z)
    tileCheck_coords = [round(curr_coords[0] / _ONETILE) * _ONETILE, round(curr_coords[1] / _ONETILE) * _ONETILE]

    print(f"Back complete! curr_coords: {curr_coords} new tileCheck_coords: {tileCheck_coords}")

    # --- [중요] 스택 꼬임 방지 ---
    oneTileCheck = 1 # 즉시 다음 탐색 로직 실행하도록 설정
        
    if len(ReturnStack) > 0:
        # 방금 시도했던 방향(실패한 방향)을 스택에서 제거
        failed_move = ReturnStack.pop() 
        print(f"Pop failed move from stack: {failed_move}")
        if failed_move == 'l':
            turn_relative(90)
        elif failed_move == 'r':
            turn_relative(-90)
            
        alignAngle(find_nearest(mvmt_angles, getAngle()))
    

map_sent = False

oneTileCheck = 1
tileCheck_coords = [0, 0]

ReturnStack = []
Return_pop = 0

start = robot.getTime()  # main loop 

start_Uturn = 0
exploration_started= 0

while robot.step(timeStep) != -1:

    if start_Uturn:
        start_Uturn = 0
        turn_relative(90)
        turn_relative(90)
    Find_and_Report_Victim()

    # Display distance values of the sensors
    # For any sensor its readimgs are obtained via the .getValue() funciton.
    # print(numToBlock(s2Value),numToBlock(s1.getValue()),numToBlock(s3Value)
    print(f"s4: {s4.getValue()} s2: {s2.getValue()} s1: {s1.getValue()} s3: {s3.getValue()} s5: {s5.getValue()} ")
    print(numToBlock(s4.getValue()),numToBlock(s2.getValue()),numToBlock(s1.getValue()),numToBlock(s3.getValue()),numToBlock(s5.getValue()))
    
    # This will get the rgb walue
    colour = colour_sensor.getImage()
    r = colour_sensor.imageGetRed(colour, 1, 0, 0)
    g = colour_sensor.imageGetGreen(colour, 1, 0, 0)
    b = colour_sensor.imageGetBlue(colour, 1, 0, 0)
    #print("r: " + str(r) + " g: " + str(g) + " b: " + str(b))
    #print(f"curr_zone: {curr_zone}")

    #print("Time: "+str(robot.getTime()))

    x, z = gps.getValues()[::2]
    if None in prev_coords:
        prev_coords = [x, z]
    curr_coords = getNormalizedCoords(x, z)
    #print(f"x: {x} z: {z}")
    #print(f"(0, 0) x: {prev_coords[0]} z: {prev_coords[1]}")
    print(f"curr_coords x: {curr_coords[0]} z: {curr_coords[1]}")
    print(f"tileCheck_coords x: {tileCheck_coords[0]} z: {tileCheck_coords[1]}")
    
    curr_angle = getAngle()
    #print(f"yaw: {curr_angle}")

    

    current_time = robot.getTime()

    if int(current_time) >400:
        if not map_sent:
            send_map_bonus()
            map_sent = True

    if exploration_started and abs(curr_coords[0]) < 0.1 and abs(curr_coords[1]) < 0.1 and len(ReturnStack) == 0:
        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        
        UpdateMap()
        send_map_bonus()
           
        exit_mes = struct.pack('c', b'E')
        emitter.send(exit_mes)
        
        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        delay(10)
        break
    
    # 구멍피하기 
    if r < 60 and g < 60 and b < 60:
        print("HOLE DETECTED")
        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        delay(50)  
        
        x, z = gps.getValues()[::2]
        curr_coords = getNormalizedCoords(x, z)
        curr_angle = getAngle()
        front_angle = find_nearest(mvmt_angles, curr_angle) % 360
        
        h_c = [tileCheck_coords[0], tileCheck_coords[1]]
        
        if front_angle == 0:
            h_c[1] -=_ONETILE
        elif front_angle == 90:
            h_c[0] +=_ONETILE
        elif front_angle == 180:
            h_c[1] +=_ONETILE
        else:
            h_c[0] -=_ONETILE
        
        hole_cell = MyMap.get_cell(h_c)

        if hole_cell:
            curr_cloud = lidar.range_image[512 * _LIDAR_LAYER:512 * (_LIDAR_LAYER + 1):]
            curr_cloud = rotate_LidarValue()
            
            EXTENDED_LIMIT = LIDAR_THRESHOLD * 2
            EXTENDED_HALF = math.sqrt(2) * LIDAR_THRESHOLD * 2
            EXTENDED_HH = math.sqrt(3)/2 * LIDAR_THRESHOLD * 2
            EXTENDED_SPECIAL = math.cos(math.pi/180 * 10) * LIDAR_THRESHOLD * 2
            
            def checkwall_extended(angle: int, limit_value: float):
                if getLidarValue(angle) <= limit_value:
                    return _WALL
                else: return _UNDEFINED
            
            wall_data = [
                [checkwall_extended(315, EXTENDED_HALF), 
                checkwall_extended(333, EXTENDED_HH), 
                max(checkwall_extended(360-10, EXTENDED_SPECIAL), 
                    checkwall_extended(0, EXTENDED_LIMIT), 
                    checkwall_extended(10, EXTENDED_SPECIAL)),       
                checkwall_extended(27, EXTENDED_HH),  
                checkwall_extended(45, EXTENDED_HALF)],
                
                [checkwall_extended(297, EXTENDED_HH), 0, _UNDEFINED, 0, checkwall_extended(63, EXTENDED_HH)],
                
                [max(checkwall_extended(270-10, EXTENDED_SPECIAL), 
                    checkwall_extended(270, EXTENDED_LIMIT), 
                    checkwall_extended(270+10, EXTENDED_SPECIAL)), 
                _UNDEFINED, _UNDEFINED, _UNDEFINED, 
                max(checkwall_extended(90-10, EXTENDED_SPECIAL), 
                    checkwall_extended(90, EXTENDED_LIMIT), 
                    checkwall_extended(90+10, EXTENDED_SPECIAL))],
                
                [checkwall_extended(243, EXTENDED_HH), 0, _UNDEFINED, 0, checkwall_extended(117, EXTENDED_HH)],
                
                [checkwall_extended(225, EXTENDED_HALF), 
                checkwall_extended(207, EXTENDED_HH), 
                max(checkwall_extended(180-10, EXTENDED_SPECIAL), 
                    checkwall_extended(180, EXTENDED_LIMIT), 
                    checkwall_extended(180+10, EXTENDED_SPECIAL)), 
                checkwall_extended(153, EXTENDED_HH), 
                checkwall_extended(135, EXTENDED_HALF)]
            ]
            
            if front_angle == 0: 
                wall_data[0][1] = _UNDEFINED
                wall_data[0][2] = _UNDEFINED
                wall_data[0][3] = _UNDEFINED
            elif front_angle == 90:  
                wall_data[1][4] = _UNDEFINED
                wall_data[2][4] = _UNDEFINED
                wall_data[3][4] = _UNDEFINED
            elif front_angle == 180:  
                wall_data[4][1] = _UNDEFINED
                wall_data[4][2] = _UNDEFINED
                wall_data[4][3] = _UNDEFINED
            else: 
                wall_data[1][0] = _UNDEFINED
                wall_data[2][0] = _UNDEFINED
                wall_data[3][0] = _UNDEFINED
            
            '''
            for r in range(5):
                for c in range(5):
                    if wall_data[r][c] == _WALL:
                        hole_cell.cell[r][c] = _WALL
            '''
                    
            hole_cell.cell[1][1] = _HOLES
            hole_cell.cell[1][3] = _HOLES
            hole_cell.cell[3][1] = _HOLES
            hole_cell.cell[3][3] = _HOLES

            hole_cell.center = _HOLES
            hole_cell.explored = True
        
        while r < 60 and g < 60 and b < 60:
            colour = colour_sensor.getImage()
            r = colour_sensor.imageGetRed(colour, 1, 0, 0)
            g = colour_sensor.imageGetGreen(colour, 1, 0, 0)
            b = colour_sensor.imageGetBlue(colour, 1, 0, 0)
            wheel1.setVelocity(-max_velocity * 0.5)
            wheel2.setVelocity(-max_velocity * 0.5)
            delay(1)

        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        delay(10)
        # 안전한 타일 중심까지 후진
        move_Backward()

        #continue

    
    # 한 타일 이동 확인
    if abs(curr_coords[0] - tileCheck_coords[0]) >=_ONETILE or abs(curr_coords[1] - tileCheck_coords[1]) >=_ONETILE:
        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        
        front_angle = find_nearest(mvmt_angles, getAngle()) % 360
        if front_angle == 0: tileCheck_coords[1] -= _ONETILE
        elif front_angle == 90: tileCheck_coords[0] += _ONETILE
        elif front_angle == 180: tileCheck_coords[1] += _ONETILE
        else: tileCheck_coords[0] -= _ONETILE

        tileCheck_coords = [round(tileCheck_coords[0] / _ONETILE) * _ONETILE, round(tileCheck_coords[1] / _ONETILE) * _ONETILE]
        print(f"!!!!!!!!!!!!!!!!!!!Tile arrive! curr_coords: {curr_coords}, tileCheck_coords: {tileCheck_coords}!!!!!!!!!!!!!!!!!!!!!!!!")
        
        delay(25)
        Find_and_Report_Victim(True)
        delay(25)
        oneTileCheck = 1

    # 벽 및 장애물 피하기 
    if (s1.getValue() <= 0.036 or s2.getValue() <= 0.03 or s3.getValue() <= 0.03) and not oneTileCheck:
        print('-'*10+"!!!!!!!!!!!!!! OBSTACLE DETECTED - EMERGENCY STOP !!!!!!!!!!!!!!"+'-'*10)
        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        delay(50)

        # GPS 업데이트 (현재 위치 확인)
        x, z = gps.getValues()[::2]
        curr_coords = getNormalizedCoords(x, z)
        curr_angle = getAngle()
        
        front_angle = find_nearest(mvmt_angles, curr_angle) % 360
        h_c = [tileCheck_coords[0], tileCheck_coords[1]]

        if front_angle == 0:
            h_c[1] -=_ONETILE
        elif front_angle == 90:
            h_c[0] +=_ONETILE
        elif front_angle == 180:
            h_c[1] +=_ONETILE
        else:
            h_c[0] -=_ONETILE

        obs_cell = MyMap.get_cell(h_c)
        obs_cell.explored = True

        while (s1.getValue() <= 0.036 or s2.getValue() <= 0.03 or s3.getValue() <= 0.03):
            wheel1.setVelocity(-max_velocity * 0.5)
            wheel2.setVelocity(-max_velocity * 0.5)
            delay(1)

        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        delay(10)

        move_Backward()

        
    '''
    주행...
    앞이 비어 있다 < 어떻게 판단할까?
    돌린 셀 정보 + distance sensor 정보 OR 연산
    Y )
        직진
    N )
        왼쪽이 비어있으면 왼쪽, 
        오른쪽이 비어있으면 오른쪽, 
        둘다 아니면 유턴

    '''

    if oneTileCheck==1:
        wheel1.setVelocity(0)
        wheel2.setVelocity(0)
        delay(5)
        UpdateMap()
        UpdateZone()
        blocked = False
        stop_duration = -1
        blocked_start_time = -1

        if Return_pop:
            pop_dir = ReturnStack.pop()
            print(f"Return... pop {pop_dir}")
            if pop_dir == 'f':
                turn_relative(180)
            elif pop_dir == 'l':
                turn_relative(-90)
            elif pop_dir == 'r':
                turn_relative(90)
            Return_pop = 0
            

        MyMap.display()
        #print(f"cell trun {find_nearest(mvmt_angles, curr_angle)} deg!")
        x, z = gps.getValues()[::2]
        curr_coords = getNormalizedCoords(x, z)
        curr_angle = getAngle()
        check_cell = MyMap.get_cell(curr_coords).get_rotated_cell(find_nearest(mvmt_angles, curr_angle))

        l_side = [check_cell[r][0] for r in range(1, 4)]
        r_side = [check_cell[r][4] for r in range(1, 4)]

        path_check = {
            'r':not(_WALL in r_side),
            'l':not(_WALL in l_side),
            'f':not(_WALL in check_cell[0][1:4]),
            'b':not(_WALL in check_cell[4][1:4])
        }
         #북남동서
        ix = int(round(curr_coords[0] / _ONETILE))
        iz = int(round(curr_coords[1] / _ONETILE))
        c_crd = [MyMap.get_grid_cell(ix, iz-1), 
                 MyMap.get_grid_cell(ix, iz+1), 
                 MyMap.get_grid_cell(ix+1, iz), 
                 MyMap.get_grid_cell(ix-1, iz) ]
        for i in range(4):
            if c_crd[i] == None: c_crd[i] = False
            else: c_crd[i] = not(c_crd[i].explored)
        c_a = find_nearest(mvmt_angles, curr_angle)%360
        is_new = {'f': False, 'l': False, 'r': False, 'b': False}
        if c_a == 0:
            is_new['f'], is_new['l'], is_new['r'], is_new['b'] = c_crd[0], c_crd[3], c_crd[2], c_crd[1]
        elif c_a == 90:
            is_new['f'], is_new['l'], is_new['r'], is_new['b'] = c_crd[2], c_crd[0], c_crd[1], c_crd[3]
        elif c_a == 180:
            is_new['f'], is_new['l'], is_new['r'], is_new['b'] = c_crd[1], c_crd[2], c_crd[3], c_crd[0]
        else:
            is_new['f'], is_new['l'], is_new['r'], is_new['b'] = c_crd[3], c_crd[1], c_crd[0], c_crd[2]

        print(f"Current Index: [{ix+4}, {iz+4}]")
        print(f"Is New? F:{is_new['f']} L:{is_new['l']} R:{is_new['r']}")
        print(f"path_check{path_check}")
        print(f"ReturnStack: {ReturnStack}")
        
        # DFS stack연산용...

        if path_check['f'] and is_new['f']: 
            print(f"front")
            ReturnStack.append('f')
            best_target = find_nearest(mvmt_angles, getAngle())
            alignAngle(best_target)
            pass 
        elif path_check['l'] and is_new['l']: 
            print(f"left")
            ReturnStack.append('l')
            turn_relative(-90)
        elif path_check['r'] and is_new['r']: 
            print(f"right")
            ReturnStack.append('r')
            turn_relative(90)
        else:
            # 막다른 길
            # 이전 스택으로 돌아가기(pop)
            print(f"Return...")
            Return_pop = 1
            if path_check['b']:
                print("--------turn 180-----------")
                turn_relative(90)
                turn_relative(90)
            if not exploration_started: exploration_started =1

        oneTileCheck = 0


    else:
        # Find_and_Report_Victim()
        wheel1.setVelocity(max_velocity)
        wheel2.setVelocity(max_velocity)
        delay(1)
        prevX, prevZ = curr_coords[0], curr_coords[1]
        x, z = gps.getValues()[::2]
        curr_coords = getNormalizedCoords(x, z)
        if blocked == False and math.fabs(prevX - curr_coords[0]) < 0.1 and math.fabs(prevZ - curr_coords[1]) < 0.1:
            blocked_start_time = robot.getTime()
            blocked = True
        elif blocked == True and math.fabs(prevX - curr_coords[0]) < 0.1 and math.fabs(prevZ - curr_coords[1]) < 0.1:
            stop_duration = robot.getTime() - blocked_start_time
            print(str(stop_duration))
            print("X: "+str(math.fabs(prevX - curr_coords[0]))+" Z: "+str(math.fabs(prevZ - curr_coords[1])))
            if stop_duration > 15:
                print('-'*10+"!!!!!!!!!!!!!! OBSTACLE DETECTED BY GPS MOVE - EMERGENCY STOP !!!!!!!!!!!!!!"+'-'*10)
                wheel1.setVelocity(0)
                wheel2.setVelocity(0)
                delay(50)

                blocked = False
                stop_duration = -1
                blocked_start_time = -1

                # GPS 업데이트 (현재 위치 확인)
                x, z = gps.getValues()[::2]
                curr_coords = getNormalizedCoords(x, z)
                curr_angle = getAngle()
                
                front_angle = find_nearest(mvmt_angles, curr_angle) % 360
                h_c = [tileCheck_coords[0], tileCheck_coords[1]]

                if front_angle == 0:
                    h_c[1] -=_ONETILE
                elif front_angle == 90:
                    h_c[0] +=_ONETILE
                elif front_angle == 180:
                    h_c[1] +=_ONETILE
                else:
                    h_c[0] -=_ONETILE

                obs_cell = MyMap.get_cell(h_c)
                obs_cell.explored = True

                while (s1.getValue() <= 0.036 or s2.getValue() <= 0.03 or s3.getValue() <= 0.03):
                    wheel1.setVelocity(-max_velocity * 0.5)
                    wheel2.setVelocity(-max_velocity * 0.5)
                    delay(1)

                wheel1.setVelocity(0)
                wheel2.setVelocity(0)
                delay(10)

                move_Backward()
                continue

        elif blocked == True and (math.fabs(prevX - curr_coords[0]) >= 0.1 or math.fabs(prevZ - curr_coords[1]) >= 0.1):
            blocked = False
            stop_duration = -1
            blocked_start_time = -1